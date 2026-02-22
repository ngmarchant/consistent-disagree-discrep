import torch
from pathlib import Path
from experiments.models.densenet121 import DenseNet121
from datasets import DatasetDict
from experiments.data.camelyon17 import load_camelyon17
from torchvision.transforms import v2
from experiments.configs.base_train import *


source_ds = DatasetDict({
    'train': load_camelyon17(config = {'split': 'train', 'center': {1, 2, 3}, 'remove_metadata': True}, cache_dir=cache_dir),
    'test': load_camelyon17(config = {'split': 'test', 'center': {1, 2, 3}, 'remove_metadata': True}, cache_dir=cache_dir)
})

train_image_transform = build_image_transform(
    v2.Compose([
        pil_transform(torch.uint8),
        get_augment_transform(96)
    ])
)

test_image_transform = build_image_transform(
    pil_transform(torch.float32)
)

source_ds['train'].set_transform(train_image_transform)
source_ds['test'].set_transform(test_image_transform)

num_classes = source_ds['train'].features['label'].num_classes

save_path = Path("experiments/results/camelyon17_123/erm_aug")
model_path = save_path / "source_model.pth"

def init_model(saved: bool = False, freeze_weights: bool = False):
    if saved:
        model = torch.load(model_path, weights_only=False)
        if freeze_weights:
            for param in model.parameters():
                param.requires_grad = False
        print(f"Loaded trained model from {model_path}")
        return model
    else:
        return DenseNet121(
            num_classes=num_classes, 
            freeze_weights=freeze_weights, 
            pretrained=False,
            preprocess=get_preprocess_transform(96, resize=False)
        )

num_epochs = 10

loader_kwargs = {
    'batch_size': 96,
    'num_workers': 4,
    'pin_memory': True,
    'shuffle': True
}

optimizer_kwargs = {
    'lr': 0.03, 
    'weight_decay': 0.01
}