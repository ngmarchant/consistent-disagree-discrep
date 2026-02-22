import torch
from pathlib import Path
from experiments.models.resnet18 import ResNet18
from datasets import DatasetDict
from experiments.data.iwildcam import load_iwildcam
from torchvision.transforms import v2
from experiments.configs.base_train import *


source_ds = DatasetDict({
    'train': load_iwildcam(config = {'split': 'train', 'remove_metadata': True}, cache_dir=cache_dir),
    'test': load_iwildcam(config = {'split': 'id_test', 'remove_metadata': True}, cache_dir=cache_dir)
})

train_image_transform = build_image_transform(
    v2.Compose([
        pil_transform(torch.uint8),
        get_augment_transform(224)
    ])
)

test_image_transform = build_image_transform(
    v2.Compose([
        pil_transform(torch.float32),
        resize_transform(224) # Don't want resize here when attacking
    ])
)

source_ds['train'].set_transform(train_image_transform)
source_ds['test'].set_transform(test_image_transform)

num_classes = source_ds['train'].features['label'].num_classes

save_path = Path("experiments/results/iwildcam2020/resnet18")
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
        return ResNet18(
            num_classes=num_classes, 
            freeze_weights=freeze_weights, 
            pretrained=True,
            preprocess=get_preprocess_transform(224, resize=False) # Want resize=True when attacking the model.
        )

num_epochs = 15

loader_kwargs = {
    'batch_size': 128,
    'num_workers': 6,
    'pin_memory': True,
    'shuffle': True
}

optimizer_cls = torch.optim.Adam

optimizer_kwargs = {
    'lr': 3e-5, 
    'weight_decay': 0.0
}