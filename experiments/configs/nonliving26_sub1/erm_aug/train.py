import torch
from pathlib import Path
from experiments.models.resnet18 import ResNet18
from datasets import DatasetDict
from experiments.data.breeds import load_breeds
from torchvision.transforms import v2
from experiments.configs.base_train import *

cache_dir = "/data/gpfs/datasets/Imagenet/ILSVRC/Data/CLS-LOC/"

source_ds = DatasetDict({
    'train': load_breeds(config = {'name': 'nonliving26', 'split': 'train', 'subpopulation': 1}, cache_dir=cache_dir),
    'test': load_breeds(config = {'name': 'nonliving26', 'split': 'val', 'subpopulation': 1}, cache_dir=cache_dir)
})

train_image_transform = build_image_transform(
    v2.Compose([
        pil_transform(torch.uint8),
        get_augment_transform(224)
    ])
)

test_image_transform = build_image_transform(
    v2.Compose([
        v2.ToImage(),
        pil_transform(torch.float32),
        resize_transform(224),
    ])
)

source_ds['train'].set_transform(train_image_transform)
source_ds['test'].set_transform(test_image_transform)

num_classes = source_ds['train'].features['label'].num_classes

save_path = Path("experiments/results/nonliving26_sub1/erm_aug")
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
            pretrained=False,
            preprocess=get_preprocess_transform(224, resize=False)
        )

num_epochs = 40

loader_kwargs = {
    'batch_size': 256,
    'num_workers': 4,
    'pin_memory': True,
    'shuffle': True
}

optimizer_kwargs = {
    'lr': 0.2,
    'weight_decay': 5e-5
}