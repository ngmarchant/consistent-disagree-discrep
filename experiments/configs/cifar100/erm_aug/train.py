import torch
from pathlib import Path
from experiments.models.resnet18 import ResNet18
from datasets import DatasetDict
from experiments.data.cifar100 import load_cifar100
from torchvision.transforms import v2
from experiments.configs.base_train import *


source_ds = DatasetDict({
    'train': load_cifar100(config = {'split': 'train'}, cache_dir=cache_dir),
    'test': load_cifar100(config = {'split': 'test'}, cache_dir=cache_dir)
})

train_image_transform = build_image_transform(
    v2.Compose([
        pil_transform(torch.uint8),
        get_augment_transform(32)
    ])
)

test_image_transform = build_image_transform(
    pil_transform(torch.float32)
)

source_ds['train'].set_transform(train_image_transform)
source_ds['test'].set_transform(test_image_transform)

num_classes = source_ds['train'].features['label'].num_classes

save_path = Path("experiments/results/cifar100/erm_aug")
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
            smaller_kernel=True,
            pretrained=True, 
            preprocess=get_preprocess_transform(32, resize=False)
        )

num_epochs = 50

loader_kwargs = {
    'batch_size': 200,
    'num_workers': 4,
    'pin_memory': True,
    'shuffle': True
}

optimizer_kwargs = {
    'lr': 0.01, 
    'weight_decay': 0.0001
}