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

save_path = Path("experiments/results/cifar100/erm_aug_imagenet_32")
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
        # Load ResNet18 pretrained on downscaled ImageNet
        model = torch.load("experiments/results/imagenet_32/source_model.pth", weights_only=False)
        # Assume first module is preprocessing, second module is ResNet18
        model = model[1]
        
        # Freeze weights
        if freeze_weights:
            for _, param in model.named_parameters():
                param.requires_grad = False
        
        # Replace classification head
        num_features = model.fc.in_features
        model.fc = torch.nn.Linear(num_features, num_classes)
        
        preprocess = get_preprocess_transform(32, resize=False)
        return torch.nn.Sequential(
            get_preprocess_transform(32, resize=False), 
            model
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