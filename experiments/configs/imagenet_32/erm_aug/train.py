import torch
from pathlib import Path
from experiments.models.resnet18 import ResNet18
from datasets import DatasetDict
from experiments.data.imagenet import load_imagenet
from torchvision.transforms import v2
from experiments.configs.base_train import *
import psutil

cache_dir = "/data/gpfs/datasets/Imagenet/ILSVRC/Data/CLS-LOC/"

source_ds = DatasetDict({
    'train': load_imagenet(config = {'split': 'train'}, cache_dir=cache_dir),
    'test': load_imagenet(config = {'split': 'val'}, cache_dir=cache_dir)
})

train_image_transform = build_image_transform(
    v2.Compose([
        pil_transform(torch.uint8),
        get_augment_transform(32)
    ])
)

test_image_transform = build_image_transform(
    v2.Compose([
        v2.ToImage(),
        pil_transform(torch.float32),
        resize_transform(32),
    ])
)

source_ds['train'].set_transform(train_image_transform)
source_ds['test'].set_transform(test_image_transform)

num_classes = source_ds['train'].features['label'].num_classes

save_path = Path("experiments/results/imagenet_32/erm_aug")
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

num_epochs = 100

num_cpus = len(psutil.Process().cpu_affinity())

loader_kwargs = {
    'batch_size': 4096,
    'num_workers': min(num_cpus, 16),
    'pin_memory': True,
    'shuffle': True
}

lr_scheduler_cls = torch.optim.lr_scheduler.CosineAnnealingLR

lr_scheduler_kwargs = {
    'T_max': num_epochs
}

optimizer_kwargs = {
    'lr': 0.1, 
    'momentum': 0.9,
    'weight_decay': 5e-4
}