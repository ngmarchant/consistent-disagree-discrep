import torch
from pathlib import Path
from experiments.models.resnet50 import ResNet50
from experiments.data.officehome import load_officehome
from torchvision.transforms import v2
from experiments.configs.base_train import *


source_ds = (
    load_officehome(config = {'domain': 'Product', 'remove_metadata': True}, cache_dir=cache_dir)
    .train_test_split(train_size=0.7, seed=319158)
)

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

save_path = Path("experiments/results/officehome_product/erm_aug")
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
        model = ResNet50(
            num_classes=num_classes, 
            freeze_weights=freeze_weights, 
            pretrained=True, 
            preprocess=get_preprocess_transform(224, resize=False) # Want resize=True when attacking the model.
        )
        return model

num_epochs = 50

loader_kwargs = {
    'batch_size': 96,
    'num_workers': 4,
    'pin_memory': True,
    'shuffle': True
}

optimizer_kwargs = {
    'lr': 0.01, 
    'weight_decay': 0.0001
}