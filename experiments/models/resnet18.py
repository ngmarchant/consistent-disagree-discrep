import torch
from torchvision.models import resnet18, ResNet18_Weights


def ResNet18(
    num_classes: int, 
    smaller_kernel: bool = False, 
    freeze_weights: bool = True, 
    pretrained: bool = True,
    preprocess: torch.nn.Module | None = None
) -> torch.nn.Module:
    
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    # Freeze weights
    if freeze_weights:
        for _, param in model.named_parameters():
            param.requires_grad = False

    if smaller_kernel:
        # Get original weights: [64, 3, 7, 7]
        old_weights = model.conv1.weight.data

        # Extract center 3x3 from each 7x7 kernel
        new_weights = old_weights[:, :, 2:5, 2:5]

        # Create new layer and assign weights
        new_conv = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        new_conv.weight.data = new_weights
        model.conv1 = new_conv
    
    # Replace classification head
    num_features = model.fc.in_features
    model.fc = torch.nn.Linear(num_features, num_classes)

    #preprocess = weights.transforms() if pretrained else ResNet18_Weights.DEFAULT.transforms()

    if preprocess is not None:
        return torch.nn.Sequential(preprocess, model)
    else:
        return model