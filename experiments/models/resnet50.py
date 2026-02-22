import torch
from torchvision.models import resnet50, ResNet50_Weights


def ResNet50(
    num_classes: int, 
    freeze_weights: bool = True, 
    pretrained: bool = True,
    preprocess: torch.nn.Module | None = None
) -> torch.nn.Module:
    
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    model = resnet50(weights=weights)

    # Freeze weights
    if freeze_weights:
        for _, param in model.named_parameters():
            param.requires_grad = False

    # Replace classification head
    num_features = model.fc.in_features
    model.fc = torch.nn.Linear(num_features, num_classes)

    #preprocess = weights.transforms() if pretrained else ResNet50_Weights.DEFAULT.transforms()

    if preprocess is not None:
        return torch.nn.Sequential(preprocess, model)
    else:
        return model