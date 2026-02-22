import torch
from torchvision.models import densenet121, DenseNet121_Weights


def DenseNet121(
    num_classes: int, 
    freeze_weights: bool = True, 
    pretrained: bool = True,
    preprocess: torch.nn.Module | None = None
) -> torch.nn.Module:
    
    weights = DenseNet121_Weights.DEFAULT if pretrained else None
    model = densenet121(weights=weights)

    # Freeze weights
    if freeze_weights:
        for _, param in model.named_parameters():
            param.requires_grad = False

    # Replace classification head
    num_features = model.classifier.in_features
    model.classifier = torch.nn.Linear(num_features, num_classes)

    #preprocess = weights.transforms() if pretrained else DenseNet121_Weights.DEFAULT.transforms()

    if preprocess is not None:
        return torch.nn.Sequential(preprocess, model)
    else:
        return model