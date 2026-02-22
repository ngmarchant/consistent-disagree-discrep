import torch
from torchvision.transforms import v2
from experiments.augmentation import Cutout
from src.loss import ZeroOneLoss
import math

from typing import Any, Callable

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

cache_dir = '/data/gpfs/projects/disagree_discrep_new/cache'

normalize_transform = v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

def pil_transform(out_dtype):
    return torch.nn.Sequential(
        v2.ToImage(),
        v2.ToDtype(out_dtype, scale=True)
    )

def resize_transform(img_size):
    return torch.nn.Sequential(
        v2.Resize(math.ceil((256/224) * img_size)),
        v2.CenterCrop(img_size)
    )

def build_image_transform(transform, key: str = 'input') -> Callable[[dict[str, Any]], dict[str, Any]]:
    def f(examples):
        examples[key] = [transform(image.convert("RGB")) for image in examples[key]]
        return examples
    return f

def get_augment_transform(img_size):
    return v2.Compose([
        v2.Resize(img_size),
        v2.RandomCrop(img_size),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandAugment(num_ops=2, magnitude=9),
        v2.ToDtype(torch.float32, scale=True),
        Cutout(n_holes=1, length=math.ceil(img_size/2), fill_value=[0.485, 0.456, 0.406])
    ])

def get_preprocess_transform(img_size, resize: bool = True):
    # Expecting image represented as float32 tensor with values in the range [0, 1]
    transform = []
    if resize:
        transform.append(resize_transform(img_size))
    transform.append(normalize_transform)
    return torch.nn.Sequential(*transform)

surrogate_criterion = torch.nn.CrossEntropyLoss(reduction='none')
exact_criterion = ZeroOneLoss(reduction='none')