import torch
from typing import Sequence


class Cutout(torch.nn.Module):
    """Cutout
    
    Randomly masks square regions "holes" in an image

    Args:
        n_holes: Number of holes to cut out from image.
        length: Width/height of the square holes.
        fill_value: Value to use to fill in the hole. Specify a single value to use for all channels, or value 
            per channel.
    """
    def __init__(self, 
        n_holes: int = 1, 
        length: int = 16, 
        fill_value: float | int | Sequence[float] | Sequence[int] = 0.0
    ):
        super().__init__()
        self.n_holes = n_holes
        self.length = length
        self.fill_value = fill_value

    def forward(self, img: torch.Tensor):
        """
        Args:
            img: Tensor image of size (C, H, W).
        """
        if not isinstance(img, torch.Tensor):
            raise TypeError(f"Input should be a torch tensor. Got {type(img)}")

        c, h, w = img.size()
        
        img_copy = img.clone()
        
        fill_value = self.fill_value
        if not isinstance(self.fill_value, Sequence):
            fill_value = [fill_value]*c
        fill_value = torch.tensor(fill_value, dtype=img.dtype, device=img.device)
        
        for _ in range(self.n_holes):
            # Generate random center coordinates using torch
            y = torch.randint(0, h, (1,)).item()
            x = torch.randint(0, w, (1,)).item()
            
            # Calculate hole boundaries
            y1 = max(0, y - self.length // 2)
            y2 = min(h, y + self.length // 2)
            x1 = max(0, x - self.length // 2)
            x2 = min(w, x + self.length // 2)
            
            # Set hole region to fill_value
            img_copy[:, y1:y2, x1:x2] = fill_value.view(c, 1, 1)
        
        return img_copy