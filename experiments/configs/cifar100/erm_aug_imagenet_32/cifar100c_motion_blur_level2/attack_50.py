from experiments.configs.cifar100.erm_aug_imagenet_32.cifar100c_motion_blur_level2.attack_25 import *


eval_save_path = save_path / "cifar100c_motion_blur_level2" / "attack_50"
eval_results_path = eval_save_path / "results.json"

adversarial_size = {
    'train_attack': 0.5,
    'train_eval': 0.5,
    'test_eval': 0.5
}
