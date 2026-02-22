from experiments.configs.cifar100.erm_aug_imagenet_32.cifar100c_contrast_level4.attack_25 import *


eval_save_path = save_path / "cifar100c_contrast_level4" / "attack_12_5"
eval_results_path = eval_save_path / "results.json"

adversarial_size = {
    'train_attack': 0.125,
    'train_eval': 0.125,
    'test_eval': 0.125
}
