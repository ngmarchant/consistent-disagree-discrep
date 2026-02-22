from experiments.configs.cifar10.erm_aug_imagenet_32.cifar10_1v6.attack_25 import *


eval_save_path = save_path / "cifar10_1v6" / "attack_75"
eval_results_path = eval_save_path / "results.json"

adversarial_size = {
    'train_attack': 0.75,
    'train_eval': 0.75,
    'test_eval': 0.75
}