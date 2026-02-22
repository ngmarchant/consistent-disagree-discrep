from experiments.configs.cifar100.erm_aug_imagenet_32.cifar100c_motion_blur_level2.attack_25 import *


eval_save_path = save_path / "cifar100c_motion_blur_level2" / "attack_12_5"
eval_results_path = eval_save_path / "results.json"

writer_batch_size = 500

adversarial_size = {
    'train_attack': 0.125,
    'train_eval': 0.125,
    'test_eval': 0.125
}
