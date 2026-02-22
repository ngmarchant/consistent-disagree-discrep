from experiments.configs.entity30_sub1.erm_aug.entity30_sub2.attack_25 import *


eval_save_path = save_path / "entity30_sub2" / "attack_12_5"
eval_results_path = eval_save_path / "results.json"

adversarial_size = {
    'train_attack': 0.125,
    'train_eval': 0.125,
    'test_eval': 0.125
}