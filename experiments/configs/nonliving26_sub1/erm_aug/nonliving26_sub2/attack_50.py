from experiments.configs.nonliving26_sub1.erm_aug.nonliving26_sub2.attack_25 import *


eval_save_path = save_path / "nonliving26_sub2" / "attack_50"
eval_results_path = eval_save_path / "results.json"

adversarial_size = {
    'train_attack': 0.5,
    'train_eval': 0.5,
    'test_eval': 0.5
}
