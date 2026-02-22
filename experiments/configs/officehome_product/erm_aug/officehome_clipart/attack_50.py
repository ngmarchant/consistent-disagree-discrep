from experiments.configs.officehome_product.erm_aug.officehome_clipart.attack_25 import *


eval_save_path = save_path / "officehome_clipart" / "attack_50"
eval_results_path = eval_save_path / "results.json"

adversarial_size = {
    'train_attack': 0.5,
    'train_eval': 0.5,
    'test_eval': 0.5
}
