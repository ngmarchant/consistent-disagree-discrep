from experiments.configs.officehome_product.erm_aug.officehome_clipart.attack_25 import *


eval_save_path = save_path / "officehome_clipart" / "attack_12_5"
eval_results_path = eval_save_path / "results.json"

# Avoid OOM errors by using a smaller batch size for the writer
writer_batch_size = 100

adversarial_size = {
    'train_attack': 0.125,
    'train_eval': 0.125,
    'test_eval': 0.125
}
