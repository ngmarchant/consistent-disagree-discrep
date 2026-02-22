from experiments.configs.nonliving26_sub1.erm_aug.train import *
from experiments.configs.base_evaluate import *
from src.dis2 import LinearCritic

source_ds = split_source_test(source_ds)
target_ds = DatasetDict({
    'train': load_breeds(config = {'name': 'nonliving26', 'split': 'train', 'subpopulation': 2}, cache_dir=cache_dir),
    'test_eval': load_breeds(config = {'name': 'nonliving26', 'split': 'val', 'subpopulation': 2}, cache_dir=cache_dir)
})

# Randomly split train into two parts: 
#   - 'train_attack': used to train the critic during the attack
#   - 'train_eval': used to train a critic that maximizes disagreement disrepancy
temp_ds = target_ds['train'].train_test_split(train_size=1/2, generator=generator)
target_ds['train_attack'] = temp_ds['train']
target_ds['train_eval'] = temp_ds['test']
del target_ds['train']

target_ds.set_transform(test_image_transform)

eval_save_path = save_path / "nonliving26_sub2" / "attack_25"
eval_results_path = eval_save_path / "results.json"

attack_batch_size = 200
writer_batch_size = 500

def init_critic(model):
    return LinearCritic(model, out_dim=num_classes, num_classes=num_classes, num_critics=num_critics)
