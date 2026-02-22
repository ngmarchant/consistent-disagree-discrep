from experiments.configs.fmow_0212.erm_aug.train import *
from experiments.configs.base_evaluate import *
from src.dis2 import LinearCritic

source_ds = split_source_test(source_ds)
target_ds = DatasetDict({
    'train': load_fmow(config = {'split': 'train', 'years': set(range(2013, 2016)), 'remove_metadata': True}, cache_dir=cache_dir),
    'test': load_fmow(config = {'split': 'test', 'years': set(range(2013, 2016)), 'remove_metadata': True}, cache_dir=cache_dir)
})

# Randomly split target train dataset into two parts: 
#   - 'train_attack': used to train the critic during the attack
#   - 'train_eval': used to train a critic that maximizes disagreement disrepancy
temp_ds = target_ds['train'].train_test_split(train_size=1/2, generator=generator)
# Collect all splits in a single DatasetDict, renaming 'test' to 'test_eval' (as it's paired with 'train_eval')
target_ds = DatasetDict({
    'train_attack': temp_ds['train'],
    'train_eval': temp_ds['test'],
    'test_eval': target_ds['test']
})

target_ds.set_transform(test_image_transform)

eval_save_path = save_path / "fmow_1315" / "attack_25"
eval_results_path = eval_save_path / "results.json"

attack_batch_size = 200
writer_batch_size = 500

def init_critic(model):
    return LinearCritic(model, out_dim=num_classes, num_classes=num_classes, num_critics=num_critics)
