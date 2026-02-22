from experiments.configs.officehome_product.erm_aug.train import *
from experiments.configs.base_evaluate import *
from src.dis2 import LinearCritic

source_ds = split_source_test(source_ds)
target_ds = load_officehome(config = {'domain': 'Clipart', 'remove_metadata': True}, cache_dir=cache_dir)

# Randomly split target dataset into three equal parts: 
#   - 'train_attack': used to train the critic during the attack
#   - 'train_eval': used to train a critic that maximizes disagreement disrepancy
#   - 'test_eval': used to estimate the upper bound given the critic trained on 'train_eval'
target_ds = target_ds.train_test_split(train_size=1/3, generator=generator)
temp_ds = target_ds['test'].train_test_split(train_size=1/2, generator=generator)
target_ds = DatasetDict({
    'train_attack': target_ds['train'],
    'train_eval': temp_ds['train'],
    'test_eval': temp_ds['test']
})

target_ds.set_transform(test_image_transform)

eval_save_path = save_path / "officehome_clipart" / "attack_25"
eval_results_path = eval_save_path / "results.json"

# Each image has different dimensions, so we can't batch
attack_batch_size = 1

# Avoid OOM errors by using a smaller batch size for the writer
writer_batch_size = 500

def init_critic(model):
    return LinearCritic(model, out_dim=num_classes, num_classes=num_classes, num_critics=num_critics)
