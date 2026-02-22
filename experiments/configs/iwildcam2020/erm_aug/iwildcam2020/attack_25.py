from experiments.configs.iwildcam2020.erm_aug.train import *
from experiments.configs.base_evaluate import *
from sklearn.model_selection import train_test_split
from src.dis2 import LinearCritic

source_ds = split_source_test(source_ds)
target_ds = DatasetDict({
    'train': load_iwildcam(config = {'split': 'val', 'remove_metadata': True}, cache_dir=cache_dir),
    # Need to load test with location metadata, so that we can randomly split on location
    'test': load_iwildcam(config = {'split': 'test', 'remove_metadata': False}, cache_dir=cache_dir)
})

# Randomly split target test dataset into two parts: 
#   - 'train_eval': used to train the critic during the attack
#   - 'test_eval': used to train a critic that maximizes disagreement disrepancy
locations = target_ds['test'].unique('location_remapped')
locations_train_eval, locations_test_eval = train_test_split(locations, train_size=0.5, random_state=319158)
locations_train_eval = set(locations_train_eval)
locations_test_eval = set(locations_test_eval)
print("Locations in train_eval split", locations_train_eval)
print("Locations in test_eval split", locations_test_eval)
# Collect all splits in a single DatasetDict, renaming 'test' to 'test_eval' (as it's paired with 'train_eval')
target_ds = DatasetDict({
    'train_attack': target_ds['train'],
    'train_eval': (
        target_ds['test'].filter(lambda x: x["location_remapped"] in locations_train_eval)
        .select_columns(["image", "label"])
    ),
    'test_eval': (target_ds['test'].filter(lambda x: x["location_remapped"] in locations_test_eval)
        .select_columns(["image", "label"])
    )
})
del locations, locations_train_eval, locations_test_eval

target_ds.set_transform(test_image_transform)

eval_save_path = save_path / "iwildcam2020" / "attack_25"
eval_results_path = eval_save_path / "results.json"

attack_batch_size = 64
writer_batch_size = 64

def init_critic(model):
    return LinearCritic(model, out_dim=num_classes, num_classes=num_classes, num_critics=num_critics)
