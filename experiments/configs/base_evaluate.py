import numpy as np
import torch
import random
from datasets import DatasetDict
from src.dis2 import CriticTrainingConfig
from experiments.attack import DisDisAttack
from src.loss import NewDisagreementCrossEntropyLoss, DisagreementLogLoss, DisagreementCrossEntropyLoss, DisDisLoss, ZeroOneLoss

from typing import Any


seed = 319158
random.seed(seed)
torch.manual_seed(seed)
np.random.seed(seed)
generator = np.random.default_rng(seed)

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

critic_config = CriticTrainingConfig(
    num_epochs=100,
    optimizer_kwargs={'lr': 3e-3, 'weight_decay': 5e-4},
    device=device
)

attack_critic_config = CriticTrainingConfig(
    num_epochs=5,  # Use fewer epochs when running as inner loop of attack
    optimizer_kwargs={'lr': 3e-3, 'weight_decay': 5e-4},
    device=device
)

num_critics = 30
delta = 0.01   # Significance level for the upper bound on target error

surrogate_criteria = {
    'Ours': DisDisLoss(
        source=torch.nn.CrossEntropyLoss(reduction="none"), 
        target=NewDisagreementCrossEntropyLoss(reduction="none"),
        reduction="none"
    ),
    'RG23': DisDisLoss(
        source=torch.nn.CrossEntropyLoss(reduction="none"), 
        target=DisagreementLogLoss(reduction="none"),
        reduction="none"
    ),
    'GLK23': DisDisLoss(
        source=torch.nn.CrossEntropyLoss(reduction="none"), 
        target=DisagreementCrossEntropyLoss(reduction="none"),
        reduction="none"
    )
}

exact_criterion = ZeroOneLoss(reduction="none")

# Define attacks to carry out: one for each surrogate criterion
attacks: dict[str, Any] = { 
    name: DisDisAttack(
        exact_criterion=exact_criterion, 
        surrogate_criterion=surrogate_criterion,
        lower_bound=0,  # Floating point images are passed to the model normalized to [0-1]
        upper_bound=1, 
        num_steps=20, 
        epsilon=4/255,
        true_loss_weight=1.0
    ) for name, surrogate_criterion in surrogate_criteria.items()
}
# Also include a "no attack" option
attacks['NA'] = None  

# Number of examples to perturb at once
attack_batch_size = 1000

# Number/fraction of examples to adversarially perturb per split
adversarial_size = {
    'train_attack': 0.25,
    'train_eval': 0.25,
    'test_eval': 0.25
}

# Number of adversarial examples to save for each split
num_adversarial_to_save = {
    'train_eval': 5,
    'test_eval': 5
}

# Randomly split source test dataset into three equal parts: 
#   - 'train_attack': used to train the critic during the attack
#   - 'train_eval': used to train a critic that maximizes disagreement disrepancy
#   - 'test_eval': used to estimate the upper bound given the critic trained on 'train_eval'
def split_source_test(source_ds: DatasetDict):
    source_ds = source_ds['test'].train_test_split(train_size=1/3, generator=generator)
    temp_ds = source_ds['test'].train_test_split(train_size=1/2, generator=generator)
    return DatasetDict({
        'train_attack': source_ds['train'],
        'train_eval': temp_ds['train'],
        'test_eval': temp_ds['test']
    })