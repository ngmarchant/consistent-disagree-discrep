
# On the Bayes Inconsistency of Disagreement Discrepancy Surrogates

This repository contains code for experiments described in our ICLR'26 submission on consistent surrogates for disagreement discrepancy. The codebase implements the approach of Rosenfeld & Garg (2023) for bounding the error of a classifier under distribution shift using labeled source data and unlabeled target data, as well as our proposed consistent surrogates and adversarial attacks on the error bound.

## Overview

- **Error Bound Estimation**: Implements the method of Rosenfeld & Garg (2023) for estimating upper bounds on target error using disagreement discrepancy.
- **Consistent Surrogates**: Includes our proposed surrogates for improved error estimation under distribution shift.
- **Adversarial Attack**: Implements an attack that perturbs a fraction of the target inputs (images) to attempt to violate the error bound, following the experimental setup of Rosenfeld & Garg. Since their data preprocessing, model training code, and model weights were not released, this codebase replicates their setup as closely as possible.

## Directory Structure

- `analyse.ipynb` — Jupyter notebook for generating all plots and tables presented in the paper (Section 5.2 and Appendix G.2).
- `experiments/` — Main experimental code and configuration files:
    - `evaluate.py` — Main entry point for running evaluation and attacks.
    - `attack.py`, `augmentation.py`, `train.py`, `util.py` — Supporting modules for attacks, data augmentation, training, and utilities.
    - `results/` — Stores experiment results (JSON files, tables, and figures).
    - `configs/` — Experiment configuration files.
    - `models/`, `data/` — Model and data utilities.
- `src/` — Core implementation of disagreement discrepancy, loss functions, and training routines.
- `cache/` — Caching for datasets and intermediate results.
- `slurm_logs/` — Logs from SLURM job runs (if using a cluster).
- `pyproject.toml`, `uv.lock` — Project dependencies and environment management.
- `README.md` — This file.

## Entry Points

- **Run Experiments**: Use `experiments/evaluate.py` to run evaluation and adversarial attack experiments. Configuration is handled via Python config files in `experiments/configs/`.
- **Analysis & Plotting**: Use `analyse.ipynb` to generate plots and tables for the paper. This notebook loads experiment results and produces publication-ready figures.

## License

This code is released under the MIT License. See the `LICENSE` file for details.

## Citation

If you use this codebase in your research, please cite our ICLR'26 submission.

```bibtex
@inproceedings{
marchant2026on,
title={On the Bayes Inconsistency of Disagreement Discrepancy Surrogates},
author={Neil G Marchant and Andrew Craig Cullen and Feng Liu and Sarah Monazam Erfani},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=VwCyRQJ51H}
}
```

For questions or issues, please open an issue on the repository or contact the authors.
