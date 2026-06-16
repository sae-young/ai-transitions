# Replication Code

Replication code for *Revealing country-level disparities in researchers'
transition to artificial intelligence: A two-stage analytical framework*.

## Overview

The analysis has two stages:

1. **Stage 1** — a deep-learning model predicting individual researchers'
   transition probabilities into AI topics, with 5-fold cross-fitting.
2. **Stage 2** — a fixed-effects logistic regression estimating country-level
   disparities, using the cross-fitted predictions as a control.

## Requirements

- **GPU:** Stage 1 tested on 1× NVIDIA A6000 (48 GB). Smaller GPUs may work with a reduced `--batch-size`. Stage 2 is CPU-only.
- **Python:** 3.10. See [`requirements.txt`](requirements.txt) (install a
  CUDA-matching PyTorch / PyG build first — instructions are in that file).
- **Disk:** ~66 GB raw data, ~8 GB prepared data, ~16 GB datasets, ~4 GB model checkpoints.

### Data sources

`scripts/00-data_download.sh` downloads everything automatically:

- **SciSciNet v1** — <https://doi.org/10.6084/m9.figshare.c.6076908>
- **GRID** — <https://doi.org/10.6084/m9.figshare.16685428>

Please review each source's terms before redistribution. This repository does not redistribute any of the underlying data.

## Full pipeline

```sh
sh scripts/00-data_download.sh        # download SciSciNet + GRID  (~66 GB)
sh scripts/01-data_preparation.sh     # preprocess raw data
sh scripts/02-dataset_preparation.sh  # build PyG datasets
sh scripts/03-descriptive_statistics.sh
sh scripts/04-train_model.sh          # Stage 1: 5-fold cross-fitting
sh scripts/05-estimate.sh             # Stage 2: country fixed-effects estimation
```

Appendix / robustness results:

```sh
sh scripts/06-train_model-appendix.sh   # train robustness variants
sh scripts/07-estimate-appendix.sh      # robustness estimation
```

> The appendix scripts require additional input datasets (alternative input
> windows, broader-AI definition, earlier target years). Uncomment the
> corresponding blocks in `02-dataset_preparation.sh` to build them first.

All outputs are written to `results/reporting/`.

| Paper element | Script |
|---|---|
| Table 1 (country distribution) | `scripts/03-descriptive_statistics.sh` |
| Table 2 (model comparison), Table 3 (regression) | `scripts/05-estimate.sh` |
| Figure 4 (calibration) | `scripts/05-estimate.sh` |
| Figure 5-6 (average predicted probabilities) | `scripts/05-estimate.sh` |
| Figure 7 (associations with country-level indicators) | `scripts/05-estimate.sh` |
| Appendix A & B tables | `scripts/07-estimate-appendix.sh` |

## Repository layout

```
src/
├── data/                # data loading & preprocessing
├── models/              # model definitions
├── descriptive_stats.py # descriptive statistics
├── train_dl.py          # Stage 1 training with cross-fitting
├── train_dl-nat_bal.py  # country-balanced training variant
└── estimate.py          # Stage 2 estimation & robustness
scripts/                 # 00–07 pipeline
```

`results/` is created at run time and holds downloaded data, prepared datasets, model checkpoints, and reported tables.

## License

Code is released under the [MIT License](LICENSE). The data downloaded by
`scripts/00-data_download.sh` is subject to its original providers' terms.

## Citation

```bibtex
@article{<choi2026revealing>,
  title   = {Revealing country-level disparities in researchers' transition to artificial intelligence: A two-stage analytical framework},
  author  = {Saeyoung Choi and Junghye Lee},
  journal = {Journal of Informetrics},
  year    = {2026},
  doi     = {10.1016/j.joi.2026.101843}
}
```
