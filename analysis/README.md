# Analysis: microbiome preprocessing, few-shot classification, and evaluation

Downstream pipeline that consumes STUNT checkpoints from `../training/` and
evaluates few-shot, microbiome-based disease classification on 5 held-out
GMrepo v2 cohorts (IBD, T1D, GDM, RA, NAFLD), comparing STUNT-derived
embeddings against raw-feature baselines (Prototypical Network, Logistic
Regression, Random Forest).

## Structure and run order

1. **`preprocessing/`**: parses raw GMrepo v2 downloads into per-study
   abundance tables, builds the pooled STUNT meta-training set
   (`../training/data/gmrepo/xtrain.npy`), and the 5 held-out per-study
   meta-test sets (`data/gmrepo/processed/<study>/{xtest,ytest}.npy`).
   Raw GMrepo downloads aren't included in this repo (see Data below), place
   them under `data/gmrepo/` before running these notebooks.
2. **`classification/`**: `main.py` loads a STUNT checkpoint per shot value
   `k` (from `--checkpoint_dir`, default `./logs`), extracts embeddings for
   each held-out study, and runs the STUNT-embedding and raw-feature
   baselines (`baselines.py`, `models.py`), writing `results/results.csv`.
3. **`stats/`**: `analysis.py` computes bootstrap CIs, Wilcoxon signed-rank
   tests, and Holm-Bonferroni-corrected comparisons from `results.csv`.
   `variance_explained_methods.py` computes PERMANOVA R²/p-values per cohort
   (Fig 2's annotations).
4. **`visualization/`**: figures from `results.csv` and the raw data:
   `pipeline_visualization.py` (Fig 1), `umap_visualization.py` (Fig 2),
   `visualization.py` (Fig 3-6, S1-S5: learning curves, forest plots,
   performance heatmaps, embedding comparison, rank trajectory).

`utils.py` (shared constants, metrics, `load_studies()`) stays at this
directory's root; the subfolder scripts add it to `sys.path` at import time.

## Running the pipeline

Every script reads/writes `data/`, `results/`, `embeddings/`, `prototypes/`,
`figures/`, and `logs/` as paths relative to the current directory, so run
everything from `analysis/` (not from inside the subfolders):

```
cd analysis
python classification/main.py --checkpoint_dir /path/to/training/logs
python stats/analysis.py
python visualization/visualization.py   # or the other visualization/*.py scripts
```

`--checkpoint_dir` should point at a directory containing STUNT training run
folders (`<date>_gmrepo_mlp_protonet_10way_<k>shot_15query/best.model`),
i.e. the `logs/` produced by `../training/`.

## Data

- `data/gmrepo/processed/<study>/{xtest,ytest}.npy`: the 5 held-out cohorts
  (small, included in this repo).
- Raw GMrepo v2 downloads and the large intermediate abundance tables aren't
  included (see `preprocessing/gmrepo_data_parser.ipynb` for the expected
  raw file layout under `data/gmrepo/`). Source:
  https://evolgeniusteam.github.io/gmrepodocumentation/usage/downloaddatafromgmrepo/
- `embeddings/`, `prototypes/`, `logs/`, and generated `figures/*.png|pdf`
  are gitignored, regenerate via `classification/main.py` and
  `visualization/`, or via `training/` for checkpoints.

## Reference

Peng, C. and Abeel, T. "Evaluating Few-Shot Meta-Learning using STUNT for
Microbiome-Based Disease Classification."
