# Few-Shot Meta-Learning (STUNT) for Microbiome-Based Disease Classification

Code for evaluating [STUNT](https://openreview.net/forum?id=_xlsjehDvlY) (Few-shot
Tabular Learning with Self-generated Tasks from Unlabeled Tables, ICLR 2023) on
few-shot microbiome-based disease classification. STUNT is meta-trained
self-supervised on unlabeled gut metagenomic profiles from
[GMrepo v2](https://gmrepo.humangut.info/), then evaluated few-shot on 5
held-out disease cohorts (IBD, T1D, GDM, RA, NAFLD) against raw-feature
baselines (Prototypical Network, Logistic Regression, Random Forest).

## Structure

- [`training/`](training/): STUNT meta-training, a fork of the official
  implementation adapted to GMrepo data. Produces the checkpoints used by
  `analysis/`.
- [`analysis/`](analysis/): raw data preprocessing, few-shot classification
  with the trained checkpoints, statistical analysis, and figures.

Run order: `training/` to meta-train STUNT, then `analysis/preprocessing/`,
`analysis/classification/`, `analysis/stats/`, `analysis/visualization/`.
Details in each subfolder's README.


## License

MIT, see [LICENSE](LICENSE).
