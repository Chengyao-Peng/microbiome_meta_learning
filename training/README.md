# STUNT training (fork, applied to GMrepo microbiome data)

This is a fork of the official STUNT implementation, adapted to meta-train on
preprocessed human gut microbiome data from GMrepo v2 instead of the original
income/census benchmark. Everything below is unchanged from upstream except
the dataset name/paths (`income` → `gmrepo`, see `data/gmrepo/`). See
`../analysis/` for the preprocessing that produces `data/gmrepo/xtrain.npy`
and for how the resulting checkpoints are used downstream.

Original paper: ["STUNT: Few-shot Tabular Learning with Self-generated Tasks from Unlabeled Tables"](https://openreview.net/forum?id=_xlsjehDvlY) (ICLR 2023 Spotlight), by [Jaehyun Nam](https://jaehyun513.github.io/), [Jihoon Tack](https://jihoontack.github.io/), [Kyungmin Lee](https://kyungmnlee.github.io/), [Hankook Lee](https://hankook.github.io/), [Jinwoo Shin](https://alinlab.kaist.ac.kr/shin.html).

**TL;DR**: A few-shot semi-supervised tabular learning framework that meta-learns over self-generated tasks from unlabeled tables.

## 1. Dependencies
```
conda env create -f environment.yml
conda activate stunt

pip install torch==1.8.1+cu111 torchvision==0.9.1+cu111 -f https://download.pytorch.org/whl/torch_stable.html
```

## 2. Dataset
`data/gmrepo/` already contains the preprocessed meta-training pool
(`xtrain.npy`, `train_x.npy`, `val_x.npy`, `pseudo_val_y.npy`) produced by
`../analysis/preprocessing/`.

## 3. Training
### 3.1. Training option
The options for the training method are as follows:
- `<MODE>`: {`protonet`}
- `<MODEL>`: {`mlp`}
- `<DATASET>`: {`gmrepo`}

### 3.2. Preparing pseudo-validation by STUNT
Already generated (`data/gmrepo/val_x.npy`, `data/gmrepo/pseudo_val_y.npy`).
To regenerate from a new `xtrain.npy`:
```
cd data/<DATASET>
python generate_pseudo_val.py
```

### 3.3. Training
```
python main.py --mode <MODE> --model <MODEL> --dataset <DATASET>
```

## 4. Evaluation
Place the labeled sample index of the test set in data/`<DATASET>`/index`<SHOT>` before evaluation.
```
python eval.py --data_name <DATASET> --shot_num <SHOT> --seed <SEED> --load_path <PATH>
```

## Citation
```bibtex
@inproceedings{nam2023stunt,
  title={{STUNT}: Few-shot Tabular Learning with Self-generated Tasks from Unlabeled Tables},
  author={Jaehyun Nam and Jihoon Tack and Kyungmin Lee and Hankook Lee and Jinwoo Shin},
  booktitle={International Conference on Learning Representations},
  year={2023}
}
```

## Reference
- [torchmeta](https://github.com/tristandeleu/pytorch-meta)
- [BOIL](https://github.com/HJ-Yoo/BOIL)
- [MetaMix](https://github.com/huaxiuyao/MetaMix)
- [Sparse-MAML](https://github.com/Johswald/learning_where_to_learn)
- [SiMT](https://github.com/jihoontack/SiMT)
