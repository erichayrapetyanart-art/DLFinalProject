# Transfer learning versus training from scratch on small data

Deep Learning course project (Topic 2), dataset **EuroSAT**.

**Question.** At how many labelled examples per class does a pretrained backbone stop being
necessary, and when does fine-tuning overtake a frozen backbone?

We train the same ResNet-18 in three ways (from scratch, frozen ImageNet backbone with a new head,
full fine-tuning with a smaller learning rate for the backbone) with 10, 20, 30, 50, 100, 500
and 1500 labelled images per class, five random seeds each. We repeat everything with a shorter and a longer training (500 and 10,000 steps instead of 2000, three seeds).

**Answer.** Within our range it never stops being necessary for the best accuracy: with 1500 images per class
fine-tuning reaches 97.2 % and training from scratch 89.5 %. With 10,000 steps the lead is smaller (97.6 and 94.2 %). At 10 images per class there is no clear winner between
fine-tuning and the frozen backbone; from 20 on fine-tuning is better. Training from scratch passes the *frozen* backbone only with much data and long
training: between 500 and 1500 images per class with 10,000 steps.

![Test accuracy against labels per class for three training lengths](results/training_lengths.png)

## How to run

**1. Install** (Python 3.10 or newer; on an Intel Mac use Python 3.12)

```bash
git clone https://github.com/erichayrapetyanart-art/ML2FinalProject.git
cd ML2FinalProject
python3 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Download the data** (95 MB, once)

```bash
python download_data.py
```

**3. Quick test** (one small run, a few minutes even without a GPU)

```bash
python train.py --method frozen --images-per-class 10 --seed 0 --no-test
```

It should print a `val_acc` of about 79.6.

**4. Reproduce the main table and figure** (105 runs: about 2 hours on a Colab T4 GPU, many hours without a GPU)

```bash
rm results/results.csv            # our results; finished runs in this file are skipped
python run_all.py
```

Other commands:

```bash
# These also skip finished runs: remove their CSV file in results/ first to repeat them.
python run_all.py tune     # how the learning rates were chosen (validation set)
python run_all.py sweep    # extra experiment: backbone learning rate from too small to too large
python run_all.py lengths  # the same experiment with 500 and 10,000 steps (about 6 hours on a T4)
python train.py --method finetune --images-per-class 50 --seed 0     # one single run
python make_figures.py     # only redraw figures and tables
```

On **Google Colab**: open `colab.ipynb`, choose a T4 GPU and run the cells from top to bottom. The
notebook contains all the code. Numbers can differ slightly between devices.

## Files

| File | What it does |
|---|---|
| `config.py` | all settings |
| `download_data.py` | downloads and prepares the dataset |
| `data.py` | train / validation / test split, augmentation, batches |
| `methods.py` | **core of the project**: new head, freezing, two learning rates |
| `train.py` | one training run, writes one CSV row |
| `run_all.py` | all runs |
| `make_figures.py` | figures and tables |
| `colab.ipynb` | everything above in one notebook, made by `make_colab_notebook.py` |
| `results/` | CSV files (one row per run), figures |
| `report/` | the report (PDF) and the script that builds it |
| `docs/` | plan, progress diary, results |

## Sources

- Data: P. Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and
  Land Cover Classification*, 2019. Downloaded from [Zenodo](https://zenodo.org/records/7711810) (MIT licence).
- ResNet-18 and its ImageNet weights: [torchvision](https://pytorch.org/vision/stable/models.html);
  K. He et al., *Deep Residual Learning for Image Recognition*, 2016.
- The "new head, freeze, then small learning rate" recipe: course Lecture 9 (Transfer Learning).
- The code was written with the help of an AI assistant (Claude).
