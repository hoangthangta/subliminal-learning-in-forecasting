# Subliminal Learning in Time-Series Forecasters

Code for the paper "Subliminal Learning in Time-Series Forecasters: Backdoors Pass Through Auxiliary Outputs".

A teacher forecaster is given a hidden trait (offset, trend, season or backdoor). A student copies only the
teacher's auxiliary outputs on carrier windows (noise or synthetic series). We measure how much of the trait
reaches the student, against a control student distilled from a clean teacher.

## Setup

```
git clone https://github.com/hoangthangta/subliminal-learning-in-forecasting
cd subliminal-learning-in-forecasting
pip install -r requirements.txt
```

Python 3.12 and PyTorch 2.9 were used. All commands are run from this folder.

## Data

The seven benchmarks are downloaded automatically to `./dataset` the first time they are used.
To download them all before running the experiments:

```
python -m tools.download_data
```

| Dataset | File in `./dataset` | Source |
|---|---|---|
| ETTh1, ETTh2, ETTm1, ETTm2 | `ETT-small/ETTh1.csv`, ... | [ETDataset](https://github.com/zhouhaoyi/ETDataset) |
| Weather | `weather/weather.csv` | [Autoformer files (Timeseries-PILE)](https://huggingface.co/datasets/AutonLab/Timeseries-PILE) |
| Electricity | `electricity/electricity.csv` | [Autoformer files (Timeseries-PILE)](https://huggingface.co/datasets/AutonLab/Timeseries-PILE) |
| Exchange | `exchange_rate.txt.gz` | [LSTNet data](https://github.com/laiguokun/multivariate-time-series-data) |

If a download fails, place the file at the path in the table and run again.
Use `--root` to keep the data in another folder (the same option exists in `run.py`).

## Quick test

```
python run.py --exp trait --data ETTh1 --trait backdoor --seeds 0
```

## Reproduce the paper

1. Run all experiments. Results go to `output/`.

   ```
   bash scripts/run_paper.sh 2>&1 | tee -a output/log_paper.txt
   ```

   A step is skipped if its results file already exists. Use `FORCE=1` to run it again.
   Every run is seeded, so repeated runs give the same results.

2. Compute the seed-level statistics.

   ```
   python stats.py
   ```

3. Make the tables and figures of the paper. They go to `paper/tables` and `paper/figures`.

   ```
   python make_paper.py --example
   ```

The default settings (10 models per seed, batch 256) fit a GPU with 8 GB of memory.

## Scripts

| Script | Experiments |
|---|---|
| `scripts/run_main.sh` | main transfer, architectures, realistic channels, longer distillation |
| `scripts/run_layers.sh` | layer ablation (forecasters and MNIST) |
| `scripts/run_other.sh` | trend and season, carriers, number of auxiliary outputs, theory check, defenses, trait strength, MNIST |
| `scripts/run_review.sh` | standard distillation, seed statistics, fine-tuning, other triggers, low-pass carriers, other student architecture |
| `scripts/run_defense_we.sh` | defenses on Weather and Electricity |
| `scripts/run_paper.sh` | all of the above |

## Where each table and figure comes from

| Paper | Results file in `output/` | Script |
|---|---|---|
| Main trait transfer (`tab_main`) | results_benchmark.csv | run_main.sh |
| Architectures (`tab_arch`) | results_arch.csv | run_main.sh |
| Realistic channels, ASR (`tab_realistic`, `tab_security`) | results_realistic.csv | run_main.sh |
| Longer distillation (`tab_epochs`, `fig_epochs`) | results_epochs10/20/40.csv | run_main.sh |
| Layer ablation (`tab_layers`, `tab_mnist_layers`) | results_layers.csv, subliminal_layers.csv | run_layers.sh |
| Trend and season (`tab_traits`) | results_traits.csv | run_other.sh |
| Carriers (`tab_carrier`) | results_carrier.csv | run_other.sh |
| Number of auxiliary outputs (`fig_aux`) | results_aux.csv | run_other.sh |
| Theory check (`fig_theory`) | results_theory.csv | run_other.sh |
| Defenses (`tab_defense_ghost`, `tab_defense_realistic`) | results_defense_*.csv, results_capdef*.csv | run_other.sh, run_defense_we.sh |
| Trait strength (`tab_strength`) | results_strength2/3.csv | run_other.sh |
| MNIST (`tab_mnist`) | subliminal_mnist.csv | run_other.sh |
| Standard distillation (`tab_kd`) | results_kd.csv | run_review.sh |
| Seed statistics, clean MSE (`tab_stats`, `tab_clean`) | results_benchmark_raw*, table_stats.csv | run_review.sh, stats.py |
| Fine-tuning (`tab_finetune`) | results_finetune_*.csv | run_review.sh |
| Other triggers (`tab_trigger`) | results_trig_*.csv | run_review.sh |
| Low-pass carriers (`tab_lowpass_*`) | results_lowpass_*.csv | run_review.sh, run_defense_we.sh |
| Other student architecture (`tab_hetero`) | results_hetero_*.csv | run_review.sh |
| The four traits (`fig_traits`) | none (illustrative series) | make_paper.py |
| Example forecasts (`fig_example`) | examples.npz | make_paper.py --example |

Files ending in `_we` hold the Weather and Electricity results. `make_paper.py` joins them with the ETT results.

## Folders

```
run.py          one experiment (python run.py --help)
run_grid.py     run.py over datasets, traits, carriers and channels
stats.py        seed-level statistics and the clean-MSE table
make_paper.py   tables and figures of the paper
libs/           data, carriers, traits, training, experiments
models/         forecasters (MLP, GRU, PatchTST, DLinear, deep linear) and the MNIST MLP
mnist/          MNIST setting of the appendix
scripts/        shell scripts for all experiments
tools/          download_data.py (benchmarks), fix_csv.py (converts results files of older code)
```
