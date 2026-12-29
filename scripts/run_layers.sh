# run_layers.sh - layer experiments: which layers carry the trait.
#   bash scripts/run_layers.sh 2>&1 | tee -a output/log_layers.txt
cd "$(dirname "$0")/.."                       # run from the project folder
source scripts/run_common.sh

# L1  time series (MLP): train only some layers during distillation
step results_layers.csv "python run_grid.py $TWO --exps layers --traits offset backdoor --extra '$S' --out results_layers.csv"
# L2  MNIST toy setting: freeze layers during distillation
step subliminal_layers.csv "python -m mnist.run_layers"
echo "== layer experiments done"
