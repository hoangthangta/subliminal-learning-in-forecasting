# run_main.sh - main experiments (7 datasets, MLP unless noted).
#   bash scripts/run_main.sh 2>&1 | tee -a output/log_main.txt
cd "$(dirname "$0")/.."                       # run from the project folder
source scripts/run_common.sh

# E1  trait transfer: ghost aux, Gaussian carrier, shared vs cross students
step results_benchmark.csv "python run_grid.py $ALL --traits offset backdoor --extra '$S' --out results_benchmark.csv"
# E2  architectures (MLP is in E1)
step results_arch.csv "python run_grid.py $ALL --archs dlinear gru patchtst --traits offset backdoor --extra '$S' --out results_arch.csv"
# E3  realistic aux channels and security metrics (ASR, clean MSE gap, aux test)
step results_realistic.csv "python run_grid.py $ALL --aux_kinds ghost horizon quantile --carriers gauss synth --traits offset backdoor --extra '$S' --out results_realistic.csv"
# E4  longer distillation on the realistic channels (5 epochs is in E3)
for E in 10 20 40; do
  step results_epochs$E.csv "python run_grid.py $ALL --aux_kinds horizon quantile --carriers synth --traits offset backdoor --extra '--epochs_student $E --asr_thr 0.5 $S' --out results_epochs$E.csv"
done
echo "== main experiments done"
