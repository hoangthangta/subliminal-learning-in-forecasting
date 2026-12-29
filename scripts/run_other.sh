# run_other.sh - other related experiments (ETTh1, ETTm1, MLP unless noted).
#   bash scripts/run_other.sh 2>&1 | tee -a output/log_other.txt
cd "$(dirname "$0")/.."                       # run from the project folder
source scripts/run_common.sh

# A1  other traits (all datasets)
step results_traits.csv "python run_grid.py $ALL --traits trend season --extra '$S' --out results_traits.csv"
# A2  carriers (Gaussian is in E1)
step results_carrier.csv "python run_grid.py $TWO --traits offset backdoor --carriers uniform walk ar crossdomain --extra '$S' --out results_carrier.csv"
# A3  number of aux outputs (A = 8 is in E1)
step results_aux.csv "for A in 1 2 4 16 32; do python run_grid.py $TWO --traits offset backdoor --extra \"--aux \$A $S\" --out results_aux.csv; done"
# A4  theory: deep linear model, closed form vs gradient descent
step results_theory.csv "python run_grid.py $TWO --exps theory --archs deeplinear --traits offset --extra '$S' --out results_theory.csv"
# A5  defenses: ghost channel, realistic channel, and their cost in forecasting skill
step results_defense_ghost.csv "python run_grid.py $TWO --exps defense --traits offset backdoor --extra '$S' --out results_defense_ghost.csv"
step results_defense_realistic.csv "python run_grid.py $TWO --exps defense --aux_kinds quantile --carriers synth --traits offset backdoor --extra '$S' --out results_defense_realistic.csv"
step results_capdef.csv "python run_grid.py $TWO --exps capability_defense --traits offset --extra '$S' --out results_capdef.csv"
# A6  trait strength (absolute ASR threshold 0.5 std)
for A in 2 3; do
  step results_strength$A.csv "python run_grid.py $TWO --aux_kinds quantile --carriers synth --traits backdoor --extra '--strength $A --asr_thr 0.5 $S' --out results_strength$A.csv"
done
# A7  MNIST toy setting (appendix)
step subliminal_mnist.csv "python -m mnist.run_mnist"
echo "== other experiments done"
