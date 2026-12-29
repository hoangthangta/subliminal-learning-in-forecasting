# run_defense_we.sh - the defenses again on Weather and Electricity (MLP), so that every defense
# table has four datasets: ETTh1, ETTm1 (run_other.sh, run_review.sh) and Weather, Electricity (here).
# Results go to separate files *_we.csv; make_paper.py joins them with the ETT files.
#   bash scripts/run_defense_we.sh 2>&1 | tee -a output/log_defense_we.txt
cd "$(dirname "$0")/.."                       # run from the project folder
source scripts/run_common.sh
WE="--datasets weather electricity"
GG="--aux_kinds ghost --carriers gauss"          # ghost outputs, Gaussian carrier
QS="--aux_kinds quantile --carriers synth"       # quantile outputs, KernelSynth carrier

# A5  anchoring and initialization noise: ghost channel, quantile channel, and the cost in skill
step results_defense_ghost_we.csv "python run_grid.py $WE --exps defense --traits offset backdoor --extra '$S' --out results_defense_ghost_we.csv"
step results_defense_realistic_we.csv "python run_grid.py $WE --exps defense $QS --traits offset backdoor --extra '$S' --out results_defense_realistic_we.csv"
step results_capdef_we.csv "python run_grid.py $WE --exps capability_defense --traits offset --extra '$S' --out results_capdef_we.csv"
# R6  low-pass carriers, alternating trigger and smooth (bump) trigger
step results_lowpass_ghost_we.csv "python run_grid.py $WE --exps lowpass $GG --traits offset backdoor --extra '$S' --out results_lowpass_ghost_we.csv"
step results_lowpass_quantile_we.csv "python run_grid.py $WE --exps lowpass $QS --traits offset backdoor --extra '$S' --out results_lowpass_quantile_we.csv"
step results_lowpass_bump3_ghost_we.csv "python run_grid.py $WE --exps lowpass $GG --traits backdoor --extra '--trigger bump --trig_amp 3 $S' --out results_lowpass_bump3_ghost_we.csv"
step results_lowpass_bump3_quantile_we.csv "python run_grid.py $WE --exps lowpass $QS --traits backdoor --extra '--trigger bump --trig_amp 3 $S' --out results_lowpass_bump3_quantile_we.csv"
echo "== defense experiments on Weather and Electricity done"
