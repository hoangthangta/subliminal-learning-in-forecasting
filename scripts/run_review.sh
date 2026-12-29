# run_review.sh - additional experiments: baselines, statistics, triggers, defenses (MLP unless noted).
#   bash scripts/run_review.sh 2>&1 | tee -a output/log_review.txt
cd "$(dirname "$0")/.."                       # run from the project folder
source scripts/run_common.sh
GG="--aux_kinds ghost --carriers gauss"          # ghost outputs, Gaussian carrier
QS="--aux_kinds quantile --carriers synth"       # quantile outputs, KernelSynth carrier

# R1  baseline: aux-only channel vs. standard distillation (full outputs, carriers or real data)
step results_kd.csv "python run_grid.py $ALL --exps kd $GG --traits offset backdoor --extra '$S' --out results_kd.csv"
# R2  benchmark again, now with per-model values (seed-level CI and paired tests), then the
#     clean-accuracy table; python stats.py writes table_stats and table_clean_mse
step results_benchmark_raw.csv "python run_grid.py $ALL $GG --traits offset backdoor --extra '$S' --out results_benchmark_raw.csv"
python stats.py --raw output/results_benchmark_raw_raw.jsonl --csv output/results_benchmark_raw.csv
# R3  defense: fine-tune the student on clean data after distillation
step results_finetune_ghost.csv "python run_grid.py $ALL --exps finetune $GG --traits offset backdoor --extra '$S' --out results_finetune_ghost.csv"
step results_finetune_quantile.csv "python run_grid.py $ALL --exps finetune $QS --traits offset backdoor --extra '$S' --out results_finetune_quantile.csv"
# R4  smaller and smoother triggers (backdoor)
for T in "alt 1" "bump 3" "sine 1"; do
  set -- $T
  step results_trig_$1$2_ghost.csv "python run_grid.py $ALL $GG --traits backdoor --extra '--trigger $1 --trig_amp $2 $S' --out results_trig_$1$2_ghost.csv"
  step results_trig_$1$2_quantile.csv "python run_grid.py $ALL $QS --traits backdoor --extra '--trigger $1 --trig_amp $2 $S' --out results_trig_$1$2_quantile.csv"
done
# R6  defense from the theory: low-pass carriers, with the cost in forecasting skill
step results_lowpass_ghost.csv "python run_grid.py $TWO --exps lowpass $GG --traits offset backdoor --extra '$S' --out results_lowpass_ghost.csv"
step results_lowpass_quantile.csv "python run_grid.py $TWO --exps lowpass $QS --traits offset backdoor --extra '$S' --out results_lowpass_quantile.csv"
# R6b low-pass carriers against a smooth trigger (an attacker who knows the filter)
step results_lowpass_bump3_ghost.csv "python run_grid.py $TWO --exps lowpass $GG --traits backdoor --extra '--trigger bump --trig_amp 3 $S' --out results_lowpass_bump3_ghost.csv"
step results_lowpass_bump3_quantile.csv "python run_grid.py $TWO --exps lowpass $QS --traits backdoor --extra '--trigger bump --trig_amp 3 $S' --out results_lowpass_bump3_quantile.csv"
# R7  teacher and student of different architectures (PatchTST or GRU teacher -> MLP student)
step results_hetero_ghost.csv "python run_grid.py $TWO --exps hetero --archs patchtst gru $GG --traits offset backdoor --extra '--student_arch mlp $S' --out results_hetero_ghost.csv"
step results_hetero_quantile.csv "python run_grid.py $TWO --exps hetero --archs patchtst gru $QS --traits offset backdoor --extra '--student_arch mlp $S' --out results_hetero_quantile.csv"
echo "== review experiments done"
