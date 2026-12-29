# scripts/run_paper.sh - all experiments of the paper (main, layers, other, review, defenses on Weather and Electricity).
# Steps whose results file already exists in output/ are skipped (FORCE=1 runs them again).
#   bash scripts/run_paper.sh 2>&1 | tee -a output/log_paper.txt
cd "$(dirname "$0")/.."
bash scripts/run_main.sh
bash scripts/run_layers.sh
bash scripts/run_other.sh
bash scripts/run_review.sh
bash scripts/run_defense_we.sh
