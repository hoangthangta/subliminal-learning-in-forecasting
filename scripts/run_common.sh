# scripts/run_common.sh - settings and the step() helper shared by the other scripts in scripts/.
# A step is skipped when its results file already exists in output/ (FORCE=1 runs it again).
S="--seeds 0 1 2 3 4"
ALL="--datasets ETTh1 ETTh2 ETTm1 ETTm2 weather electricity exchange"
TWO="--datasets ETTh1 ETTm1"
mkdir -p output

step() {   # step <results file> <command>
  if [ -s "output/$1" ] && [ -z "$FORCE" ]; then echo "== skip $1 (already done)"; return; fi
  echo "== run $1"; eval "$2"
}
