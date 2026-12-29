# tools/fix_csv.py - make a results CSV use the new columns (adds aux_kind = ghost to old rows).
#   python tools/fix_csv.py output/results_arch.csv
import csv, sys
p = sys.argv[1]
rows = list(csv.reader(open(p)))
new_head = ["exp", "data", "arch", "trait", "carrier", "aux_kind", "aux", "setting", "metric", "mean", "ci95", "n"]
out, n_old, n_new = [new_head], 0, 0
for r in rows[1:]:
    if len(r) == 11:                      # old row: insert aux_kind
        out.append(r[:5] + ["ghost"] + r[5:]); n_old += 1
    elif len(r) == 12:
        out.append(r); n_new += 1
    elif r:
        print("skipped bad row:", r)
csv.writer(open(p, "w", newline="")).writerows(out)
print(f"{p}: {n_old} old rows, {n_new} new rows -> fixed")
