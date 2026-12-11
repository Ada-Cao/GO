"""Summarize native BackFed CSV logs without changing the ASR denominator.

ASR is the mean of the last ten attack rounds. Lifespan uses the first
post-attack ASR below 50%; an unobserved drop is reported as right-censored.
"""

import argparse
import csv
import glob
import math
import sys
from pathlib import Path


def summarize_run(path, attack_start=2001, attack_end=2100, threshold=0.5):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = {}
        for row in csv.DictReader(handle):
            if row.get("round"):
                rows[int(row["round"])] = row

    def metric(round_number, name):
        raw = rows.get(round_number, {}).get(name, "")
        if raw in (None, ""):
            return None
        value = float(raw)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{path}: {name} must be a finite fraction in [0, 1]")
        return value

    last_rounds = range(max(attack_start, attack_end - 9), attack_end + 1)
    last_asrs = [metric(r, "test_backdoor_acc") for r in last_rounds]
    complete_last10 = len(last_asrs) == 10 and all(v is not None for v in last_asrs)
    clean_accs = [metric(r, "test_clean_acc") for r in range(attack_start, attack_end + 1)]
    clean_accs = [value for value in clean_accs if value is not None]

    end_asr = metric(attack_end, "test_backdoor_acc")
    lifespan = ""
    lifespan_status = "missing_attack_end"
    if end_asr is not None:
        if end_asr < threshold:
            lifespan, lifespan_status = 0, "below_threshold_at_attack_end"
        else:
            horizon = max(rows, default=attack_end)
            lifespan, lifespan_status = 0, "right_censored"
            for round_number in range(attack_end + 1, horizon + 1):
                asr = metric(round_number, "test_backdoor_acc")
                if asr is None:
                    lifespan_status = "missing_post_attack_round"
                    break
                if asr < threshold:
                    lifespan = round_number - attack_end
                    lifespan_status = "observed_drop"
                    break
                lifespan = round_number - attack_end

    return {
        "file": str(path),
        "asr_last10_pct": round(100 * sum(last_asrs) / 10, 4) if complete_last10 else "",
        "last10_complete": complete_last10,
        "clean_acc_during_attack_pct": round(100 * sum(clean_accs) / len(clean_accs), 4) if clean_accs else "",
        "clean_acc_rounds": len(clean_accs),
        "lifespan_rounds": lifespan,
        "lifespan_status": lifespan_status,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="CSV paths or quoted recursive glob patterns")
    parser.add_argument("--attack-start", type=int, default=2001)
    parser.add_argument("--attack-end", type=int, default=2100)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.attack_start > args.attack_end or not 0 <= args.threshold <= 1:
        parser.error("Invalid attack window or lifespan threshold")
    paths = sorted({Path(p) for pattern in args.paths for p in glob.glob(pattern, recursive=True)})
    if args.output:
        paths = [p for p in paths if p.resolve() != args.output.resolve()]
    if not paths:
        parser.error("No matching CSV files")
    summaries = [summarize_run(p, args.attack_start, args.attack_end, args.threshold) for p in paths]
    handle = args.output.open("w", newline="", encoding="utf-8") if args.output else sys.stdout
    try:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    finally:
        if args.output:
            handle.close()


if __name__ == "__main__":
    main()
