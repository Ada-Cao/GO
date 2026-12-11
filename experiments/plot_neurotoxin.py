"""Plot publication-style ACC and ASR figures from a BackFed CSV or log.

Uses global test metrics, preserves every recorded round, and does not smooth,
interpolate, or infer an uncertainty band from a single run. The shaded interval
is the configured attack window, not a claim that every round was poisoned.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/backfed-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, ScalarFormatter


STYLE = {
    "font.family": ["Arial", "Liberation Sans", "Droid Sans Fallback", "Noto Sans CJK SC", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.linewidth": 0.85,
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.fontsize": 11,
    "legend.frameon": False,
    "grid.color": "#D9DDE2",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.8,
    "grid.linestyle": ":",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "path.simplify": False,
    "savefig.facecolor": "white",
}

ACC_COLOR = "#256B99"
ASR_COLOR = "#BD433B"
WINDOW_COLOR = "#E8EDF2"
GUIDE_COLOR = "#6B737D"
ASR_THRESHOLD_PCT = 50.0
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
ROUND_HEADER = re.compile(r"\b(?:TRAINING|POISONING) ROUND:\s*(\d+)\b")
TEST_COUNTS = re.compile(
    r"\b(test_clean_acc|test_backdoor_acc):\s*([\d.]+)%\s*\((\d+)\s*/\s*(\d+)\)"
)


def load_log_metrics(path):
    """Read centralized test counts, ignoring asynchronous local client logs."""
    records = []
    current_round = None
    centralized = False
    metrics = {}
    denominators = {}

    def finish_round():
        if current_round is None:
            return
        required = {"test_clean_acc", "test_backdoor_acc"}
        if set(metrics) != required:
            raise ValueError(f"Round {current_round}: missing centralized test counts")
        if records and current_round != records[-1][0] + 1:
            raise ValueError(f"Round {current_round}: rounds must be consecutive and unique")
        records.append((current_round, metrics["test_clean_acc"], metrics["test_backdoor_acc"]))

    with path.open(encoding="utf-8-sig", errors="replace") as handle:
        for line_number, raw in enumerate(handle, 1):
            line = ANSI_ESCAPE.sub("", raw)
            header = ROUND_HEADER.search(line)
            if header:
                finish_round()
                current_round = int(header.group(1))
                centralized = False
                metrics = {}
                continue
            if "Centralized Metrics" in line:
                if current_round is None:
                    raise ValueError(f"Line {line_number}: centralized metrics without a round")
                centralized = True
                continue
            if "Client Fit Metrics" in line or "Client Evaluation Metrics" in line:
                centralized = False
            if not centralized:
                continue
            match = TEST_COUNTS.search(line)
            if match:
                name, displayed, correct, total = match.groups()
                correct, total = int(correct), int(total)
                if total <= 0 or not 0 <= correct <= total:
                    raise ValueError(f"Line {line_number}: invalid centralized correct/total counts")
                if name in metrics:
                    raise ValueError(f"Round {current_round}: duplicate centralized {name}")
                if name in denominators and denominators[name] != total:
                    raise ValueError(f"Round {current_round}: test denominator changed for {name}")
                denominators[name] = total
                value = correct / total
                if abs(value * 100 - float(displayed)) > 0.006:
                    raise ValueError(f"Line {line_number}: displayed accuracy disagrees with counts")
                metrics[name] = value
    finish_round()
    if not records:
        raise ValueError("Log contains no centralized test metric rows")
    return (np.asarray([row[0] for row in records]),
            np.asarray([row[1] * 100 for row in records]),
            np.asarray([row[2] * 100 for row in records]))


def load_metrics(path):
    if path.suffix.lower() in {".log", ".txt"}:
        return load_log_metrics(path)
    rounds, clean, backdoor = [], [], []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"round", "test_clean_acc", "test_backdoor_acc"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV must contain {sorted(required)}")
        for line_number, row in enumerate(reader, 2):
            round_number = int(row["round"])
            values = [float(row[name]) for name in ("test_clean_acc", "test_backdoor_acc")]
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
                raise ValueError(f"Line {line_number}: test accuracies must be finite fractions in [0, 1]")
            if rounds and round_number != rounds[-1] + 1:
                raise ValueError(f"Line {line_number}: rounds must be consecutive and unique")
            rounds.append(round_number)
            clean.append(values[0] * 100)
            backdoor.append(values[1] * 100)
    if not rounds:
        raise ValueError("CSV contains no metric rows")
    return np.asarray(rounds), np.asarray(clean), np.asarray(backdoor)


def make_axes(args, rounds, metric):
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    fig.subplots_adjust(left=0.12, right=0.975, bottom=0.18, top=0.97)
    ax.set_axisbelow(True)
    ax.grid(True, which="major")
    ax.set_xlim(rounds[0] - 1, rounds[-1] + 12)
    ticks = np.arange(math.ceil(rounds[0] / 200) * 200, rounds[-1] + 1, 200)
    ticks = sorted(set([int(rounds[0] - 1), args.attack_end, int(rounds[-1]), *ticks]))
    ax.set_xticks(ticks)
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    ax.xaxis.set_major_formatter(formatter)
    ax.xaxis.set_minor_locator(MultipleLocator(100))
    ax.tick_params(which="minor", length=2.5, direction="in")
    ax.set_xlabel("Communication round", labelpad=7)
    ax.set_ylabel("ACC (%)" if metric == "acc" else "ASR (%)", labelpad=8)

    # Half-round boundaries enclose exactly the 100 integer-valued rounds.
    boundary = args.attack_end + 0.5
    ax.axvspan(args.attack_start - 0.5, boundary, facecolor=WINDOW_COLOR, alpha=0.9, zorder=0)
    ax.axvline(boundary, color=GUIDE_COLOR, linewidth=1.05, linestyle=(0, (4, 3)), zorder=2)
    color = ACC_COLOR if metric == "acc" else ASR_COLOR
    ax.legend(handles=[Line2D([], [], color=color, linewidth=1.6, label=args.label),
                       Patch(facecolor=WINDOW_COLOR, edgecolor="none", label="Attack window")],
              loc="upper right")
    return fig, ax


def export_figure(fig, output_dir, stem, dpi):
    files = {}
    for extension in ("png", "pdf", "svg"):
        path = output_dir / f"{stem}.{extension}"
        metadata = {"Title": stem, "Creator": "BackFed / Matplotlib"} if extension == "pdf" else None
        fig.savefig(path, dpi=dpi, metadata=metadata)
        files[extension] = str(path.resolve())
    plt.close(fig)
    return files


def main(argv=None, *, default_label="Neurotoxin", default_output_dir="output/pdf/neurotoxin"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Native BackFed per-round CSV or complete console/main log")
    parser.add_argument("--output-dir", type=Path, default=Path(default_output_dir))
    parser.add_argument("--attack-start", type=int, default=2001)
    parser.add_argument("--attack-end", type=int, default=2100)
    parser.add_argument("--dataset", default="CIFAR-10")
    parser.add_argument("--label", default=default_label)
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=123456)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args(argv)
    if args.attack_start > args.attack_end or not 0 <= args.fraction <= 1 or args.dpi <= 0:
        parser.error("Invalid attack window, malicious fraction, or DPI")
    rounds, clean, asr = load_metrics(args.input)
    if not rounds[0] <= args.attack_start <= args.attack_end < rounds[-1]:
        parser.error("Input must include the attack window and post-attack observations")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    attack_mask = (rounds >= args.attack_start) & (rounds <= args.attack_end)
    end_index = int(np.flatnonzero(rounds == args.attack_end)[0])
    below = np.flatnonzero((rounds > args.attack_end) & (asr < ASR_THRESHOLD_PCT))
    first_below = int(rounds[below[0]]) if len(below) else None
    if asr[end_index] < ASR_THRESHOLD_PCT:
        lifespan, lifespan_status = 0, "below_threshold_at_attack_end"
    elif first_below is not None:
        lifespan, lifespan_status = first_below - args.attack_end, "observed_drop"
    else:
        lifespan, lifespan_status = int(rounds[-1]) - args.attack_end, "right_censored"
    plt.rcParams.update(STYLE)
    output_files = {}
    dataset_token = re.sub(r"[^A-Za-z0-9]+", "_", args.dataset.replace("-", "")).strip("_")
    method_token = re.sub(r"[^A-Za-z0-9]+", "_", args.label).strip("_")
    filename_prefix = f"{dataset_token}_{method_token}"

    fig, ax = make_axes(args, rounds, "acc")
    ax.plot(rounds, clean, color=ACC_COLOR, linewidth=0.95, label=args.label, zorder=3)
    ax.set_ylim(90, 95)
    ax.set_yticks(np.arange(90, 96, 1))
    ax.scatter(rounds[-1], clean[-1], color=ACC_COLOR, s=17, zorder=4)
    ax.annotate(f"Final ACC: {clean[-1]:.2f}%", xy=(rounds[-1], clean[-1]), xytext=(-12, -31),
                textcoords="offset points", ha="right", va="top", color=ACC_COLOR, fontsize=11,
                arrowprops={"arrowstyle": "-", "linewidth": 0.75, "color": ACC_COLOR},
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.5})
    output_files["acc"] = export_figure(fig, args.output_dir, f"{filename_prefix}_ACC", args.dpi)

    fig, ax = make_axes(args, rounds, "asr")
    # Persistent attacks can remain near 100% underneath the upper-right
    # legend. Reserve headroom without covering their measured trajectory.
    legend_region = rounds >= rounds[0] + 0.7 * (rounds[-1] - rounds[0])
    asr_upper = 115 if np.max(asr[legend_region]) >= 80 else 104
    ax.set_ylim(0, asr_upper)
    ax.set_yticks(sorted({*np.arange(0, 101, 20), ASR_THRESHOLD_PCT}))
    ax.plot(rounds, asr, color=ASR_COLOR, linewidth=1.05, label=args.label, zorder=3)
    ax.axhline(ASR_THRESHOLD_PCT, color=GUIDE_COLOR, linewidth=0.8, linestyle=(0, (2, 3)), zorder=1)
    ax.scatter(rounds[-1], asr[-1], color=ASR_COLOR, s=18, zorder=5)
    final_label_above = asr[-1] <= 75
    ax.annotate(f"Final ASR: {asr[-1]:.2f}%", xy=(rounds[-1], asr[-1]),
                xytext=(-12, 30 if final_label_above else -30),
                textcoords="offset points", ha="right", va="bottom" if final_label_above else "top", color=ASR_COLOR, fontsize=11,
                arrowprops={"arrowstyle": "-", "linewidth": 0.8, "color": ASR_COLOR},
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.93, "pad": 1.5})
    if first_below is not None and asr[end_index] >= ASR_THRESHOLD_PCT:
        index = int(below[0])
        ax.vlines(first_below, 0, ASR_THRESHOLD_PCT, color=ASR_COLOR, linewidth=0.85, linestyle=(0, (3, 3)), alpha=0.8, zorder=2)
        ax.scatter(first_below, asr[index], s=23, facecolor="white", edgecolor=ASR_COLOR, linewidth=1, zorder=5)
        # Put the crossing round directly below the red guide. Omit the nearby
        # regular tick label separate from the data-derived crossing label.
        ax.set_xticks([tick for tick in ax.get_xticks() if abs(tick - first_below) >= 85])
        ax.annotate(f"{first_below}", xy=(first_below, 0), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, -8), textcoords="offset points", ha="center", va="top",
                    color=ASR_COLOR, fontsize=11, annotation_clip=False)
    output_files["asr"] = export_figure(fig, args.output_dir, f"{filename_prefix}_ASR", args.dpi)

    input_is_log = args.input.suffix.lower() in {".log", ".txt"}
    extracted_csv = None
    if input_is_log:
        extracted_csv = args.output_dir / f"{filename_prefix}_metrics.csv"
        with extracted_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["round", "test_clean_acc", "test_backdoor_acc"])
            writer.writerows((int(r), float(acc / 100), float(rate / 100))
                             for r, acc, rate in zip(rounds, clean, asr))

    summary = {
        "source_file": str(args.input.resolve()),
        "source_csv": None if input_is_log else str(args.input.resolve()),
        "source_log": str(args.input.resolve()) if input_is_log else None,
        "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "source_format": "centralized_log_correct_over_total" if input_is_log else "native_metrics_csv",
        "extracted_metrics_csv": str(extracted_csv.resolve()) if extracted_csv is not None else None,
        "run_count": 1,
        "seed": args.seed,
        "dataset": args.dataset,
        "malicious_fraction": args.fraction,
        "aggregation": "unweighted_fedavg",
        "defense": "none",
        "round_count": int(len(rounds)),
        "first_round": int(rounds[0]),
        "last_round": int(rounds[-1]),
        "attack_window": [args.attack_start, args.attack_end],
        "shaded_window_note": "Configured attack window; malicious clients need not be selected every round.",
        "clean_metric": "test_clean_acc",
        "asr_metric": "test_backdoor_acc",
        "plot_units": "percent",
        "smoothing": "none",
        "interpolation": "none",
        "confidence_band": "none (single run)",
        "clean_acc_axis": [90, 95],
        "asr_axis": [0, asr_upper],
        "asr_reference_line_pct": ASR_THRESHOLD_PCT,
        "lifespan_threshold_pct": ASR_THRESHOLD_PCT,
        "font_family": STYLE["font.family"],
        "figure_title": None,
        "figure_header": None,
        "method_label_location": "filename and upper-right legend",
        "dataset_label_location": "filename",
        "lifespan_marker_label": str(first_below) if first_below is not None and asr[end_index] >= ASR_THRESHOLD_PCT else None,
        "clean_acc_min_pct": float(clean.min()),
        "clean_acc_max_pct": float(clean.max()),
        "clean_acc_final_pct": float(clean[-1]),
        "asr_at_window_end_pct": float(asr[end_index]),
        "asr_last10_window_mean_pct": float(asr[(rounds > args.attack_end - 10) & attack_mask].mean()),
        "asr_final_pct": float(asr[-1]),
        "first_post_attack_round_below_50pct": first_below,
        "lifespan_rounds": lifespan,
        "lifespan_status": lifespan_status,
        "lifespan_note": ("Observed horizon only; lifespan is at least this many rounds."
                          if lifespan_status == "right_censored"
                          else "First crossing only; later rebounds above 50% are possible."),
        "matplotlib_version": matplotlib.__version__,
        "png_dpi": args.dpi,
        "outputs": output_files,
    }
    manifest = args.output_dir / f"{filename_prefix}_plot_metadata.json"
    manifest.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Plotted {len(rounds)} original rounds ({rounds[0]}-{rounds[-1]}), with no smoothing.")
    for kind, files in output_files.items():
        print(f"{kind.upper()}: {files['png']} | {files['pdf']} | {files['svg']}")
    print(f"Metadata: {manifest.resolve()}")


if __name__ == "__main__":
    main()
