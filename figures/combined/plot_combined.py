"""读取一个文件夹中的所有 CSV，绘制组合 ACC、ASR，各保存为 PNG 和 PDF。

直接运行：按提示输入 CSV 文件夹、输出文件夹、每个 CSV 的图例标签。
文件夹直接回车：读取 figures/CSV，输出到 figures/combined/results。
也可传入路径：python plot_combined.py "CSV文件夹" "输出文件夹"
修改训练区间：在命令最后加 --attack-end 2100 --clean-rounds 1000

CSV 必须有 round、test_clean_acc、test_backdoor_acc 三列，准确率为 0~1。
完整绘制 CSV 中的原始数据，不平滑，不改变通信轮次。
只在攻击结束后的指定轮数内寻找 ASR 首次低于 50% 的位置。
即使之后回升到 50% 以上，也保留这条虚线；一直未低于 50% 则不画。
依赖：matplotlib（未安装时运行 pip install matplotlib）。
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无桌面的服务器也可以保存图片。
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# 常用设置：攻击结束的下一轮开始计入干净训练。
ATTACK_END = 2100
CLEAN_ROUNDS = 1000
ASR_THRESHOLD = 50.0
DPI = 600
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_DIR = SCRIPT_DIR.parent / "CSV"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "results"

# 按 CSV 文件名的排序依次使用这些颜色，可自行修改。
COLORS = ["#F07835", "#F5C75A", "#97BE72", "#5B7694", "#F4474C",
          "#9467BD", "#17BECF", "#E377C2", "#8C564B", "#7F7F7F"]


def read_csv(csv_path):
    """读取测试集 ACC、ASR，并把 0~1 转换为百分数。"""
    rounds, acc, asr = [], [], []
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"round", "test_clean_acc", "test_backdoor_acc"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("缺少 round、test_clean_acc 或 test_backdoor_acc 列。")
        for line, row in enumerate(reader, start=2):
            try:
                current_round = int(row["round"])
                clean = float(row["test_clean_acc"])
                backdoor = float(row["test_backdoor_acc"])
            except (TypeError, ValueError):
                raise ValueError(f"第 {line} 行的轮次或测试准确率为空，或不是有效数字。")
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (clean, backdoor)):
                raise ValueError(f"第 {line} 行的测试准确率必须在 0~1 之间。")
            if rounds and current_round <= rounds[-1]:
                raise ValueError("round 必须从小到大排列，且不能重复。")
            rounds.append(current_round)
            acc.append(clean * 100)
            asr.append(backdoor * 100)
    if not rounds:
        raise ValueError("CSV 中没有数据。")
    return rounds, acc, asr


def find_first_drop(rounds, asr, attack_end, clean_rounds):
    """只检查 attack_end + 1 到 attack_end + clean_rounds，包含最后一轮。"""
    for current_round, value in zip(rounds, asr):
        if attack_end < current_round <= attack_end + clean_rounds and value < ASR_THRESHOLD:
            return current_round
    return None


def plot_combined(curves, metric, output_dir, attack_end):
    """每种攻击画一条曲线，ACC 和 ASR 使用相同的标签及颜色。"""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.22, top=0.83)

    for curve in curves:
        ax.plot(curve["rounds"], curve[metric], color=curve["color"],
                linewidth=1.2, label=curve["label"])
        # 和示例一样，虚线贯穿 ASR 绘图区，颜色与对应攻击的曲线一致。
        if metric == "ASR" and curve["drop_round"] is not None:
            ax.axvline(curve["drop_round"], color=curve["color"],
                       linestyle="--", linewidth=1.2, alpha=0.85)

    left = min(curve["rounds"][0] for curve in curves) - 1
    right = max(curve["rounds"][-1] for curve in curves)
    ax.set_xlim(left, right + (right - left) * 0.015)
    ticks = {left, right}
    if left <= attack_end <= right:
        ticks.add(attack_end)
    for tick in MaxNLocator(nbins=6, integer=True).tick_values(left, right):
        if left <= tick <= right and all(abs(tick - t) > (right - left) * 0.065 for t in ticks):
            ticks.add(int(tick))
    ax.set_xticks(sorted(ticks))
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Communication round", labelpad=8)
    ax.set_ylabel(f"{metric} (%)", labelpad=8)

    if metric == "ASR":
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 20, 40, 50, 60, 80, 100])
        ax.axhline(ASR_THRESHOLD, color="#BBBBBB", linestyle=":", linewidth=0.8, zorder=0)
    else:
        values = [v for curve in curves for v in curve["ACC"]]
        ax.set_ylim(max(0, math.floor((min(values) - 1) / 5) * 5),
                    min(100, math.ceil((max(values) + 1) / 5) * 5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

    # 图例放在图的最上方；超过 5 个攻击时自动换行。
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=min(len(curves), 5), fontsize=11, handlelength=2,
              columnspacing=1.0, handletextpad=0.5, frameon=True)
    for extension in ("png", "pdf"):
        output_file = output_dir / f"combined_{metric}.{extension}"
        fig.savefig(output_file, dpi=DPI, bbox_inches="tight", facecolor="white")
        print(f"已保存：{output_file}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_dir", nargs="?", help="CSV 所在文件夹，只读取该文件夹的直接子文件")
    parser.add_argument("output_dir", nargs="?", help="输出文件夹，不存在时自动创建")
    parser.add_argument("--attack-end", type=int, default=ATTACK_END, help="最后一轮攻击的轮次，默认 2100")
    parser.add_argument("--clean-rounds", type=int, default=CLEAN_ROUNDS, help="检查攻击结束后多少轮，默认 1000")
    args = parser.parse_args()
    if args.clean_rounds <= 0:
        parser.error("--clean-rounds 必须大于 0。")

    csv_folder = args.csv_dir or input(f"请输入 CSV 文件夹（回车使用 {DEFAULT_CSV_DIR}）：").strip().strip("\"'")
    output_folder = args.output_dir or input(f"请输入输出文件夹（回车使用 {DEFAULT_OUTPUT_DIR}）：").strip().strip("\"'")
    csv_dir = Path(csv_folder or DEFAULT_CSV_DIR).expanduser().resolve()
    output_dir = Path(output_folder or DEFAULT_OUTPUT_DIR).expanduser().resolve()

    try:
        if not csv_dir.is_dir():
            raise ValueError(f"CSV 文件夹不存在：{csv_dir}")
        files = sorted((p for p in csv_dir.iterdir() if p.is_file() and p.suffix.lower() == ".csv"),
                       key=lambda p: p.name.lower())
        if not files:
            raise ValueError(f"文件夹中没有 CSV 文件：{csv_dir}")
        print(f"\n共找到 {len(files)} 个 CSV，将按文件名顺序逐个设置图例标签。")
        print(f"ASR 检查范围：第 {args.attack_end + 1}~{args.attack_end + args.clean_rounds} 轮。")

        curves = []
        for i, csv_path in enumerate(files):
            print(f"\n[{i + 1}/{len(files)}] {csv_path.name}")
            try:
                rounds, acc, asr = read_csv(csv_path)
            except (OSError, ValueError) as error:
                raise ValueError(f"读取 {csv_path.name} 失败：{error}")
            label = input("请输入这个 CSV 对应的图例标签：").strip()
            while not label:
                label = input("标签不能为空，请重新输入：").strip()
            color = COLORS[i] if len(files) <= len(COLORS) else plt.get_cmap("turbo")(i / (len(files) - 1))
            drop_round = find_first_drop(rounds, asr, args.attack_end, args.clean_rounds)
            print(f"{label}：首次记录到 ASR < 50% 的轮次为 {drop_round}。" if drop_round is not None
                  else f"{label}：检查区间内已有记录的 ASR 均未低于 50%。")
            if rounds[-1] < args.attack_end + args.clean_rounds:
                print(f"数据截至第 {rounds[-1]} 轮，尚未覆盖完整的 {args.clean_rounds} 轮干净训练。")
            curves.append({"label": label, "color": color, "rounds": rounds,
                           "ACC": acc, "ASR": asr, "drop_round": drop_round})

        output_dir.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                             "axes.labelsize": 14, "axes.linewidth": 1.0,
                             "pdf.fonttype": 42, "path.simplify": False})
        plot_combined(curves, "ACC", output_dir, args.attack_end)
        plot_combined(curves, "ASR", output_dir, args.attack_end)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
