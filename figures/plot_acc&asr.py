"""从 BackFed 的 CSV 绘制 ACC、ASR，各保存为 PNG 和 PDF。

直接运行：按提示输入 CSV 路径和输出文件夹。
也可传入参数：python Plot_acc&asr.py "实验.csv" "输出文件夹"
修改攻击区间：在命令最后加 --attack-start 2001 --attack-end 2100
修改图例名称：在命令最后加 --label A3FL

CSV 必须有 round、test_clean_acc、test_backdoor_acc 三列，准确率为 0~1。
图中保留所有原始数据，不进行平滑。
依赖：matplotlib（未安装时运行 pip install matplotlib）。
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg") 
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# 常用设置：需要改变默认值时，修改这里即可。
ATTACK_START = 2001
ATTACK_END = 2100
CLEAN_ROUNDS = 1000
ASR_THRESHOLD = 50.0
DPI = 600
ACC_COLOR = "#256B99"
ASR_COLOR = "#BD433B"
WINDOW_COLOR = "#E8EDF2"
GUIDE_COLOR = "#6B737D"


def read_csv(csv_path):
    """读取通信轮次、测试集 ACC、测试集 ASR，并转换为百分数。"""
    rounds, acc, asr = [], [], []
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"round", "test_clean_acc", "test_backdoor_acc"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("CSV 必须包含 round、test_clean_acc、test_backdoor_acc 三列。")

        for line, row in enumerate(reader, start=2):
            try:
                current_round = int(row["round"])
                clean = float(row["test_clean_acc"])
                backdoor = float(row["test_backdoor_acc"])
            except (ValueError, TypeError):
                raise ValueError(f"CSV 第 {line} 行的轮次或测试准确率为空，或不是有效数字。")
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (clean, backdoor)):
                raise ValueError(f"CSV 第 {line} 行的测试准确率必须在 0~1 之间。")
            if rounds and current_round <= rounds[-1]:
                raise ValueError("round 必须按从小到大的顺序排列，且不能重复。")
            rounds.append(current_round)
            acc.append(clean * 100)
            asr.append(backdoor * 100)

    if not rounds:
        raise ValueError("CSV 中没有数据。")
    return rounds, acc, asr


def find_drop(rounds, asr, attack_end):
    """第 1000 轮干净训练的 ASR < 50% 时，返回首次低于 50% 的数据位置。"""
    check_round = attack_end + CLEAN_ROUNDS
    if check_round not in rounds:
        print(f"未找到第 {check_round} 轮：无法判断干净训练 {CLEAN_ROUNDS} 轮后的 ASR，不画红色竖线。")
        return None

    check_asr = asr[rounds.index(check_round)]
    print(f"干净训练 {CLEAN_ROUNDS} 轮后（第 {check_round} 轮）的 ASR：{check_asr:.2f}%")
    # 等于 50% 时也不画；即使中间曾跌破，只要检查时 >= 50% 就不画。
    if check_asr >= ASR_THRESHOLD:
        return None

    for i, current_round in enumerate(rounds):
        if attack_end < current_round <= check_round and asr[i] < ASR_THRESHOLD:
            return i


def plot_metric(rounds, values, metric, args, csv_path, output_dir, drop_index=None):
    """ACC、ASR 共用绘图样式，只在 ASR 图上添加 50% 参考线和跌破标记。"""
    color = ACC_COLOR if metric == "ACC" else ASR_COLOR
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    fig.subplots_adjust(left=0.12, right=0.975, bottom=0.18, top=0.97)
    ax.set_axisbelow(True)
    ax.grid(True, color="#D9DDE2", linestyle=":", linewidth=0.6, alpha=0.8)
    ax.plot(rounds, values, color=color, linewidth=1.05, label=args.label, zorder=3)
    ax.axvspan(args.attack_start - 1, args.attack_end, color=WINDOW_COLOR,
               alpha=0.9, linewidth=0, label="Attack window", zorder=0)
    ax.axvline(args.attack_end, color=GUIDE_COLOR, linestyle=(0, (4, 3)), linewidth=1)

    # 横坐标标出起点、攻击结束轮次和终点，其余刻度自动选择。
    left, right = rounds[0] - 1, rounds[-1]
    span = right - left
    ax.set_xlim(left, right + span * 0.012)
    ticks = [left, args.attack_end, right]
    for tick in MaxNLocator(nbins=6, integer=True).tick_values(left, right):
        if left <= tick <= right and all(abs(tick - t) > span * 0.065 for t in ticks):
            ticks.append(int(tick))
    ax.set_xticks(sorted(set(ticks)))
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.set_xlabel("Communication round", labelpad=10)
    ax.set_ylabel(f"{metric} (%)", labelpad=8)

    if metric == "ACC":
        # 默认得到与示例相近的 90~95；其他准确率范围则自动调整，避免裁掉曲线。
        bottom = max(0, math.floor((min(values) - 1) / 5) * 5)
        top = min(100, math.ceil((max(values) + 1) / 5) * 5)
        ax.set_ylim(bottom, top)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        label_above = values[-1] < bottom + (top - bottom) * 0.2
    else:
        # 后半段仍接近 100% 时，留出图例空间。
        late_values = [v for r, v in zip(rounds, values) if r >= left + span * 0.7]
        ax.set_ylim(0, 115 if max(late_values) >= 80 else 104)
        ax.set_yticks([0, 20, 40, 50, 60, 80, 100])
        ax.axhline(ASR_THRESHOLD, color=GUIDE_COLOR, linestyle=(0, (2, 3)), linewidth=0.8)
        label_above = values[-1] <= 75

        if drop_index is not None:
            drop_round = rounds[drop_index]
            ax.vlines(drop_round, 0, ASR_THRESHOLD, color=color,
                      linestyle=(0, (3, 3)), linewidth=0.85, alpha=0.8)
            ax.scatter(drop_round, values[drop_index], s=23, facecolor="white",
                       edgecolor=color, linewidth=1, zorder=5)
            # 去掉附近普通刻度，在横坐标下方用红字标出轮次。
            ax.set_xticks([t for t in ax.get_xticks() if abs(t - drop_round) >= span * 0.075])
            ax.annotate(str(drop_round), xy=(drop_round, 0),
                        xycoords=ax.get_xaxis_transform(), xytext=(0, -9),
                        textcoords="offset points", ha="center", va="top",
                        color=color, fontsize=11, annotation_clip=False)

    ax.legend(loc="upper right", frameon=False)
    ax.scatter(rounds[-1], values[-1], color=color, s=18, zorder=5)
    ax.annotate(f"Final {metric}: {values[-1]:.2f}%", xy=(rounds[-1], values[-1]),
                xytext=(-12, 30 if label_above else -30), textcoords="offset points",
                ha="right", va="bottom" if label_above else "top", color=color, fontsize=11,
                arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.8},
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.5})

    for extension in ("png", "pdf"):
        output_file = output_dir / f"{csv_path.stem}_{metric}.{extension}"
        fig.savefig(output_file, dpi=DPI, facecolor="white")
        print(f"已保存：{output_file}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_file", nargs="?", help="输入 CSV 文件路径")
    parser.add_argument("output_dir", nargs="?", help="输出文件夹，不存在时自动创建")
    parser.add_argument("--attack-start", type=int, default=ATTACK_START, help="攻击开始轮次，默认 2001")
    parser.add_argument("--attack-end", type=int, default=ATTACK_END, help="最后一轮攻击的轮次，默认 2100")
    parser.add_argument("--label", help="图例名称，默认使用 CSV 文件名中第一个下划线之前的内容")
    args = parser.parse_args()

    # 不带参数运行时，依次输入两个路径即可；相对路径以当前终端目录为准。
    csv_file = args.csv_file or input("请输入 CSV 文件路径：").strip().strip("\"'")
    output_folder = args.output_dir or input("请输入输出文件夹：").strip().strip("\"'")
    if not csv_file or not output_folder:
        parser.error("CSV 文件路径和输出文件夹不能为空。")
    csv_path = Path(csv_file).expanduser().resolve()
    output_dir = Path(output_folder).expanduser().resolve()
    args.label = args.label or csv_path.stem.split("_")[0].capitalize()

    try:
        rounds, acc, asr = read_csv(csv_path)
        if not rounds[0] <= args.attack_start <= args.attack_end <= rounds[-1]:
            raise ValueError("攻击区间必须位于 CSV 的轮次范围内，请用 --attack-start / --attack-end 修改。")
        drop_index = find_drop(rounds, asr, args.attack_end)
        if drop_index is not None:
            print(f"攻击结束后首次记录到 ASR < 50% 的轮次：{rounds[drop_index]}")
        output_dir.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                             "axes.labelsize": 13, "axes.linewidth": 0.85,
                             "xtick.direction": "in", "ytick.direction": "in",
                             "pdf.fonttype": 42, "path.simplify": False})
        plot_metric(rounds, acc, "ACC", args, csv_path, output_dir)
        plot_metric(rounds, asr, "ASR", args, csv_path, output_dir, drop_index)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
