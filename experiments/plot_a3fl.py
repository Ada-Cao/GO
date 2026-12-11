"""Draw A3FL ACC/ASR using the final Neurotoxin figure style.

Accepts either a native BackFed metrics CSV or its complete console log.
Keep plot_neurotoxin.py in the same directory; it owns the shared plot style.
"""

if __package__:
    from .plot_neurotoxin import main as plot_main
else:
    from plot_neurotoxin import main as plot_main


def main():
    plot_main(default_label="A3FL", default_output_dir="output/pdf/a3fl")


if __name__ == "__main__":
    main()
