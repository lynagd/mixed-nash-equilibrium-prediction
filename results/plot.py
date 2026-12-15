import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)


def success_plot(g, labels, title, path):
    """g: one row per size/shape with columns strict, approx (fractions)."""
    x = range(len(g))
    w = 0.38
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar([i - w/2 for i in x], g["strict"] * 100, w, label="strict (loss < 1e-8)")
    ax.bar([i + w/2 for i in x], g["approx"] * 100, w, label="approximate (loss < 1e-4)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Game size")
    ax.set_ylabel("Success rate (%)")
    ax.set_title(title)
    ax.legend(loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("Saved:", path)


# ---- Plot 1: square games, by size
sq = pd.read_csv("results/part1_validation.csv")
g = sq.groupby("size").agg(strict=("success", "mean"),
                           approx=("success_approx", "mean"),
                           n=("success", "size")).reset_index()
labels = [f"{s}x{s}\n(n={n})" for s, n in zip(g["size"], g["n"])]
success_plot(g, labels, "Success rate by game size (square games)",
             "results/part1_success_square.png")
print(g)

# ---- Plot 2: rectangular games, by shape
rect = pd.read_csv("results/part1_validation_rect.csv")
rect["shape"] = rect["name"].str.extract(r"rand_(\d+x\d+)_")[0]   # e.g. "3x5"
g = rect.groupby("shape", sort=False).agg(strict=("success", "mean"),
                                          approx=("success_approx", "mean"),
                                          n=("success", "size")).reset_index()
labels = [f"{s}\n(n={n})" for s, n in zip(g["shape"], g["n"])]
success_plot(g, labels, "Success rate by game shape (rectangular games)",
             "results/part1_success_rect.png")
print(g)