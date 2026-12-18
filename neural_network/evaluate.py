"""Lancer apres train.py :  python neural_network/evaluate.py"""
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import KNOWN, exploitability_np, normalize, random_game
from neural_network.models import EquivariantNet, PaddedMLP

GAMES_PER_SIZE = 500


def predict(model, A, B):
    with torch.no_grad():
        x, y = model(torch.tensor(A, dtype=torch.float32)[None],
                     torch.tensor(B, dtype=torch.float32)[None])
    x, y = x[0].double().numpy(), y[0].double().numpy()
    return x / x.sum(), y / y.sum()


def load(cls, name):
    model = cls()
    model.load_state_dict(torch.load(f"neural_network/{name}.pt"))
    return model.eval()


if __name__ == "__main__":
    models = {"mlp": load(PaddedMLP, "mlp"),
              "equivariant": load(EquivariantNet, "equivariant")}
    rng = np.random.RandomState(123)  # jeux de test, differents de l'entrainement
    rows = []
    for size in [2, 3, 4, 5, 6, 7, 8, 10, 15, 20]:
        games = [random_game(size, size, rng) for _ in range(GAMES_PER_SIZE)]
        games = [(normalize(A), normalize(B)) for A, B in games]
        uniform = np.ones(size) / size
        row = {"taille": size, "vue": "oui" if size <= 5 else "non",
               "hasard_uniforme": np.mean(
                   [exploitability_np(A, B, uniform, uniform) for A, B in games])}
        for name, model in models.items():
            if name == "mlp" and size > 8:  # le MLP est limite a 8 x 8
                row[name] = np.nan
                continue
            row[name] = np.mean(
                [exploitability_np(A, B, *predict(model, A, B)) for A, B in games])
        rows.append(row)
        print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in row.items()))

    os.makedirs("results", exist_ok=True)
    with open("results/part2_by_size.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    d = np.load("data/test_unseen.npz")
    print("\ndata/test_unseen.npz (carres et rectangulaires, 6 a 8)")
    for name, model in models.items():
        scores = [exploitability_np(A, B, *predict(model, A, B))
                  for k in d.files if k.startswith("A_")
                  for A, B in zip(d[k], d["B_" + k[2:]])]
        print(f"  {name:12s} {np.mean(scores):.4f}")

    print("\nJeux connus (reseau equivariant)")
    for name, (A, B, _, _) in KNOWN.items():
        A, B = normalize(A), normalize(B)
        x, y = predict(models["equivariant"], A, B)
        print(f"{name:22s} x={x.round(2)} y={y.round(2)} "
              f"exploitability={exploitability_np(A, B, x, y):.4f}")
