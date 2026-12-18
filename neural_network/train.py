"""Lancer depuis la racine :  python neural_network/train.py"""
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from neural_network.models import EquivariantNet, PaddedMLP

LABEL_WEIGHT = 0.0  # poids de l'ecart avec le label (0 = exploitabilite seule, le meilleur en test)
STEPS = 4000
BATCH = 256


def exploitability_torch(A, B, x, y):
    """Meme formule que exploitability_np de common.py, pour un paquet de jeux."""
    Ay = torch.einsum("bij,bj->bi", A, y)
    xB = torch.einsum("bi,bij->bj", x, B)
    u1 = (x * Ay).sum(1, keepdim=True)
    u2 = (xB * y).sum(1, keepdim=True)
    return (torch.relu(Ay - u1) ** 2).sum(1) + (torch.relu(xB - u2) ** 2).sum(1)


def load_dataset(path="data/train.npz"):
    """Liste de paquets [A, B, x, y], un par taille."""
    d = np.load(path)
    shapes = [k[2:] for k in d.files if k.startswith("A_")]
    return [[torch.from_numpy(d[f"{key}_{s}"]) for key in "ABxy"] for s in shapes]


def train(model, data, steps=STEPS, label_weight=LABEL_WEIGHT):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(1, steps + 1):
        A, B, x_ref, y_ref = random.choice(data)
        i = torch.randint(len(A), (BATCH,))
        x, y = model(A[i], B[i])
        label = ((x - x_ref[i]) ** 2).sum(1) + ((y - y_ref[i]) ** 2).sum(1)
        loss = (exploitability_torch(A[i], B[i], x, y) + label_weight * label).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f"  etape {step:5d}  perte = {loss.item():.5f}")
    return model


if __name__ == "__main__":
    for name, cls in [("mlp", PaddedMLP), ("equivariant", EquivariantNet)]:
        torch.manual_seed(0)
        random.seed(0)
        model = cls()
        print(name)
        train(model, load_dataset())
        torch.save(model.state_dict(), f"neural_network/{name}.pt")
