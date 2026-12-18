"""Comparaison partie I (optimisation) et partie II (reseau equivariant)
sur les MEMES jeux.   Lancer depuis la racine :  python neural_network/compare.py
Il faut avoir lance train.py avant (il cree neural_network/equivariant.pt)."""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import exploitability_np, normalize, random_game
from neural_network.evaluate import load, predict
from neural_network.models import EquivariantNet
from optimization_solver.solver import solve

SIZES = [2, 3, 5, 8]
GAMES = 10          # jeux par taille (le solveur prend ~1 a 3 s par jeu)
STRICT, APPROX = 1e-8, 1e-4

net = load(EquivariantNet, "equivariant")
rng = np.random.RandomState(7)
rows = []
for size in SIZES:
    for _ in range(GAMES):
        A, B = random_game(size, size, rng)
        A, B = normalize(A), normalize(B)

        t = time.perf_counter()
        _, x, y = solve(A, B, seed=0)
        t_opt = time.perf_counter() - t
        l_opt = exploitability_np(A, B, x, y)

        t = time.perf_counter()
        x, y = predict(net, A, B)
        t_net = time.perf_counter() - t
        l_net = exploitability_np(A, B, x, y)
        rows.append(dict(taille=size, perte_opt=l_opt, perte_reseau=l_net,
                         temps_opt=t_opt, temps_reseau=t_net))

df = pd.DataFrame(rows)
out = df.groupby("taille").agg(
    exploit_opt=("perte_opt", "mean"), exploit_reseau=("perte_reseau", "mean"),
    reussite_opt=("perte_opt", lambda s: (s < APPROX).mean()),
    reussite_reseau=("perte_reseau", lambda s: (s < APPROX).mean()),
    temps_opt_ms=("temps_opt", lambda s: 1000 * s.mean()),
    temps_reseau_ms=("temps_reseau", lambda s: 1000 * s.mean()))
os.makedirs("results", exist_ok=True)
out.to_csv("results/part1_vs_part2.csv")
print(out.to_string(float_format=lambda v: f"{v:.5g}"))
