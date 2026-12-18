"""Lancer depuis la racine :  python data/gen_data.py
Cree data/train.npz (tailles 2-5) et data/test_unseen.npz (tailles 6-8)."""
import os
import sys
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import KNOWN, exploitability_np, normalize, random_game
from data.classic_games import classic_game

CLASSIC_SHARE = 0.2   # part de jeux classiques dans l'apprentissage


def solve(A, B):
    """Notre solveur : on essaie les supports de meme taille k.
    Pour chaque couple de supports, on resout le systeme d'indifference,
    en commencant par les plus grands supports (equilibres mixtes)."""
    m, n = A.shape
    for k in range(min(m, n), 0, -1):   # grands supports (mixtes) d'abord
        rows = np.array(list(combinations(range(m), k)))
        cols = np.array(list(combinations(range(n), k)))
        I = np.repeat(rows, len(cols), axis=0)   # tous les couples (I, J)
        J = np.tile(cols, (len(rows), 1))
        # y rend le joueur 1 indifferent sur I ; x rend le joueur 2 indifferent sur J
        y_s = indifference(A[I[:, :, None], J[:, None, :]])
        x_s = indifference(B[I[:, :, None], J[:, None, :]].transpose(0, 2, 1))
        ok = (y_s >= -1e-9).all(1) & (x_s >= -1e-9).all(1)
        for t in np.flatnonzero(ok):
            x, y = np.zeros(m), np.zeros(n)
            x[I[t]] = np.clip(x_s[t], 0, None)
            y[J[t]] = np.clip(y_s[t], 0, None)
            x, y = x / x.sum(), y / y.sum()
            if exploitability_np(A, B, x, y) < 1e-10:
                return x, y
    return None


def indifference(M):
    """M : (N, k, k). Resout M p = v (memes gains) avec somme(p) = 1."""
    N, k, _ = M.shape
    S = np.zeros((N, k + 1, k + 1))
    S[:, :k, :k] = M
    S[:, :k, k] = -1          # -v
    S[:, k, :k] = 1           # somme des probabilites
    b = np.zeros((N, k + 1, 1))
    b[:, k] = 1
    bad = np.abs(np.linalg.det(S)) < 1e-12
    S[bad] = np.eye(k + 1)
    p = np.linalg.solve(S, b)[:, :k, 0]
    p[bad] = -1               # systeme sans solution unique : on rejette
    return p


def existing_games():
    """Jeux classiques a equilibres connus (demandes par le sujet)."""
    games = list(KNOWN.values())
    pure = lambda i: np.eye(2)[i]
    pd = np.array([[3.0, 0], [5, 1]])        # dilemme du prisonnier
    games.append((pd, pd.T, pure(1), pure(1)))
    stag = np.array([[4.0, 0], [3, 3]])      # chasse au cerf
    games.append((stag, stag.T, pure(0), pure(0)))
    return [(normalize(A), normalize(B), x, y) for A, B, x, y in games]


def has_pure(A, B):
    """Vrai si le jeu a au moins un equilibre en strategies pures."""
    return ((A >= A.max(0, keepdims=True)) & (B >= B.max(1, keepdims=True))).any()


def build(path, sizes, per_shape, seed, extra=(), balanced=False):
    """Cles du fichier : A_mxn, B_mxn, x_mxn, y_mxn.
    balanced=True : 40 % de jeux avec equilibre pur, 40 % sans, 20 % classiques."""
    rng = np.random.RandomState(seed)
    data = {}
    total = mixed = 0
    for m in sizes:
        for n in sizes:
            games = []
            if balanced:
                n_classic = int(per_shape * CLASSIC_SHARE)
                for _ in range(n_classic):
                    A, B, x, y = classic_game(m, n, rng)
                    A, B = normalize(A), normalize(B)
                    assert exploitability_np(A, B, x, y) < 1e-10
                    games.append((A, B, x, y))
                quota = {True: (per_shape - n_classic) // 2}
                quota[False] = per_shape - n_classic - quota[True]
            while len(games) < per_shape:
                A, B = random_game(m, n, rng)
                A, B = normalize(A), normalize(B)
                if balanced:
                    pure = bool(has_pure(A, B))
                    if quota[pure] == 0:
                        continue
                solution = solve(A, B)
                if solution is not None:
                    games.append((A, B, *solution))
                    if balanced:
                        quota[pure] -= 1
            games += [g for g in extra if g[0].shape == (m, n)]
            for key, values in zip("ABxy", zip(*games)):
                data[f"{key}_{m}x{n}"] = np.array(values, dtype=np.float32)
            total += len(games)
            mixed += sum(np.max(g[2]) < 0.999 or np.max(g[3]) < 0.999 for g in games)
    np.savez_compressed(path, **data)
    print(f"{path} : {total} jeux, {mixed / total:.0%} avec equilibre mixte")


if __name__ == "__main__":
    build("data/train.npz", [2, 3, 4, 5], per_shape=2000, seed=1,
          extra=existing_games(), balanced=True)
    build("data/test_unseen.npz", [6, 7, 8], per_shape=200, seed=2)
