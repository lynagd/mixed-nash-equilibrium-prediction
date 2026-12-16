"""Part I validation:
"""
import os, time
import numpy as np
import pandas as pd

from common import (KNOWN, exploitability_np, random_game,
                    reference_one, reference_equilibria)
from solver import solve

#  settings
THRESH = 1e-8          # strict success: exact equilibrium 
APPROX = 1e-4          # approximate success: max gain from deviating ~ 0.01
REF_MAX_SIZE = 5       # nashpy (Lemke-Howson) is unstable on larger games
SEED = 0               # same test games on every run
RECT_SHAPES = [(2, 3), (3, 5), (4, 7), (6, 4), (7, 10)]
os.makedirs("results", exist_ok=True)


# test sets
def build_test_set(seed=SEED, n_per_size=20):
    """Known games, then small random (2x2, 3x3), then larger (5, 8, 10)."""
    rng = np.random.RandomState(seed)          # random_game calls rng.rand
    games = []
    for name, (A, B, _, _) in KNOWN.items():
        games.append(dict(name=name, level="known", A=A, B=B))
    for size, level in [(2, "small"), (3, "small"),
                        (5, "large"), (8, "large"), (10, "large")]:
        for i in range(n_per_size):
            A, B = random_game(size, size, rng)
            games.append(dict(name=f"rand_{size}x{size}_{i}", level=level, A=A, B=B))
    return games


def build_rect_set(seed=SEED, n_per_shape=10):
    """Rectangular games: the two players have different numbers of strategies."""
    rng = np.random.RandomState(seed)
    games = []
    for m, n in RECT_SHAPES:
        for i in range(n_per_shape):
            A, B = random_game(m, n, rng)
            games.append(dict(name=f"rand_{m}x{n}_{i}", level="rect", A=A, B=B))
    return games


# run + score
def run(games, verbose=True):
    rows = []
    for k, g in enumerate(games):
        A, B = g["A"], g["B"]
        if verbose:
            print(f"[{k+1}/{len(games)}] {g['name']} ...", end=" ", flush=True)

        t = time.perf_counter()
        _, x, y = solve(A, B, seed=0)
        dt = time.perf_counter() - t
        loss = exploitability_np(A, B, x, y)       # independent re-scoring

        row = dict(name=g["name"], level=g["level"],
                   shape=f"{A.shape[0]}x{A.shape[1]}", size=max(A.shape),
                   loss=loss, success=loss < THRESH, success_approx=loss < APPROX,
                   time_s=dt, nashpy_loss=np.nan)

        if max(A.shape) <= REF_MAX_SIZE:           # nashpy only as a cross-check
            xr, yr = reference_one(A, B)
            row["nashpy_loss"] = exploitability_np(A, B, xr, yr)

        if g["level"] in ("known", "small"):       # all equilibria: small games only
            row["matches_a_nashpy_eq"] = any(
                np.allclose(x, ex, atol=1e-4) and np.allclose(y, ey, atol=1e-4)
                for ex, ey in reference_equilibria(A, B))
        rows.append(row)

        if verbose:
            print(f"loss={loss:.1e} ok={row['success']} {dt:.1f}s", flush=True)
    return pd.DataFrame(rows)


# reporting
def summarize(df, by):
    return df.groupby(by).agg(n=("success", "size"),
                              strict=("success", "mean"),
                              approx=("success_approx", "mean"),
                              mean_time=("time_s", "mean"),
                              median_loss=("loss", "median"))


def report_failures(df, title):
    fails = df[~df["success"]]
    print(f"\n{title}: {len(fails)} strict failure(s) out of {len(df)}")
    if len(fails):
        out = fails[["name", "loss", "time_s"]].copy()
        out["max_gain"] = np.sqrt(out["loss"]).round(4)   # loss is a sum of squares
        print(out.to_string(index=False))


# main
if __name__ == "__main__":
    df = run(build_test_set())
    df.to_csv("results/part1_validation.csv", index=False)
    print("\nSquare games, by size:")
    print(summarize(df, "size"))
    report_failures(df, "Square games")

    df_rect = run(build_rect_set())
    df_rect.to_csv("results/part1_validation_rect.csv", index=False)
    print("\nRectangular games, by shape:")
    print(summarize(df_rect, "shape"))
    report_failures(df_rect, "Rectangular games")