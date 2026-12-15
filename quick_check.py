import time
import numpy as np
from common import random_game
from optimization_solver.solver import solve

rs = np.random.RandomState(0)
for n in [2, 3, 5, 8, 10, 15]:
    t0, losses = time.time(), []
    for _ in range(10):
        A, B = random_game(n, n, rs)
        L, x, y = solve(A, B, seed=0, restarts=100)
        losses.append(L)
    losses = np.array(losses)
    print(f"{n}x{n}: success(<1e-8) = {np.mean(losses < 1e-8):.0%}   "
          f"worst loss = {losses.max():.1e}   time/game = {(time.time() - t0) / 10:.2f}s")