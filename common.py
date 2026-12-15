import numpy as np
import nashpy as nash

# metric: how far is (x, y) from being a Nash equilibrium? 0 = perfect, bigger = worse
def exploitability_np(A, B, x, y):
    
    u1, u2 = x @ A @ y, x @ B @ y
    return float((np.maximum(A @ y - u1, 0) ** 2).sum()
                 + (np.maximum(x @ B - u2, 0) ** 2).sum())

# known games with known equilibria for testing
RPS = np.array([[0., -1, 1], [1, 0, -1], [-1, 1, 0]])
KNOWN = {
    "matching_pennies": (np.array([[1., -1], [-1, 1]]),
                         np.array([[-1., 1], [1, -1]]),
                         np.array([.5, .5]), np.array([.5, .5])),
    "battle_of_sexes":  (np.array([[2., 0], [0, 1]]),
                         np.array([[1., 0], [0, 2]]),
                         np.array([2/3, 1/3]), np.array([1/3, 2/3])),
    "chicken":          (np.array([[0., -1], [1, -10]]),
                         np.array([[0., 1], [-1, -10]]),
                         np.array([.9, .1]), np.array([.9, .1])),
    "rock_paper_scissors": (RPS, -RPS,
                         np.ones(3) / 3, np.ones(3) / 3),
}

# generators
def random_game(m, n, rng=None):
    rng = rng or np.random
    return rng.rand(m, n), rng.rand(m, n)
# for part 2 inputs are on a similar scale
def normalize(M):
    """Equilibria don't change under M -> a*M + b with a > 0, so scale to [0, 1]."""
    return (M - M.min()) / (M.max() - M.min() + 1e-9)

# reference solutions using nashpy
def reference_equilibria(A, B):
    """All equilibria (use on small games only)."""
    return [(np.array(x), np.array(y))
            for x, y in nash.Game(A, B).support_enumeration()]

def reference_one(A, B):
    """One equilibrium via Lemke-Howson (works on bigger games)."""
    x, y = nash.Game(A, B).lemke_howson(initial_dropped_label=0)
    return np.array(x), np.array(y)

# self test 
if __name__ == "__main__":
    for name, (A, B, x, y) in KNOWN.items():
        print(f"{name:22s} exploitability = {exploitability_np(A, B, x, y):.2e}")

    np.random.seed(0)
    bad = 0
    for _ in range(50):
        A, B = random_game(3, 3)
        for x, y in reference_equilibria(A, B):
            if exploitability_np(A, B, x, y) > 1e-8:
                bad += 1
    print("nashpy equilibria failing the metric:", bad, "(should be 0)")