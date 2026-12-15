"""Part I - Mixed Nash equilibrium of a 2-player game by optimization (PyTorch).

Unknowns: x (player 1 probabilities), y (player 2 probabilities).
Objective: exploitability L(x, y) = 0  <=>  (x, y) is a Nash equilibrium.
Method: softmax parametrization + Adam (autograd) + batched random restarts
        + a final "polish" step that solves the indifference equations exactly.
"""
import numpy as np
import torch
from common import exploitability_np

DTYPE = torch.float64


def batch_loss(A, B, x, y):
    """Exploitability for R candidate pairs at once. x: (R, m), y: (R, n) -> (R,)"""
    Ay = y @ A.T                                    # (R, m): payoff of each P1 strategy
    xB = x @ B                                      # (R, n): payoff of each P2 strategy
    u1 = (x * Ay).sum(1, keepdim=True)              # P1 current average payoff
    u2 = (y * xB).sum(1, keepdim=True)              # P2 current average payoff
    return (torch.relu(Ay - u1) ** 2).sum(1) + (torch.relu(xB - u2) ** 2).sum(1)


def _polish_once(A, B, x, y, tol):
    """Fix the support (strategies with prob > tol), solve the indifference
    equations exactly on it, keep the result only if valid and better."""
    m, n = A.shape
    S1, S2 = np.where(x > tol)[0], np.where(y > tol)[0]
    k1, k2 = len(S1), len(S2)
    M = np.zeros((k1 + k2 + 2, k1 + k2 + 2)); r = np.zeros(k1 + k2 + 2)
    for a, i in enumerate(S1):                       # (A y)_i - v = 0
        M[a, k1:k1 + k2] = A[i, S2]; M[a, -2] = -1
    for b, j in enumerate(S2):                       # (B^T x)_j - w = 0
        M[k1 + b, :k1] = B[S1, j];   M[k1 + b, -1] = -1
    M[k1 + k2, :k1] = 1; r[k1 + k2] = 1              # sum x = 1
    M[k1 + k2 + 1, k1:k1 + k2] = 1; r[k1 + k2 + 1] = 1   # sum y = 1
    z = np.linalg.lstsq(M, r, rcond=None)[0]
    xn, yn = np.zeros(m), np.zeros(n)
    xn[S1], yn[S2] = z[:k1], z[k1:k1 + k2]
    if (xn < -1e-9).any() or (yn < -1e-9).any():     # probabilities must be >= 0
        return x, y
    xn, yn = np.maximum(xn, 0), np.maximum(yn, 0)
    if xn.sum() <= 1e-12 or yn.sum() <= 1e-12:       # degenerate system: skip
        return x, y
    xn, yn = xn / xn.sum(), yn / yn.sum()
    return (xn, yn) if exploitability_np(A, B, xn, yn) < exploitability_np(A, B, x, y) else (x, y)


def polish(A, B, x, y, tols=(0.2, 0.1, 0.05, 1e-2, 1e-3, 1e-4)):
    """Try several thresholds for the support, keep the best exact solution."""
    best, bl = (x, y), exploitability_np(A, B, x, y)
    for tol in tols:
        xn, yn = _polish_once(A, B, x, y, tol)
        l = exploitability_np(A, B, xn, yn)
        if l < bl:
            best, bl = (xn, yn), l
    return best


def solve(A, B, restarts=30, steps=3000, lr=0.1, tol=1e-12, seed=None):
    At, Bt = torch.as_tensor(A, dtype=DTYPE), torch.as_tensor(B, dtype=DTYPE)
    m, n = At.shape
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    a = torch.randn(restarts, m, generator=g, dtype=DTYPE).requires_grad_()
    b = torch.randn(restarts, n, generator=g, dtype=DTYPE).requires_grad_()
    opt = torch.optim.Adam([a, b], lr=lr)

    for _ in range(steps):
        opt.zero_grad()
        L = batch_loss(At, Bt, torch.softmax(a, 1), torch.softmax(b, 1))
        if L.min().item() < tol:
            break
        L.sum().backward()     # restarts are independent, so summing keeps them independent
        opt.step()

    with torch.no_grad():
        X, Y = torch.softmax(a, 1).numpy(), torch.softmax(b, 1).numpy()
        losses = batch_loss(At, Bt, torch.softmax(a, 1), torch.softmax(b, 1)).numpy()

    best = (np.inf, None, None)
    for r in np.argsort(losses):                     # polish the most promising restarts first
        x, y = polish(A, B, X[r], Y[r])
        l = exploitability_np(A, B, x, y)
        if l < best[0]:
            best = (l, x, y)
        if best[0] < tol:
            break
    return best


if __name__ == "__main__":
    from common import KNOWN
    for name, (A, B, xe, ye) in KNOWN.items():
        L, x, y = solve(A, B, seed=0)
        print(f"{name:22s} loss={L:.1e}  x={np.round(x,3)}  y={np.round(y,3)}")