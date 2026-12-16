# Mixed Nash Equilibrium Prediction

Master 2 Informatique Visuelle, Game Theory module (THJ), 2026/2027.
Project TP: finding a mixed-strategy Nash equilibrium of a two-player game
(payoff matrices `A` and `B`, both of size m x n) by **optimization** (Part I)
and by a **neural network** (Part II).

## 1. The idea shared by the whole project

For a pair of mixed strategies `(x, y)`, the **exploitability** is

```
L(x, y) = sum_i max( (A y)_i - x^T A y , 0 )^2  +  sum_j max( (x^T B)_j - x^T B y , 0 )^2
```

It measures how much each player could gain by deviating to a pure strategy.
`L(x, y) = 0` exactly when `(x, y)` is a Nash equilibrium, so the same function is:

- the **loss** of the optimizer (Part I) and of the network (Part II),
- the **metric** used by everyone to score results,
- the **test** for "is this a solution?" (`exploitability_np` in `common.py`).

## 2. Repository layout

```
common.py                 shared code: exploitability, known games, generators, nashpy references
quick_check.py            quick success-rate / timing test of the Part I solver
optimization_solver/
    solver.py             Part I solver  solve(A, B) -> (loss, x, y)
    validate.py           Part I validation (known games, small, large, rectangular, nashpy cross-check)
data/
    gen_data.py           builds the Part II datasets (our own exact solver, no nashpy)
neural_network/
    models.py             PaddedMLP (baseline) and EquivariantNet (size-independent)
    train.py              training (exploitability + small label term)
    evaluate.py           evaluation by game size, including unseen sizes
    plot.py               plot of exploitability vs size
results/
    part1_validation*.csv, part1_success_*.png     Part I results
    part2_by_size.csv, part2_by_size.png           Part II results
    plot.py                                         Part I plots
```

Generated and not committed (see `.gitignore`): `data/*.npz`, `neural_network/*.pt`.

## 3. Setup

```bash
python -m venv venv
venv\Scripts\Activate.ps1          # Windows PowerShell  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt     # numpy scipy torch nashpy matplotlib pandas
python common.py                    # self-test: the 4 known games must have exploitability ~ 0
```

**Run every script from the project root.**

## 4. Part I: solving by optimization

### Formulation

Unknowns: `x` (m probabilities) and `y` (n probabilities). `(x, y)` is a mixed Nash
equilibrium with supports `S1`, `S2` and values `v`, `w` if and only if:

```
(A y)_i = v      for i in S1        (player 1 indifferent on its support)
(B^T x)_j = w    for j in S2        (player 2 indifferent on its support)
(A y)_i <= v     for i not in S1    (no profitable deviation outside the support)
(B^T x)_j <= w   for j not in S2
sum(x) = 1, sum(y) = 1, x >= 0, y >= 0
```

The supports are unknown, so these equations cannot be written directly.
The exploitability `L` packs the indifference conditions **and** the "no deviation"
inequalities into one smooth non-negative function whose zeros are exactly the
equilibria. Solving the system therefore becomes **minimizing `L`**.

### Method (`optimization_solver/solver.py`)

1. **Softmax parametrization**: `x = softmax(a)`, `y = softmax(b)`. The constraints
   (non-negative, sum to 1) are satisfied automatically, so the optimization is unconstrained.
2. **Adam** with PyTorch autograd (lr 0.1, up to 3000 steps).
3. **Batched random restarts** (30 by default): `L` is not convex, so many starting points are
   optimized at the same time; they stay independent because the losses are simply summed.
4. **Polish step**: gradient descent only approaches the equilibrium. From the best
   candidates we read off the support (strategies with probability above a threshold) and
   **solve the indifference equations exactly** (linear system, least squares). The exact
   solution is kept only if it is a valid probability vector and has a lower `L`.

The solver returns `(loss, x, y)`: one equilibrium, not all of them.

### Run

```bash
python -m optimization_solver.solver      # the 4 known games
python quick_check.py                     # success rate and time on random n x n games
python -m optimization_solver.validate    # full validation, writes results/part1_validation*.csv
python results/plot.py                    # Part I figures
```

### Validation results

Scored independently with `exploitability_np`; success means `L < 1e-8`.

| Test set | Games | Strict success | Approximate success (`L < 1e-4`) |
|---|---|---|---|
| Known games + random 2x2, 3x3, 5x5, 8x8, 10x10 | 104 | 98.1% | 100% |
| Rectangular (2x3, 3x5, 4x7, 6x4, 7x10) | 50 | 96% | 98% |

- On all known and small games (up to 3x3), the solution matches an equilibrium found by nashpy.
- The failures are rare local minima (8x8, 3x5, 7x10). More restarts fix most of them.
- nashpy is used **only as a cross-check**, never inside the solver.

## 5. Part II: prediction by neural network

### Data (`data/gen_data.py`)

```bash
python data/gen_data.py     # creates data/train.npz and data/test_unseen.npz
```

- **Labels are computed by us**: exact support enumeration (for each pair of supports of equal
  size, solve the indifference system, keep the first one that passes `L < 1e-10`).
- **Train**: every shape `m x n` with `m, n` in 2..5 (2000 random games per shape),
  plus classic games with known equilibria (matching pennies, battle of the sexes,
  chicken, rock-paper-scissors, prisoner's dilemma, stag hunt).
- **Unseen test**: shapes with `m, n` in 6..8 (200 games per shape), never used for training.
- Payoffs are normalized to [0, 1] (`normalize`): equilibria are unchanged by `M -> aM + b`, `a > 0`.

### Models (`neural_network/models.py`)

| Model | Handling of variable sizes |
|---|---|
| `PaddedMLP` (baseline) | pads `A`, `B` to 8x8 and adds a mask channel; limited to size <= 8, and the weights for sizes 6 to 8 are never trained |
| `EquivariantNet` | each cell sees itself, its row mean, its column mean and the global mean; works for any `m x n` and does not depend on the order of rows and columns |

Both output `x` and `y` through a softmax, so they are valid probability vectors.

### Loss (`neural_network/train.py`)

```
loss = exploitability(A, B, x, y) + 0.01 * ( ||x - x_ref||^2 + ||y - y_ref||^2 )
```

A game can have several equilibria, so imitating one stored label is not enough.
Exploitability rewards **any** equilibrium; the small label term only guides the network.
Training: Adam, lr 1e-3 with cosine decay, 4000 steps, batch 256, one random shape per step.

### Run

```bash
python neural_network/train.py      # writes neural_network/mlp.pt and equivariant.pt
python neural_network/evaluate.py   # 500 fresh games per size, writes results/part2_by_size.csv
python neural_network/plot.py       # writes results/part2_by_size.png
```

### Results (mean exploitability, 0 = equilibrium)

| Size n x n | Seen in training | Uniform strategies | MLP | Equivariant |
|---|---|---|---|---|
| 2 | yes | 0.104 | 0.003 | 0.003 |
| 3 | yes | 0.084 | 0.010 | 0.007 |
| 4 | yes | 0.079 | 0.018 | 0.010 |
| 5 | yes | 0.077 | 0.027 | 0.013 |
| 6 | no | 0.075 | 0.057 | 0.020 |
| 7 | no | 0.078 | 0.105 | 0.025 |
| 8 | no | 0.077 | 0.113 | 0.028 |

![Exploitability by size](results/part2_by_size.png)

- The **MLP** is good on seen sizes but gets worse than playing uniformly at sizes 7 and 8.
- The **equivariant network** degrades slowly and stays about 3 times better than uniform at size 8.
- The network gives an **approximate** equilibrium (exploitability is small but not zero).
  Use the Part I solver when an exact equilibrium is needed.

## 6. Team and roles

| Member | Task | Files |
|---|---|---|
| M1 `<name>` | Part I solver: equations, loss, softmax + Adam + restarts, justification | `optimization_solver/solver.py` |
| M2 `<name>` | Part I validation against known games and nashpy | `optimization_solver/validate.py` |
| M3 `<name>` | Shared code, dataset, final report, README | `common.py`, `data/gen_data.py` |
| M4 `<name>` | Neural networks, training, evaluation by size | `neural_network/*` |

## 7. Notes

- Everyone scores results with `exploitability_np` from `common.py`.
- The Lemke-Howson homework (implemented without libraries) is a separate deliverable.
  Here `nashpy` (`reference_one`, `reference_equilibria` in `common.py`) is used only to check results.
