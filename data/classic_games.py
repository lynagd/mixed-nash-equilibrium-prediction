"""Jeux classiques parametres, avec equilibre connu par une formule."""
import numpy as np


def coordination(n, rng):
    """Jeu de coordination : equilibre mixte x ~ 1/b, y ~ 1/a."""
    a, b = rng.uniform(1, 5, n), rng.uniform(1, 5, n)
    return np.diag(a), np.diag(b), (1 / b) / (1 / b).sum(), (1 / a) / (1 / a).sum()


def matching_pennies(n, rng):
    """Matching pennies generalise : aucun equilibre pur."""
    a, b = rng.uniform(1, 5, n), rng.uniform(1, 5, n)
    return np.diag(a), b.max() - np.diag(b), (1 / b) / (1 / b).sum(), (1 / a) / (1 / a).sum()


def weighted_rps(rng):
    """Pierre-feuille-ciseaux avec des mises differentes."""
    a, b, c = rng.uniform(1, 5, 3)
    A = np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])
    p = np.array([a, b, c]) / (a + b + c)
    return A, -A, p, p


def chicken(rng):
    d = rng.uniform(2, 12)
    A = np.array([[0, -1], [1, -d]])
    p = np.array([1 - 1 / d, 1 / d])
    return A, A.T, p, p


def stag_hunt(rng):
    s = rng.uniform(3, 6)
    h = rng.uniform(1, s - 1)
    A = np.array([[s, 0], [h, h]])
    p = np.array([h / s, 1 - h / s])
    return A, A.T, p, p


def prisoner(rng):
    """Dilemme du prisonnier : T > R > P > S."""
    S, P, R, T = np.sort(rng.uniform(0, 10, 4))
    A = np.array([[R, S], [T, P]])
    p = np.array([0.0, 1.0])
    return A, A.T, p, p


def embed(game, m, n, rng):
    """Agrandit un jeu vers m x n avec des strategies strictement dominees
    (jamais jouees), puis melange les lignes et les colonnes."""
    A0, B0, x0, y0 = game
    m0, n0 = A0.shape
    A, B = np.zeros((m, n)), np.zeros((m, n))
    A[:m0, :n0], B[:m0, :n0] = A0, B0
    A[:m0, n0:] = rng.uniform(A0.min(), A0.max(), (m0, n - n0))
    A[m0:] = A[:m0].min(axis=0) - rng.uniform(0.1, 1, (m - m0, n))
    B[m0:, :n0] = rng.uniform(B0.min(), B0.max(), (m - m0, n0))
    B[:, n0:] = B[:, :n0].min(axis=1, keepdims=True) - rng.uniform(0.1, 1, (m, n - n0))
    x, y = np.zeros(m), np.zeros(n)
    x[:m0], y[:n0] = x0, y0
    i, j = rng.permutation(m), rng.permutation(n)
    return A[i][:, j], B[i][:, j], x[i], y[j]


def classic_game(m, n, rng):
    """Un jeu classique tire au hasard, de taille m x n."""
    k = min(m, n)
    choices = [lambda: coordination(rng.randint(2, k + 1), rng),
               lambda: matching_pennies(rng.randint(2, k + 1), rng),
               lambda: chicken(rng), lambda: stag_hunt(rng), lambda: prisoner(rng)]
    if k >= 3:
        choices.append(lambda: weighted_rps(rng))
    return embed(choices[rng.randint(len(choices))](), m, n, rng)
