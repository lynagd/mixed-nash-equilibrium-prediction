"""Deux reseaux : entree (A, B) de taille (batch, m, n), sortie (x, y)."""
import torch
import torch.nn as nn

MAX_SIZE = 8  # taille maximale acceptee par le MLP


class PaddedMLP(nn.Module):
    """Reseau simple de comparaison : on complete les matrices avec des zeros."""

    def __init__(self, hidden=256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(3 * MAX_SIZE ** 2, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * MAX_SIZE))

    def forward(self, A, B):
        batch, m, n = A.shape
        pad = A.new_zeros(batch, 3, MAX_SIZE, MAX_SIZE)
        pad[:, 0, :m, :n] = A
        pad[:, 1, :m, :n] = B
        pad[:, 2, :m, :n] = 1  # indique les vraies cases
        out = self.body(pad.flatten(1))
        x = torch.softmax(out[:, :m], dim=1)
        y = torch.softmax(out[:, MAX_SIZE:MAX_SIZE + n], dim=1)
        return x, y


class LineColumnLayer(nn.Module):
    """Chaque case regarde : elle-meme, sa ligne, sa colonne, tout le tableau."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.linear = nn.Linear(4 * c_in, c_out)

    def forward(self, h):  # h : (batch, m, n, canaux)
        row = h.mean(dim=2, keepdim=True).expand_as(h)
        col = h.mean(dim=1, keepdim=True).expand_as(h)
        all_ = h.mean(dim=(1, 2), keepdim=True).expand_as(h)
        return self.linear(torch.cat([h, row, col, all_], dim=-1))


class EquivariantNet(nn.Module):
    """Independant de la taille et de l'ordre des lignes et des colonnes."""

    def __init__(self, channels=64, depth=4):
        super().__init__()
        sizes = [2] + [channels] * depth
        self.layers = nn.ModuleList(
            [LineColumnLayer(a, b) for a, b in zip(sizes[:-1], sizes[1:])])
        self.head_x = nn.Linear(channels, 1)
        self.head_y = nn.Linear(channels, 1)

    def forward(self, A, B):
        h = torch.stack([A, B], dim=-1)
        for layer in self.layers:
            h = torch.relu(layer(h))
        x = torch.softmax(self.head_x(h.mean(dim=2)).squeeze(-1), dim=1)
        y = torch.softmax(self.head_y(h.mean(dim=1)).squeeze(-1), dim=1)
        return x, y
