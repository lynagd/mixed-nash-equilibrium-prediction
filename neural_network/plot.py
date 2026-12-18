"""Lancer apres evaluate.py :  python neural_network/plot.py"""
import matplotlib.pyplot as plt
import pandas as pd

table = pd.read_csv("results/part2_by_size.csv")
plt.figure(figsize=(8, 4.5))
for column, label, style in [("hasard_uniforme", "Strategies uniformes", "--"),
                             ("mlp", "MLP", "-"),
                             ("equivariant", "Reseau equivariant", "-")]:
    plt.plot(table["taille"], table[column], style, marker="o", label=label)
plt.axvspan(5.5, 20.5, color="grey", alpha=0.12)
plt.text(5.6, plt.ylim()[1] * 0.93, "tailles jamais vues")
plt.xlabel("Taille du jeu (n x n)")
plt.ylabel("Exploitabilite moyenne (0 = equilibre)")
plt.legend(loc="center right")
plt.tight_layout()
plt.savefig("results/part2_by_size.png", dpi=200)
