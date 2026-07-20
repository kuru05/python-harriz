"""
Rattrapage - Initiation Python IA
Question 3 - Visualisation des donnees avec Matplotlib

A partir de clients.csv (genere si absent, meme schema/seed qu'Exo2.py), ce script produit
et affiche :
    1. Un histogramme de la distribution des ages des clients.
    2. Un nuage de points age (x) vs montant d'achat (y).
    3. Un graphique en barres du montant moyen des achats par ville.
Chaque graphique possede un titre, des noms d'axes et une grille lorsque c'est pertinent.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CSV_CLIENTS = "clients.csv"


def generer_clients_csv(chemin=CSV_CLIENTS, n=200):
    """Genere un jeu de donnees clients synthetique si le fichier n'existe pas."""
    if os.path.exists(chemin):
        return
    np.random.seed(42)  # seed partage => meme clients.csv qu'Exo2/Exo4
    villes = ["Paris", "Lyon", "Marseille", "Bordeaux", "Lille"]
    age = np.random.randint(18, 71, size=n)
    # montant lie a l'age (relation croissante) + bruit, borne a [10, 1000]
    montant = 150 + 8 * age + np.random.normal(0, 120, size=n)
    montant = np.clip(montant, 10, 1000)
    df = pd.DataFrame({
        "id_client": np.arange(1, n + 1),
        "age": age,
        "ville": np.random.choice(villes, size=n),
        "montant_achat": np.round(montant, 2),
    })
    df.to_csv(chemin, index=False)
    print(f"[info] {chemin} genere ({n} clients).")


def main():
    generer_clients_csv()
    df = pd.read_csv(CSV_CLIENTS)

    # 1. Histogramme de la distribution des ages
    plt.figure()
    plt.hist(df["age"], bins=15, color="steelblue", edgecolor="black")
    plt.title("Distribution des ages des clients")
    plt.xlabel("Age")
    plt.ylabel("Nombre de clients")
    plt.grid(axis="y", alpha=0.3)

    # 2. Nuage de points age vs montant d'achat
    plt.figure()
    plt.scatter(df["age"], df["montant_achat"], alpha=0.6, color="darkorange")
    plt.title("Montant d'achat en fonction de l'age")
    plt.xlabel("Age")
    plt.ylabel("Montant d'achat (EUR)")
    plt.grid(alpha=0.3)

    # 3. Barres : montant moyen des achats par ville
    montant_moyen_ville = df.groupby("ville")["montant_achat"].mean().sort_values()
    plt.figure()
    plt.bar(montant_moyen_ville.index, montant_moyen_ville.values, color="seagreen")
    plt.title("Montant moyen des achats par ville")
    plt.xlabel("Ville")
    plt.ylabel("Montant moyen (EUR)")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
