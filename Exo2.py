"""
Rattrapage - Initiation Python IA
Question 2 - Manipulation de donnees avec Pandas

Fichier CSV attendu : clients.csv (colonnes : id_client, age, ville, montant_achat).
S'il est absent, il est genere avec des donnees synthetiques (seed fixe => reproductible
et coherent avec Exo3.py / Exo4.py).

Ce script :
    1. Charge le fichier CSV.
    2. Affiche le nombre total de clients, les 5 premieres lignes et les stats descriptives.
    3. Calcule le montant moyen des achats par ville.
    4. Extrait les clients dont le montant d'achat est superieur a 500 EUR.
    5. Sauvegarde cette extraction dans clients_premium.csv.
"""

import os

import numpy as np
import pandas as pd

CSV_CLIENTS = "clients.csv"


def generer_clients_csv(chemin=CSV_CLIENTS, n=200):
    """Genere un jeu de donnees clients synthetique si le fichier n'existe pas."""
    if os.path.exists(chemin):
        return
    np.random.seed(42)  # seed partage entre Exo2/Exo3/Exo4 => meme clients.csv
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

    # 1. Chargement du CSV
    df = pd.read_csv(CSV_CLIENTS)

    # 2. Affichages demandes
    print("=" * 55)
    print("Question 2 - Manipulation de donnees avec Pandas")
    print("=" * 55)
    print(f"Nombre total de clients : {len(df)}\n")

    print("5 premieres lignes :")
    print(df.head(), "\n")

    print("Statistiques descriptives (variables numeriques) :")
    print(df.describe(), "\n")

    # 3. Montant moyen des achats par ville
    montant_moyen_ville = df.groupby("ville")["montant_achat"].mean().round(2)
    print("Montant moyen des achats par ville :")
    print(montant_moyen_ville, "\n")

    # 4. Extraction des clients avec montant d'achat > 500 EUR
    clients_premium = df[df["montant_achat"] > 500]
    print(f"Clients premium (montant_achat > 500 EUR) : {len(clients_premium)} clients")

    # 5. Sauvegarde de l'extraction
    clients_premium.to_csv("clients_premium.csv", index=False)
    print("Extraction sauvegardee dans clients_premium.csv")


if __name__ == "__main__":
    main()
