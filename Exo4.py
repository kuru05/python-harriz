"""
Rattrapage - Initiation Python IA
Question 4 - Regression lineaire avec Scikit-Learn

Objectif : predire le montant d'achat d'un client a partir de son age.
A partir de clients.csv (genere si absent, meme schema/seed qu'Exo2.py), ce script :
    1. Charge les donnees.
    2. Construit X (age) et y (montant d'achat).
    3. Divise le jeu en 80 % entrainement / 20 % test.
    4. Entraine une regression lineaire.
    5. Evalue le modele : coefficient de determination (R^2) et erreur quadratique moyenne (MSE).
    6. Affiche les donnees reelles et la droite de regression obtenue.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

CSV_CLIENTS = "clients.csv"


def generer_clients_csv(chemin=CSV_CLIENTS, n=200):
    """Genere un jeu de donnees clients synthetique si le fichier n'existe pas."""
    if os.path.exists(chemin):
        return
    np.random.seed(42)  # seed partage => meme clients.csv qu'Exo2/Exo3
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

    # 1. Chargement des donnees
    df = pd.read_csv(CSV_CLIENTS)

    # 2. Variables explicative (X = age) et cible (y = montant d'achat)
    X = df[["age"]]              # 2D pour scikit-learn
    y = df["montant_achat"]

    # 3. Decoupage 80 % entrainement / 20 % test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Entrainement de la regression lineaire
    modele = LinearRegression()
    modele.fit(X_train, y_train)

    # 5. Evaluation sur le jeu de test
    y_pred = modele.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    print("=" * 55)
    print("Question 4 - Regression lineaire (age -> montant d'achat)")
    print("=" * 55)
    print(f"Coefficient (pente)          : {modele.coef_[0]:.2f}")
    print(f"Ordonnee a l'origine         : {modele.intercept_:.2f}")
    print(f"Coefficient de det. (R^2)    : {r2:.4f}")
    print(f"Erreur quadratique moy. (MSE): {mse:.2f}")

    # 6. Graphique : donnees reelles + droite de regression
    plt.figure()
    plt.scatter(X, y, alpha=0.5, color="steelblue", label="Donnees reelles")
    # droite tracee sur l'etendue des ages (DataFrame nomme => coherent avec l'entrainement)
    ages_tries = pd.DataFrame({"age": np.linspace(X["age"].min(), X["age"].max(), 100)})
    plt.plot(ages_tries["age"], modele.predict(ages_tries),
             color="red", linewidth=2, label="Droite de regression")
    plt.title("Regression lineaire : montant d'achat en fonction de l'age")
    plt.xlabel("Age")
    plt.ylabel("Montant d'achat (EUR)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
