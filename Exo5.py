"""
Rattrapage - Initiation Python IA
Question 5 - Etude complete d'un jeu de donnees

Fichier CSV attendu : ventes.csv (colonnes : date, temperature, budget_publicitaire, ventes).
S'il est absent, il est genere avec des donnees synthetiques (les ventes dependent de la
temperature et du budget publicitaire + bruit, pour une correlation realiste).

Ce script :
    1. Charge les donnees avec Pandas.
    2. Realise une analyse exploratoire (dimensions, valeurs manquantes, stats descriptives).
    3. Construit une matrice de correlation entre les variables numeriques.
    4. Affiche cette matrice sous forme graphique avec Matplotlib.
    5. Construit une regression lineaire predisant les ventes a partir de la temperature
       et du budget publicitaire.
    6. Evalue le modele a l'aide du score R^2.
    7. Affiche les coefficients associes aux variables explicatives.
    8. Affiche un court resume des resultats et une interpretation simple.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

CSV_VENTES = "ventes.csv"


def generer_ventes_csv(chemin=CSV_VENTES, n=365):
    """Genere un jeu de donnees de ventes synthetique si le fichier n'existe pas."""
    if os.path.exists(chemin):
        return
    np.random.seed(42)
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    temperature = np.round(np.random.uniform(-5, 35, size=n), 1)
    budget_publicitaire = np.round(np.random.uniform(500, 5000, size=n), 2)
    # relation lineaire connue + bruit => correlation realiste
    bruit = np.random.normal(0, 150, size=n)
    ventes = 200 + 8 * temperature + 0.05 * budget_publicitaire + bruit
    df = pd.DataFrame({
        "date": dates,
        "temperature": temperature,
        "budget_publicitaire": budget_publicitaire,
        "ventes": np.round(ventes, 2),
    })
    df.to_csv(chemin, index=False)
    print(f"[info] {chemin} genere ({n} lignes).")


def main():
    generer_ventes_csv()

    # 1. Chargement des donnees
    df = pd.read_csv(CSV_VENTES)

    print("=" * 60)
    print("Question 5 - Etude complete d'un jeu de donnees")
    print("=" * 60)

    # 2. Analyse exploratoire
    print(f"Dimensions du jeu de donnees : {df.shape[0]} lignes, {df.shape[1]} colonnes\n")
    print("Valeurs manquantes par colonne :")
    print(df.isnull().sum(), "\n")
    print("Statistiques descriptives :")
    print(df.describe(), "\n")

    # 3. Matrice de correlation (variables numeriques uniquement)
    corr = df.corr(numeric_only=True)
    print("Matrice de correlation :")
    print(corr.round(3), "\n")

    # 4. Affichage graphique de la matrice de correlation
    fig, ax = plt.subplots()
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    # annotation des valeurs dans chaque case
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                    ha="center", va="center", color="black")
    ax.set_title("Matrice de correlation")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()

    # 5. Regression lineaire multiple : ventes ~ temperature + budget_publicitaire
    variables = ["temperature", "budget_publicitaire"]
    X = df[variables]
    y = df["ventes"]
    modele = LinearRegression()
    modele.fit(X, y)

    # 6. Evaluation via le score R^2
    r2 = r2_score(y, modele.predict(X))

    # 7. Coefficients associes aux variables explicatives
    coefs = dict(zip(variables, modele.coef_))

    # 8. Resume et interpretation
    print("--- Resultats de la regression ---")
    print(f"Score R^2                 : {r2:.4f}")
    print(f"Ordonnee a l'origine      : {modele.intercept_:.2f}")
    for var, coef in coefs.items():
        print(f"Coefficient {var:<20} : {coef:.4f}")

    var_dominante = max(coefs, key=lambda v: abs(coefs[v]))
    print("\n--- Interpretation simple ---")
    print(f"Le modele explique {r2 * 100:.1f} % de la variance des ventes.")
    print("Chaque coefficient indique la variation des ventes pour +1 unite de la variable "
          "(les autres restant constantes).")
    print(f"En valeur absolue, la variable au coefficient le plus eleve est '{var_dominante}'. "
          "Attention : les echelles des variables different (degres vs euros), "
          "le coefficient brut ne reflete donc pas directement l'importance relative.")

    plt.show()


if __name__ == "__main__":
    main()
