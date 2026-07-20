"""
Rattrapage - Initiation Python IA
Question 1 - Analyse numerique avec NumPy

L'entreprise dispose des ventes journalieres (en milliers d'euros) d'un produit.
Ce script :
    1. Cree un tableau NumPy a partir de la liste des ventes.
    2. Calcule la moyenne, la mediane et l'ecart-type.
    3. Identifie les ventes superieures a la moyenne.
    4. Normalise les donnees selon la formule z-score : (A - moyenne(A)) / ecart_type(A).
    5. Affiche l'ensemble des resultats de maniere lisible.
"""

import numpy as np


def main():
    # 1. Creation du tableau NumPy a partir de la liste fournie dans le sujet
    ventes = [12, 15, 14, 10, 18, 20, 17, 16, 13, 19, 22, 21, 18, 17, 23]
    arr = np.array(ventes)

    # 2. Statistiques descriptives
    moyenne = np.mean(arr)
    mediane = np.median(arr)
    ecart_type = np.std(arr)  # ecart-type de population (ddof=0)

    # 3. Ventes superieures a la moyenne (masque booleen)
    ventes_sup_moyenne = arr[arr > moyenne]

    # 4. Normalisation z-score : (A - moyenne) / ecart-type
    ventes_normalisees = (arr - moyenne) / ecart_type

    # 5. Affichage lisible et labellise
    print("=" * 55)
    print("Question 1 - Analyse numerique avec NumPy")
    print("=" * 55)
    print(f"Tableau des ventes          : {arr}")
    print(f"Moyenne                     : {moyenne:.2f}")
    print(f"Mediane                     : {mediane:.2f}")
    print(f"Ecart-type                  : {ecart_type:.2f}")
    print(f"Ventes > moyenne ({moyenne:.2f})   : {ventes_sup_moyenne}")
    print("Ventes normalisees (z-score) :")
    print(np.round(ventes_normalisees, 3))


if __name__ == "__main__":
    main()
