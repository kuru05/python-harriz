# Rattrapage - Initiation Python IA

Projet de rattrapage — **Bachelor B3 Dev / H3 HITEMA**. Cinq scripts Python répondant chacun
à une question du sujet, autour de l'analyse de données clients et ventes d'une entreprise
de vente en ligne (NumPy, Pandas, Matplotlib, Scikit-Learn).

## Prérequis

- Python 3.10+
- Dépendances :

```bash
pip install numpy pandas matplotlib scikit-learn
```

## Structure

| Fichier | Question | Bibliothèque | Description |
|---|---|---|---|
| `Exo1.py` | Q1 | NumPy | Analyse numérique d'une liste de ventes journalières. |
| `Exo2.py` | Q2 | Pandas | Manipulation de `clients.csv`, export des clients premium. |
| `Exo3.py` | Q3 | Matplotlib | Visualisations (histogramme, nuage de points, barres). |
| `Exo4.py` | Q4 | Scikit-Learn | Régression linéaire : prédire le montant d'achat selon l'âge. |
| `Exo5.py` | Q5 | Pandas + Scikit-Learn | Étude complète de `ventes.csv` (EDA, corrélation, régression multiple). |

### Données

Les fichiers CSV ne sont **pas fournis** : chaque script génère automatiquement les données
synthétiques dont il a besoin si le fichier est absent.

- `clients.csv` — colonnes `id_client, age, ville, montant_achat` (utilisé par Exo2/3/4).
- `ventes.csv` — colonnes `date, temperature, budget_publicitaire, ventes` (utilisé par Exo5).
- `clients_premium.csv` — produit par Exo2 (clients dont `montant_achat > 500 €`).

Une graine fixe (`np.random.seed(42)`) garantit la reproductibilité et un `clients.csv`
identique quel que soit le script qui le génère.

## Exécution

Chaque script est autonome. Depuis le dossier du projet :

```bash
python Exo1.py
python Exo2.py
python Exo3.py
python Exo4.py
python Exo5.py
```

Les scripts Exo3, Exo4 et Exo5 ouvrent des fenêtres Matplotlib (`plt.show()`).
En environnement non interactif, définir un backend fichier avant l'exécution :

```bash
# Windows PowerShell
$env:MPLBACKEND = "Agg"
# Linux / macOS
export MPLBACKEND=Agg
```

## Détail des questions

### Exo1 — Analyse numérique avec NumPy
Crée un tableau NumPy, calcule moyenne / médiane / écart-type, identifie les ventes
supérieures à la moyenne, normalise les données (z-score `(A - Ā) / σA`).

### Exo2 — Manipulation de données avec Pandas
Charge le CSV, affiche le nombre de clients, les 5 premières lignes et les statistiques
descriptives, calcule le montant moyen par ville, extrait les clients premium et les
sauvegarde dans `clients_premium.csv`.

### Exo3 — Visualisation avec Matplotlib
Histogramme de la distribution des âges, nuage de points âge vs montant d'achat, graphique
en barres du montant moyen par ville. Chaque figure a un titre, des axes nommés et une grille.

### Exo4 — Régression linéaire avec Scikit-Learn
Découpe le jeu en 80 % entraînement / 20 % test, entraîne une régression linéaire
(âge → montant d'achat), évalue via R² et MSE, trace les points réels et la droite de régression.

### Exo5 — Étude complète d'un jeu de données
Analyse exploratoire (dimensions, valeurs manquantes, statistiques), matrice de corrélation
affichée en heatmap, régression linéaire multiple (`temperature` + `budget_publicitaire`
→ `ventes`), score R², coefficients et interprétation.

## Auteur

Merlin COUDOL
