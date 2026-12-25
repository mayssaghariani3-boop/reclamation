# Tri automatique des réclamations clients

Projet de deep learning (traitement du langage naturel) réalisé par :

- Manar Lazzem
- Mayssa Ghariani
- Hiba Bargaoui
- Baha Ouertani

## Répartition du travail

| Membre | Partie | Fichiers principaux |
|---|---|---|
| Mayssa Ghariani | Données et exploration | `scripts/download_data.py`, `notebooks/01_eda.ipynb`, figures 01 à 10 |
| Manar Lazzem | Prétraitement du texte | `src/preprocessing.py`, `src/data.py`, `notebooks/02_preprocessing.ipynb` |
| Hiba Bargaoui | Modèles classiques et résultats | `notebooks/03_modeling.ipynb` (partie 1) |
| Baha Ouertani | Deep learning et démo | `src/deep.py`, `notebooks/03_modeling.ipynb` (partie 2) |

## Le problème

Une banque reçoit chaque jour de nombreuses réclamations écrites, qu'il faut lire et transmettre à la bonne équipe.
Ce projet lit le texte d'une réclamation et prédit **l'équipe** qui doit la traiter, parmi huit.
Il estime aussi si elle risque d'aboutir à une **compensation financière**, pour la traiter en priorité.

## Les données

[Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) du CFPB, l'organisme américain de protection des consommateurs de services financiers. Ce sont des données publiques.

Nous utilisons les réclamations publiées avec leur texte entre mars 2015 et avril 2016, en anglais : 66 806 textes, puis 64 895 après nettoyage. Le fichier est téléchargé depuis [cette copie sur GitHub](https://github.com/enyu0226/Consumer-Complaints-Classifications).

## Installation (Windows)

Le projet a été développé avec Python 3.14.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts\download_data.py
```

## Ordre des notebooks

Exécutez-les dans cet ordre : chacun utilise les fichiers créés par le précédent.

| Notebook | Contenu |
|---|---|
| `notebooks/01_eda.ipynb` | Exploration et nettoyage des données |
| `notebooks/02_preprocessing.ipynb` | Découpage des données et représentation du texte |
| `notebooks/03_modeling.ipynb` | Modèles de référence et deep learning |

Le code partagé est dans `src/`, les figures dans `reports/figures/`.

## Résultats

*À compléter.*

## Démo

*À compléter.*
