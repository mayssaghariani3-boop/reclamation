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
| Baha Ouertani | Deep learning et démo | `src/deep.py`, `src/predict.py`, `app/app.py`, `notebooks/03_modeling.ipynb` (partie 2) |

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
| `notebooks/04_evaluation.ipynb` | Évaluation finale, analyse des erreurs et interprétabilité |

Le code partagé est dans `src/`, les figures dans `reports/figures/`.

## Résultats

Résultats sur le jeu de test (9 735 réclamations jamais vues pendant l'entraînement) :

| Modèle | Exactitude | Précision macro | Rappel macro | F1 macro |
|---|---|---|---|---|
| LinearSVC | 0,871 | 0,847 | 0,838 | 0,842 |
| Régression logistique | 0,867 | 0,835 | 0,842 | 0,838 |
| BiLSTM + attention | 0,858 | 0,816 | 0,839 | 0,826 |
| TextCNN (pré-entraîné) | 0,848 | 0,806 | 0,832 | 0,817 |
| ComplementNB | 0,837 | 0,826 | 0,755 | 0,781 |

- **LinearSVC obtient le meilleur F1 macro.** Sur ces données, les réseaux de neurones ne font pas mieux que les modèles classiques.
- **Le BiLSTM avec attention est le meilleur réseau de neurones**, devant le TextCNN.
- **Compensation financière** : la régression logistique classe 12,5 % des réclamations en priorité haute et retrouve ainsi 66 % de celles qui ont abouti à une compensation. Parmi les réclamations signalées, 38 % en ont réellement obtenu une.

![Comparaison des modèles sur le test](reports/figures/14_test_comparaison.png)

Les tableaux complets sont dans `reports/results/`.

## Démo

Les modèles nécessaires à la démo sont fournis dans `models/` : il n'est pas nécessaire de télécharger les données ni d'exécuter les notebooks. Après l'installation des dépendances, depuis la racine du projet :

```powershell
.venv\Scripts\python.exe app\app.py
```

Ouvrez ensuite <http://127.0.0.1:7860>. Le chargement des modèles peut prendre une trentaine de secondes.

La démo lit une réclamation **en anglais** et affiche :

- l'équipe proposée par la régression logistique, qui fournit directement des probabilités ;
- un second avis du BiLSTM, avec une alerte en cas de désaccord ;
- le niveau de priorité et les mots qui ont le plus compté.

![Capture de la démo](reports/figures/19_demo.png)

Limites : les données sont américaines et datent de 2015-2016, et une probabilité élevée ne garantit pas une bonne réponse. C'est un démonstrateur pédagogique : une personne doit vérifier les décisions.
