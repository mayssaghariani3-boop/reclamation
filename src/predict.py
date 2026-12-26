"""Prédiction pour une seule réclamation, utilisée par la démo.

Exemple, depuis la racine du projet :
    .venv\\Scripts\\python.exe src\\predict.py "They keep calling me about a debt I already paid."
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from preprocessing import clean_text, normalize_for_bow

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MIN_WORDS = 5  # même règle que pour le corpus d'entraînement


@lru_cache(maxsize=1)
def load_classic():
    """Charge une seule fois les modèles, les noms des termes et le seuil de priorité."""
    team = joblib.load(MODELS / "team_logreg.joblib")
    monetary = joblib.load(MODELS / "monetary_logreg.joblib")
    summary = json.loads((ROOT / "reports" / "results" / "summary.json").read_text(encoding="utf-8"))
    # get_feature_names_out est lent (près de 200 000 termes) : on garde le résultat
    return team, monetary, team["tfidf"].get_feature_names_out(), summary["priority_threshold"]


@lru_cache(maxsize=1)
def load_bilstm():
    """Charge le BiLSTM (second avis), ou renvoie None si ses fichiers manquent."""
    if not (MODELS / "bilstm" / "model.pt").exists():
        return None
    import deep  # importé ici : PyTorch est long à charger et n'est utile qu'au second avis
    return deep, *deep.load_model(MODELS / "bilstm")


def predict(text: str, second_opinion: bool = True, n_terms: int = 8) -> dict:
    """Analyse une réclamation en anglais.

    Renvoie : team, probabilities (8 équipes, ordre décroissant), monetary_score, threshold,
    high_priority, terms (n-grammes en faveur de l'équipe et leur poids), bilstm_team, bilstm_probability.
    Lève ValueError si le texte est trop court ou ne contient aucun terme connu.
    """
    clean = clean_text(text or "")
    if len(clean.split()) < MIN_WORDS:
        raise ValueError(f"Texte trop court : écrivez au moins {MIN_WORDS} mots.")
    bow = [normalize_for_bow(clean)]
    team_model, monetary_model, names, threshold = load_classic()

    x = team_model["tfidf"].transform(bow)
    if x.nnz == 0:
        raise ValueError("Aucun mot connu : le texte doit être en anglais.")
    classifier = team_model["clf"]
    probabilities = classifier.predict_proba(x)[0]
    order = np.argsort(-probabilities)
    best = order[0]

    # Contribution d'un terme = sa valeur TF-IDF × son coefficient pour l'équipe prédite
    contributions = x.data * classifier.coef_[best][x.indices]
    top = [i for i in np.argsort(-contributions)[:n_terms] if contributions[i] > 0]

    # Score de classement : le modèle étant pondéré, ce n'est pas une vraie probabilité
    score = float(monetary_model.predict_proba(bow)[0, 1])
    result = {
        "team": str(classifier.classes_[best]),
        "probabilities": {str(classifier.classes_[i]): float(probabilities[i]) for i in order},
        "monetary_score": score,
        "threshold": threshold,
        "high_priority": score >= threshold,
        "terms": [(str(names[x.indices[i]]), float(contributions[i])) for i in top],
        "bilstm_team": None,
        "bilstm_probability": None,
    }
    loaded = load_bilstm() if second_opinion else None
    if loaded:
        deep, model, vocab, config = loaded
        p = deep.predict_proba(model, [vocab.encode(clean, config["max_len"])])[0]
        result["bilstm_team"], result["bilstm_probability"] = config["labels"][int(p.argmax())], float(p.max())
    return result


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2:
        raise SystemExit('Utilisation : python src/predict.py "texte de la réclamation en anglais"')
    print(json.dumps(predict(sys.argv[1]), ensure_ascii=False, indent=2))
