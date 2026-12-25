"""Nettoyage des réclamations clients.

Ce module est partagé par tous les notebooks et par l'application :
le texte est donc nettoyé exactement de la même façon à l'entraînement
et à l'utilisation.
"""

import re
from functools import lru_cache

from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Jetons spéciaux : on garde l'information « il y avait une date ici »
# sans garder la valeur, qui n'apprend rien sur le sujet de la réclamation.
URL, DATE, MONEY, REDACTED = "<url>", "<date>", "<money>", "<redacted>"
SPECIAL_TOKENS = [URL, DATE, MONEY, REDACTED]

# À donner à CountVectorizer / TfidfVectorizer : le motif par défaut de
# scikit-learn supprimerait les chevrons et confondrait <date> avec « date ».
TOKEN_PATTERN = r"<[a-z]+>|[a-z]{2,}"

_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
# Dates masquées (XX/XX/XXXX, XX/XX/2015) ou en clair (03/15/2015)
_DATE = re.compile(r"\b(?:X{2}|\d{1,2})/(?:X{2}|\d{1,2})/(?:X{2,4}|\d{2,4})\b", re.IGNORECASE)
# Montants : {$123.45} dans la base publique, $123.45 dans un texte saisi à la main
_MONEY = re.compile(r"\{\s*\$\s*[\d.,]*\s*\}|\$\s*\d[\d.,]*")
# Données personnelles masquées par l'organisme : XX, XXXX, XXXXXXXX...
_REDACTED = re.compile(r"X{2,}", re.IGNORECASE)
# La base sépare souvent les contractions (« I 've », « did n't ») : on les recolle
_SPLIT_CONTRACTION = re.compile(r"\s+(n['’]t|['’](?:ve|s|m|re|ll|d|t))\b")
_APOSTROPHE = re.compile(r"['’`]")
# Tout ce qui n'est ni un jeton spécial ni une suite de lettres est supprimé
_TOKEN = re.compile(r"<(?:url|date|money|redacted)>|[a-z]+")
_REPEATED_REDACTED = re.compile(r"<redacted>(?: <redacted>)+")


# Étapes de clean_text, dans l'ordre. L'ordre compte : une date masquée contient
# des X, il faut donc la reconnaître avant de remplacer les X restants.
CLEAN_STEPS = [
    ("Adresses web", lambda t: _URL.sub(f" {URL} ", t)),
    ("Dates", lambda t: _DATE.sub(f" {DATE} ", t)),
    ("Montants", lambda t: _MONEY.sub(f" {MONEY} ", t)),
    ("Données masquées", lambda t: _REDACTED.sub(f" {REDACTED} ", t)),
    ("Minuscules", str.lower),
    # « didn't » devient « didnt » : la négation reste un seul mot
    ("Contractions", lambda t: _APOSTROPHE.sub("", _SPLIT_CONTRACTION.sub(r"\1", t))),
    ("Chiffres, ponctuation, espaces", lambda t: " ".join(_TOKEN.findall(t))),
    ("Fusion des <redacted>", lambda t: _REPEATED_REDACTED.sub(REDACTED, t)),
]


def clean_text(text: str) -> str:
    """Renvoie le texte nettoyé (mots en minuscules et jetons spéciaux).

    >>> clean_text("On XX/XX/2015, XXXX XXXX charged me {$35.00}! I didn't agree.")
    'on <date> <redacted> charged me <money> i didnt agree'
    >>> clean_text("I 've called, they did n't answer. See https://example.com")
    'ive called they didnt answer see <url>'
    """
    text = str(text)
    for _, step in CLEAN_STEPS:
        text = step(text)
    return text


# --- Préparation supplémentaire pour les modèles « sac de mots » (TF-IDF) ---

# Les négations changent le sens d'une réclamation (« not my debt »). La liste de
# scikit-learn contient aussi des formes sans apostrophe : cant, couldnt, hasnt.
NEGATIONS = {"not", "no", "nor", "never", "cannot", "without", "cant", "couldnt", "hasnt"}
# Mots de la liste de scikit-learn qui ont un vrai sens en finance
FINANCE_WORDS = {"bill", "call", "interest", "amount"}
BOW_STOP_WORDS = frozenset(ENGLISH_STOP_WORDS - NEGATIONS - FINANCE_WORDS)

_BOW_TOKEN = re.compile(r"<[a-z]+>|[a-z]+(?:'[a-z]+)*")
_STEMMER = SnowballStemmer("english")


@lru_cache(maxsize=None)
def _stem(word: str) -> str:
    # Les mêmes mots reviennent sans cesse : le cache évite de refaire le calcul
    return word if word.startswith("<") else _STEMMER.stem(word)


def normalize_for_bow(text: str, stem: bool = True, stopwords: bool = True) -> str:
    """Prépare un texte déjà nettoyé pour TF-IDF.

    stopwords : retire les mots vides anglais, en gardant les négations.
    stem      : réduit chaque mot à sa racine (« payments », « payment » -> « payment »).

    >>> normalize_for_bow("i did not receive the payments of <money>")
    'did not receiv payment <money>'
    """
    tokens = _BOW_TOKEN.findall(text)
    if stopwords:
        tokens = [t for t in tokens if t not in BOW_STOP_WORDS]
    if stem:
        tokens = [_stem(t) for t in tokens]
    return " ".join(tokens)
