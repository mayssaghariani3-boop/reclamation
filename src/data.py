"""Découpage du corpus et vocabulaire, partagés par tous les notebooks."""

from collections import Counter

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
PAD, UNK = "<pad>", "<unk>"


def split_corpus(df: pd.DataFrame):
    """Découpe en entraînement (70 %), validation (15 %) et test (15 %).

    Stratifié sur « team » : chaque jeu garde les mêmes proportions d'équipes.
    La graine fixe garantit le même découpage à chaque appel.
    """
    train, rest = train_test_split(df, test_size=0.30, stratify=df["team"], random_state=SEED)
    valid, test = train_test_split(rest, test_size=0.50, stratify=rest["team"], random_state=SEED)
    return tuple(part.reset_index(drop=True) for part in (train, valid, test))


def build_vocab(texts, min_count: int = 3, max_size: int = 40_000) -> dict:
    """Associe un numéro à chaque mot vu au moins min_count fois.

    0 est réservé au remplissage (<pad>) et 1 aux mots inconnus (<unk>).
    """
    counts = Counter(word for text in texts for word in text.split())
    words = [w for w, n in counts.most_common(max_size - 2) if n >= min_count]
    return {w: i for i, w in enumerate([PAD, UNK, *words])}
