"""Télécharge les réclamations du CFPB dans data/ si le fichier manque, puis le vérifie.

Utilisation, depuis la racine du projet :
    python scripts/download_data.py
"""

import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = ("https://raw.githubusercontent.com/enyu0226/Consumer-Complaints-Classifications/"
       "master/data/consumer_complaints.csv.zip")
ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "consumer_complaints.csv.zip"


def download():
    TARGET.parent.mkdir(exist_ok=True)
    print("Téléchargement (42 Mo)...")
    # Fichier provisoire : un téléchargement interrompu ne laisse pas un .zip abîmé
    partial = TARGET.with_name(TARGET.name + ".part")
    urllib.request.urlretrieve(URL, partial)
    partial.replace(TARGET)


def main():
    if TARGET.exists():
        print(f"Déjà présent : {TARGET.relative_to(ROOT)}")
    else:
        download()
    if not zipfile.is_zipfile(TARGET):
        raise SystemExit(f"Fichier abîmé : supprimez {TARGET} puis relancez ce script.")

    column = "consumer_complaint_narrative"
    texts = pd.read_csv(TARGET, usecols=[column], dtype=str)[column]
    n_texts = int((texts.fillna("").str.strip() != "").sum())
    print(f"{len(texts)} réclamations, dont {n_texts} avec un texte")
    if (len(texts), n_texts) != (555_957, 66_806):
        print("Attention : on attendait 555957 réclamations, dont 66806 avec un texte.")


if __name__ == "__main__":
    main()
