"""Emplacements des fichiers : données livrées avec le paquet, poids téléchargés à part."""
import os

PKG = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PKG)
DATA = os.path.join(PKG, "data")  # tokenizer.json, lexicon.json (livrés)


def weights_dir():
    """Dossier des poids : variable d'environnement ORTHO_WEIGHTS, sinon <projet>/weights."""
    return os.environ.get("ORTHO_WEIGHTS") or os.path.join(ROOT, "weights")


def weights_path(name):
    p = os.path.join(weights_dir(), name)
    if not os.path.exists(p):
        raise FileNotFoundError(f"poids introuvables : {p}\nVoir weights/README.md (téléchargement ou export depuis un entraînement).")
    return p
