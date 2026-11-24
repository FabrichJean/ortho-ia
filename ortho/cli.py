"""Ligne de commande : python -m ortho "texte à corriger"   |   echo "texte" | python -m ortho   |   --next "début de phrase "."""
import argparse
import sys


def main():
    ap = argparse.ArgumentParser(prog="ortho", description="Correction d'orthographe française (petits modèles entraînés de zéro).")
    ap.add_argument("texte", nargs="*", help="texte à corriger (sinon lu sur l'entrée standard)")
    ap.add_argument("--next", action="store_true", help="propose le mot suivant au lieu de corriger")
    ap.add_argument("--details", action="store_true", help="affiche chaque correction, son type et sa confiance")
    a = ap.parse_args()
    text = " ".join(a.texte) if a.texte else sys.stdin.read().rstrip("\n")
    if not text.strip():
        ap.error("aucun texte")
    import ortho
    c = ortho.load()
    if a.next:
        sug, trailing = c.next_words(text)
        for s in sug:
            print(f"{s['text']}\t{s['p']:.0%}")
        return
    out, changes = c.correct(text)
    print(out)
    if a.details:
        for ch in changes:
            print(f"  {ch['from']} → {ch['to']}  ({ch['reason']}, gain {ch['gain']})", file=sys.stderr)
