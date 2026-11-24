"""ortho — correcteur d'orthographe français et saisie assistée, avec de petits modèles entraînés de zéro.

    import ortho
    c = ortho.load()                       # charge weights/lm.pt et weights/judge.pt
    texte, corrections = c.correct("Je suis alle au marche.")
    suites, _ = c.next_words("La ville de Paris est ")
"""
__version__ = "0.1.0"


def load(alpha=1.5, beta=1.0, weights=None, **kw):
    """Charge le correcteur complet (règles + modèle de langage + juge). Importe torch à la demande.

    weights : dossier contenant lm.pt, judge.pt et (facultatif) lexicon.json — par défaut weights/ du projet."""
    import os
    from .hybrid import Hybrid
    if weights:
        kw.setdefault("ckpt", os.path.join(weights, "lm.pt"))
        kw.setdefault("spell_ckpt", os.path.join(weights, "judge.pt"))
        lex = os.path.join(weights, "lexicon.json")
        if os.path.exists(lex):
            kw.setdefault("lex_path", lex)
    return Hybrid(alpha=alpha, beta=beta, **kw)
