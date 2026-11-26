"""Banc d'essai du correcteur d'orthographe.

    python eval/bench.py --set indep2 [--fails 10] [--n 100]

Jeux (eval/data/) :
  indep, indep2 : phrases écrites À LA MAIN (avec fautes réalistes), jamais utilisées pour régler le correcteur sauf indep (lu pour analyser les échecs).
  dev, test     : fautes synthétiques injectées dans des phrases de Wikipédia (articles absents de l'entraînement).
  clean         : phrases DÉJÀ correctes — le correcteur ne doit pas y toucher (mesure la sur-correction).
Mesures : phrase exactement corrigée · rappel / précision des corrections (alignement mot à mot) · part de phrases modifiées.
"""
import argparse
import collections
import difflib
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from ortho.corrector import PIECE  # noqa: E402

SETS = {"dev": "synth_dev", "test": "synth_test", "clean": "clean_test", "indep": "indep_test", "indep2": "indep2_test"}


def edits(a, b):
    ta, tb = PIECE.findall(a), PIECE.findall(b)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes():
        if op != "equal":
            out.append(("".join(ta[i1:i2]).strip(), "".join(tb[j1:j2]).strip()))
    return out


def evaluate(rows, fix, label=""):
    n = exact = changed = tp = npred = ngold = 0
    by_type = collections.defaultdict(lambda: [0, 0])
    fails = []
    t0 = time.time()
    for r in rows:
        pred = fix(r["wrong"])
        g, p = edits(r["wrong"], r["right"]), edits(r["wrong"], pred)
        n += 1
        exact += pred == r["right"]
        changed += pred != r["wrong"]
        gc, pc = collections.Counter(g), collections.Counter(p)
        tp += sum((gc & pc).values()); npred += len(p); ngold += len(g)
        for e in r.get("edits", []):
            k = (e[1], e[0])
            by_type[e[2]][1] += 1
            by_type[e[2]][0] += pc.get(k, 0) > 0
        if pred != r["right"] and len(fails) < 12:
            fails.append((r["wrong"], pred, r["right"]))
    res = {"n": n, "exact": exact / n, "changed": changed / n, "precision": tp / max(npred, 1), "recall": tp / max(ngold, 1), "seconds": round(time.time() - t0, 1),
           "by_type": {k: v[0] / v[1] for k, v in by_type.items()}, "fails": fails}
    return res


def show(res, name):
    print(f"[{name}] {res['n']} phrases · phrase exacte {res['exact']*100:.0f} % · fautes corrigées (rappel) {res['recall']*100:.0f} % · précision {res['precision']*100:.0f} % · "
          f"phrases modifiées {res['changed']*100:.0f} % · {res['seconds']} s")
    if res["by_type"]:
        print("    rappel par type :", {k: f"{v*100:.0f}%" for k, v in sorted(res["by_type"].items())})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=SETS)
    ap.add_argument("--file", help="jeu personnalisé (.jsonl de {wrong, right}) à la place de --set")
    ap.add_argument("--weights", help="dossier de poids (lm.pt, judge.pt, lexicon.json)")
    ap.add_argument("--json", help="écrit le résultat dans ce fichier JSON")
    ap.add_argument("--n", type=int, default=0, help="limiter aux n premières phrases")
    ap.add_argument("--fails", type=int, default=0, help="afficher n échecs")
    a = ap.parse_args()
    if not a.set and not a.file:
        ap.error("--set ou --file requis")
    import ortho
    c = ortho.load(weights=a.weights)
    path = a.file or os.path.join(ROOT, "eval", "data", SETS[a.set] + ".jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if a.n:
        rows = rows[: a.n]
    res = evaluate(rows, lambda s: c.correct(s)[0])
    show(res, a.set or os.path.basename(a.file))
    if a.json:
        json.dump({k: v for k, v in res.items() if k != "fails"}, open(a.json, "w"), ensure_ascii=False)
    for w, p, r in res["fails"][: a.fails]:
        print(f"   ✗ {w}\n     obtenu  {p}\n     attendu {r}")
