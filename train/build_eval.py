"""Reconstruit le lexique (ortho/data/lexicon.json) et les jeux d'évaluation synthétiques (eval/data/) à partir du corpus data/text/.

  python train/build_eval.py

Les jeux écrits à la main (indep_test.jsonl, indep2_test.jsonl) sont livrés tels quels et ne sont pas régénérés.

Règle d'or : les phrases de test viennent d'articles « val » de Wikipédia (1 article sur 100 par part), JAMAIS vus à l'entraînement du
modèle de langage, et jamais utilisés pour construire le lexique.
"""
import collections
import json
import os
import random
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from ortho import noise  # noqa: E402

OUT = "eval/data"
LEXICON = "ortho/data/lexicon.json"
WORD = re.compile(r"[A-Za-zÀ-ÿœŒ]+")

def articles(part):
    return [json.loads(l) for l in open(f"data/text/part_{part}.jsonl", encoding="utf-8")]


def val_sentences(parts, n, seed):
    rng = random.Random(seed)
    sents = []
    for part in parts:
        for i, a in enumerate(articles(part)):
            if i % 100 != 0:  # articles « val » : jamais appris
                continue
            for s in re.split(r"(?<=[.!?])\s+", a[:40000]):
                if 8 <= len(s.split()) <= 30 and s[0].isupper() and "\n" not in s and not re.search(r"[{}|=<>\[\]]", s) and "  " not in s:
                    sents.append(s)
    rng.shuffle(sents)
    return sents[:n]


def build_lexicon(parts=range(0, 60), min_count=2):
    cnt = collections.Counter()
    for p in parts:
        part = f"{p:04d}"
        for i, a in enumerate(articles(part)):
            if i % 100 == 0:  # exclut les articles de test
                continue
            cnt.update(w.lower() for w in WORD.findall(a))
    lex = {w: c for w, c in cnt.items() if c >= min_count}
    json.dump(lex, open(LEXICON, "w", encoding="utf-8"), ensure_ascii=False)
    return lex


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(LEXICON):
        lex = build_lexicon()
        print(f"lexique : {len(lex):,} mots (≥ 2 occurrences)")
    for name, parts, seed in (("dev", ("0010", "0020", "0030", "0050"), 11), ("test", ("0100", "0110", "0120", "0130", "0140"), 22)):
        sents = val_sentences(parts, 700, seed)
        rng = random.Random(seed + 100)
        with open(f"{OUT}/synth_{name}.jsonl", "w", encoding="utf-8") as f:
            for s in sents[:400]:
                bad, edits = noise.corrupt(s, rng)
                if edits:
                    f.write(json.dumps({"wrong": bad, "right": s, "edits": [[e[1], e[2], e[3]] for e in edits]}, ensure_ascii=False) + "\n")
    with open(f"{OUT}/clean_test.jsonl", "w", encoding="utf-8") as f:  # phrases DÉJÀ correctes : le correcteur ne doit pas y toucher
        for t in val_sentences(("0060", "0070", "0080", "0090"), 300, 33):
            f.write(json.dumps({"wrong": t, "right": t, "edits": []}, ensure_ascii=False) + "\n")
    for f in ("synth_dev", "synth_test", "clean_test"):
        n = sum(1 for _ in open(f"{OUT}/{f}.jsonl"))
        print(f"{f:<12}{n:>5} phrases")


if __name__ == "__main__":
    main()
