"""Entraîne le modèle de langage (out/ckpt.pt, 29,6 M) à CORRIGER : « Texte : <fautif> \\n Correction : <correct> ».

Données infinies et gratuites : phrases correctes de Wikipédia (articles jamais utilisés pour les tests) + fautes injectées à la volée par
noise.py (25 % de phrases sans faute pour apprendre à ne PAS toucher ce qui est juste). Perte calculée sur la correction uniquement.

Usage : python train/train_judge.py [--steps 6000] [--out runs/judge]  (voir README pour les options de bruit)
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from ortho import noise, quotidien  # noqa: E402
from ortho.model import GPT, GPTConfig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--out", default="runs/judge")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--init", default="weights/lm.pt", help="poids du modèle de langage de départ")
ap.add_argument("--quot", type=float, default=0.0)   # part de phrases du quotidien (quotidien.py)
ap.add_argument("--heavy", type=float, default=0.0)  # part de phrases entièrement sans accents
ap.add_argument("--multi", type=float, default=0.0)  # part de phrases à 3-5 fautes
ap.add_argument("--agree", type=float, default=0.0)  # proba de casser l'accord sujet-verbe (tu / ils)
ap.add_argument("--apos", type=float, default=0.0)  # proba d'oublier les apostrophes
ap.add_argument("--sentences", help="fichier .jsonl de phrases correctes (une chaîne JSON par ligne) : remplace le corpus Wikipédia")
ap.add_argument("--pairs", help="fichier .jsonl de paires réelles {\"wrong\", \"right\"} à utiliser telles quelles")
ap.add_argument("--pairs-frac", type=float, default=0.3, help="part des exemples tirés des paires réelles")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
device = "mps" if torch.backends.mps.is_available() else "cpu"
rng = random.Random(args.seed)
torch.manual_seed(args.seed)
tok = Tokenizer.from_file("ortho/data/tokenizer.json")
eot = tok.token_to_id("<|endoftext|>")

# --- phrases correctes d'entraînement
sents = []
if args.sentences:
    with open(args.sentences, encoding="utf-8") as f:
        sents = [json.loads(l) for l in f if l.strip()]
else:
    # corpus Wikipédia (data/text) : articles NON « val », fichiers qui ne servent à aucun jeu de test
    TEST_PARTS = {"0010", "0020", "0030", "0050", "0100", "0110", "0120", "0130", "0140", "0060", "0070", "0080", "0090"}
    for p in range(61, 150):
        part = f"{p:04d}"
        if part in TEST_PARTS:
            continue
        for i, l in enumerate(open(f"data/text/part_{part}.jsonl", encoding="utf-8")):
            if i % 100 == 0:
                continue
            a = json.loads(l)
            for s in re.split(r"(?<=[.!?])\s+", a[:30000]):
                if 8 <= len(s.split()) <= 30 and s[0].isupper() and "\n" not in s and not re.search(r"[{}|=<>\[\]]", s) and "  " not in s:
                    sents.append(s)
        if len(sents) > 300_000:
            break
rng.shuffle(sents)
pairs = []
if args.pairs:
    with open(args.pairs, encoding="utf-8") as f:
        pairs = [(d["wrong"], d["right"]) for d in map(json.loads, (l for l in f if l.strip()))]
if not sents and not pairs and args.quot < 1:
    sys.exit("aucune phrase d'entraînement : fournir --sentences / --pairs, ou un corpus dans data/text")
print(f"{len(sents):,} phrases correctes d'entraînement · {len(pairs)} paires réelles", flush=True)

ck = torch.load(args.init, map_location="cpu")
model = GPT(GPTConfig(**ck["cfg"]))
model.load_state_dict(ck["model"])
model.to(device).train()
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
print(f"départ : modèle de langage {model.num_params()/1e6:.1f} M · {device}", flush=True)


def example():
    if pairs and rng.random() < args.pairs_frac:  # paire réelle (faute → correction)
        bad, s = rng.choice(pairs)
        p = tok.encode(f"Texte : {bad}\nCorrection :").ids
        c = tok.encode(" " + s).ids + [eot]
        return (p + c)[:model.c.block_size], ([-100] * len(p) + c)[:model.c.block_size]
    quot = rng.random() < args.quot or not sents
    s = quotidien.gen(rng) if quot else rng.choice(sents)
    r = rng.random()
    w = {"accord": 3, "conjugaison": 3, "homophone": 3} if quot else None
    if r < 0.2:
        bad = s
    elif r < 0.2 + args.heavy:
        bad = noise.corrupt(s, rng, weights=w, mode="unaccent", agree=args.agree, apos=args.apos)[0]
    elif r < 0.2 + args.heavy + args.multi:
        bad = noise.corrupt(s, rng, weights=w, mode="multi", agree=args.agree, apos=args.apos)[0]
    else:
        bad = noise.corrupt(s, rng, n=rng.choice([1, 1, 2]) if quot else None, weights=w, agree=args.agree, apos=args.apos)[0]
    if bad == s and r >= 0.2:  # la faute n'a pas pu être injectée : phrase laissée telle quelle (exemple « ne rien changer »)
        pass
    p = tok.encode(f"Texte : {bad}\nCorrection :").ids
    c = tok.encode(" " + s).ids + [eot]
    return (p + c)[:model.c.block_size], ([-100] * len(p) + c)[:model.c.block_size]


def lr_at(s, warm=200):
    if s < warm:
        return args.lr * (s + 1) / warm
    return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm))))


t0, ema = time.time(), None
for s in range(args.steps):
    batch = [example() for _ in range(args.batch)]
    L = max(len(a) for a, _ in batch)
    x = torch.tensor([a + [eot] * (L - len(a)) for a, _ in batch], device=device)
    y = torch.tensor([b + [-100] * (L - len(b)) for _, b in batch], device=device)
    for g in opt.param_groups:
        g["lr"] = lr_at(s)
    logits, _ = model(x[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, 1:].reshape(-1), ignore_index=-100)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    lv = float(loss.detach())
    ema = lv if ema is None else 0.98 * ema + 0.02 * lv
    if s % 50 == 0:
        print(f"[spell] étape {s}/{args.steps} · loss {ema:.4f} · {time.time()-t0:.0f}s", flush=True)
    if s and s % 1000 == 0:
        torch.save({"model": model.state_dict(), "cfg": ck["cfg"], "step": s, "kind": "spell"}, f"{args.out}/ckpt.pt")
torch.save({"model": model.state_dict(), "cfg": ck["cfg"], "step": args.steps, "kind": "spell"}, f"{args.out}/ckpt.pt")
print(f"[spell] TERMINÉ · {args.steps} étapes · loss {ema:.4f} · {time.time()-t0:.0f}s", flush=True)
