"""Boucle d'entraînement (PyTorch, GPU Apple via MPS).

Usage :
  python train/train_lm.py --preset tiny      # test rapide (~2 min)
  python train/train_lm.py --preset small     # ~30M params, quelques heures
  python train/train_lm.py --resume           # reprend depuis out/ckpt.pt
"""
import argparse
import glob
import math
import os
import time

import numpy as np
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from ortho.model import GPT, GPTConfig  # noqa: E402

PRESETS = {
    "tiny":  dict(n_layer=4, n_head=4, n_embd=256, block_size=256, batch=32, steps=300,  lr=1e-3),
    "small": dict(n_layer=8, n_head=8, n_embd=512, block_size=512, batch=16, steps=20000, lr=6e-4),
}

ap = argparse.ArgumentParser()
ap.add_argument("--preset", default="tiny", choices=PRESETS)
ap.add_argument("--steps", type=int)
ap.add_argument("--accum", type=int, default=2, help="accumulation de gradient")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--out", default="out")
ap.add_argument("--init", help="démarre depuis les poids de ce checkpoint (optimiseur et pas remis à zéro)")
ap.add_argument("--lr", type=float, help="pas d'apprentissage maximal (remplace celui du preset)")
ap.add_argument("--save-opt", action="store_true", help="conserver aussi l'état de l'optimiseur dans le checkpoint (3x plus gros)")
ap.add_argument("--tok-dir", default="data/tok", help="dossier des tokens (train_*.bin, val_*.bin)")
ap.add_argument("--tag", help="étiquette : ajoute des lignes « [tag] étape X/Y · loss L · Ts » pour le tableau de bord")
args = ap.parse_args()

P = dict(PRESETS[args.preset])
if args.lr:
    P["lr"] = args.lr
steps = args.steps or P["steps"]
os.makedirs(args.out, exist_ok=True)
ckpt_path = f"{args.out}/ckpt.pt"

device = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(1337)

vocab = int(open("data/vocab_size.txt").read()) if os.path.exists("data/vocab_size.txt") else 8192


class Data:
    """Corpus PROGRESSIF : relit data/tok/*.bin régulièrement, donc le modèle
    profite des nouvelles parts dès qu'elles sont téléchargées et encodées."""

    def __init__(self):
        self.parts = {"train": [], "val": []}
        self.refresh()

    def refresh(self):
        for split in ("train", "val"):
            known = {p[0] for p in self.parts[split]}
            for f in sorted(glob.glob(f"{args.tok_dir}/{split}_*.bin")):
                if f not in known and os.path.getsize(f) > 4096:
                    self.parts[split].append((f, np.memmap(f, dtype=np.uint16, mode="r")))
        self.n = {k: sum(len(a) for _, a in v) for k, v in self.parts.items()}

    def batch(self, split, bs, T):
        ps = [a for _, a in self.parts[split] if len(a) > T + 2]
        if not ps and split == "val":  # petit jeu sans validation exploitable : on évalue sur l'entraînement
            ps = [a for _, a in self.parts["train"] if len(a) > T + 2]
        w = np.array([len(a) for a in ps], dtype=np.float64)
        pick = np.random.choice(len(ps), bs, p=w / w.sum())
        xs, ys = [], []
        for k in pick:
            a = ps[k]
            i = np.random.randint(0, len(a) - T - 1)
            xs.append(a[i:i + T])
            ys.append(a[i + 1:i + 1 + T])
        x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)
        return x, y


data = Data()
assert data.n["train"] > 0, "Aucune donnée : lance extract.py puis prepare.py"


def get_batch(split, bs, T):
    return data.batch(split, bs, T)


cfg = GPTConfig(vocab_size=vocab, block_size=P["block_size"], n_layer=P["n_layer"],
                n_head=P["n_head"], n_embd=P["n_embd"])
model = GPT(cfg).to(device)
decay = [p for p in model.parameters() if p.dim() >= 2]
nodecay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
    lr=P["lr"], betas=(0.9, 0.95),
)

step0, best = 0, float("inf")
if args.init and not (args.resume and os.path.exists(ckpt_path)):
    model.load_state_dict(torch.load(args.init, map_location=device)["model"])
    print(f"Poids de départ : {args.init}", flush=True)
if args.resume and os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ck["model"])
    if "opt" in ck:
        opt.load_state_dict(ck["opt"])
    step0, best = ck["step"], ck["best"]
    print(f"Reprise à l'étape {step0}")

print(f"{model.num_params()/1e6:.1f}M paramètres · {device} · {data.n["train"]/1e6:.1f}M tokens train (corpus progressif)")
tok_per_step = P["batch"] * args.accum * P["block_size"]


def lr_at(s, warmup=200):
    if s < warmup:
        return P["lr"] * (s + 1) / warmup
    prog = (s - warmup) / max(1, steps - warmup)
    return P["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))  # cosine -> 10%


@torch.no_grad()
def evaluate(n=20):
    model.eval()
    ls = []
    for _ in range(n):
        x, y = get_batch("val", P["batch"], P["block_size"])
        ls.append(model(x, y)[1].item())
    model.train()
    return sum(ls) / len(ls)


def save(s):
    """Écriture ATOMIQUE (fichier temporaire puis remplacement) : une écriture ratée (disque plein) ne détruit jamais le checkpoint précédent.
    L'état de l'optimiseur (2 x la taille du modèle) n'est conservé qu'avec --save-opt ; sans lui, on ne peut reprendre qu'avec un optimiseur neuf."""
    obj = {"model": model.state_dict(), "cfg": cfg.__dict__, "step": s, "best": best}
    if args.save_opt:
        obj["opt"] = opt.state_dict()
    tmp = ckpt_path + ".tmp"
    try:
        torch.save(obj, tmp)
        os.replace(tmp, ckpt_path)
    except Exception as e:
        print(f"  !! enregistrement impossible ({e}) — l'entraînement continue, ancien checkpoint conservé", flush=True)
        if os.path.exists(tmp):
            os.remove(tmp)


model.train()
t0 = time.time()
T_RUN = time.time()
for s in range(step0, steps):
    if s % 100 == 0:
        before = data.n["train"]
        data.refresh()
        if data.n["train"] != before:
            print(f"  >> corpus : {data.n['train']/1e6:.1f}M tokens train", flush=True)
    for g in opt.param_groups:
        g["lr"] = lr_at(s)
    for _ in range(args.accum):
        x, y = get_batch("train", P["batch"], P["block_size"])
        _, loss = model(x, y)
        (loss / args.accum).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)

    if s % 20 == 0:
        dt = time.time() - t0
        print(f"étape {s:6d}/{steps} · loss {loss.item():.3f} · {tok_per_step*20/max(dt,1e-9):,.0f} tok/s"
              if s > step0 else f"étape {s:6d}/{steps} · loss {loss.item():.3f}", flush=True)
        t0 = time.time()
        if args.tag:
            print(f"[{args.tag}] étape {s}/{steps} · loss {loss.item():.4f} · {time.time()-T_RUN:.0f}s", flush=True)
    if s % 250 == 0 and s > step0 or s == steps - 1:
        v = evaluate()
        print(f"  >> val loss {v:.3f} (ppl {math.exp(v):.1f})", flush=True)
        if v < best:
            best = v
            try:
                torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": s + 1, "val": v}, f"{args.out}/ckpt.best.tmp")
                os.replace(f"{args.out}/ckpt.best.tmp", f"{args.out}/ckpt.best.pt")
            except Exception as e:
                print(f"  !! meilleur modèle non enregistré ({e})", flush=True)
        save(s + 1)

print("Terminé. Checkpoint :", ckpt_path)
