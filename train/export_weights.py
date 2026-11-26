"""Exporte un checkpoint d'entraînement en poids de distribution (modèle seul, sans l'état de l'optimiseur).

    python train/export_weights.py runs/lm/ckpt.pt weights/lm.pt
    python train/export_weights.py runs/judge/ckpt.pt weights/judge.pt
"""
import sys

import torch

if len(sys.argv) != 3:
    sys.exit(__doc__)
ck = torch.load(sys.argv[1], map_location="cpu")
torch.save({"model": ck["model"], "cfg": ck["cfg"], "step": ck.get("step")}, sys.argv[2])
print(f"{sys.argv[1]} -> {sys.argv[2]} (étape {ck.get('step')})")
