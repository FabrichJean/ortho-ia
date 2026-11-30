"""Correcteur hybride : candidats générés par règles (aucune faute de recopie) + JUGE = modèle entraîné à corriger (et/ou modèle de langage)."""
import torch
import torch.nn.functional as F

from .corrector import Corrector
from .model import GPT, GPTConfig
from .paths import weights_path


class Hybrid(Corrector):
    """alpha = poids du modèle de langage seul ; beta = poids du modèle entraîné (P(correction | texte fautif))."""

    def __init__(self, alpha=1.5, beta=1.0, spell_ckpt=None, **kw):
        super().__init__(**kw)
        self.alpha, self.beta = alpha, beta
        ck = torch.load(spell_ckpt or weights_path("judge.pt"), map_location="cpu", weights_only=False)
        self.sp = GPT(GPTConfig(**ck["cfg"]))
        self.sp.load_state_dict(ck["model"])
        self.sp.to(self.dev).eval()
        self._wrong = None

    @torch.no_grad()
    def nll_sp(self, sents, bs=32):
        pre = self.tok.encode(f"Texte : {self._wrong}\nCorrection :").ids
        out = []
        for i in range(0, len(sents), bs):
            seqs, tg = [], []
            for s in sents[i:i + bs]:
                t = self.tok.encode(" " + s).ids + [self.eot]
                seqs.append((pre + t)[: self.sp.c.block_size]); tg.append(len(pre))
            L = max(len(x) for x in seqs)
            x = torch.tensor([a + [self.eot] * (L - len(a)) for a in seqs], device=self.dev)
            mask = torch.tensor([[0] * (tg[k] - 1) + [1] * (len(seqs[k]) - tg[k]) + [0] * (L - len(seqs[k])) for k in range(len(seqs))], device=self.dev, dtype=torch.float32)
            lg, _ = self.sp(x[:, :-1])
            lp = F.cross_entropy(lg.reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="none").view(len(seqs), L - 1)
            out += (lp * mask).sum(1).tolist()
        return out

    def nll(self, sents, bs=48):
        a = super().nll(sents, bs) if self.alpha else [0.0] * len(sents)
        b = self.nll_sp(sents) if self.beta else [0.0] * len(sents)
        return [self.alpha * x + self.beta * y for x, y in zip(a, b)]

    def correct(self, sentence, max_edits=6):
        self._wrong = sentence
        return super().correct(sentence, max_edits)
