"""Préparation INCRÉMENTALE : tokenizer BPE (appris une fois) + encodage de chaque part.

Entrée  : data/text/part_NNNN.jsonl   (produit par fetch_data.py)
Sortie  : ortho/data/tokenizer.json (seulement s'il n'existe pas), data/vocab_size.txt,
          data/tok/train_NNNN.bin et val_NNNN.bin (uint16)

Usage : python prepare.py [--watch] [--vocab 8192] [--tok-parts 20]
"""
import argparse
import glob
import json
import os
import time

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

DATA = "data"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
TOKENIZER = "ortho/data/tokenizer.json"  # le tokenizer livré est réutilisé tel quel (les poids en dépendent)
EOT = "<|endoftext|>"


def read_part(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def part_id(path):
    return os.path.basename(path).split("_")[1].split(".")[0]


def train_tokenizer(parts, vocab):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab, special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    def it():
        for p in parts:
            yield from read_part(p)

    print(f"Entraînement du tokenizer sur {len(parts)} parts...", flush=True)
    tok.train_from_iterator(it(), trainer=trainer)
    tok.save(TOKENIZER)
    open(f"{DATA}/vocab_size.txt", "w").write(str(tok.get_vocab_size()))
    print(f"Vocabulaire : {tok.get_vocab_size()} tokens", flush=True)
    return tok


def encode_part(tok, path):
    pid = part_id(path)
    eot = tok.token_to_id(EOT)
    texts = read_part(path)
    tr, va = [], []
    for i in range(0, len(texts), 2000):
        encs = tok.encode_batch(texts[i:i + 2000])
        for j, e in enumerate(encs):
            (va if (i + j) % 100 == 0 else tr).append(np.array(e.ids + [eot], dtype=np.uint16))
    os.makedirs(f"{DATA}/tok", exist_ok=True)
    # écriture atomique (train.py ne doit jamais lire un fichier à moitié écrit)
    for name, arrs in (("val", va), ("train", tr)):
        tmp = f"{DATA}/tok/.{name}_{pid}.tmp"
        np.concatenate(arrs).tofile(tmp)
        os.replace(tmp, f"{DATA}/tok/{name}_{pid}.bin")
    return sum(len(a) for a in tr) + sum(len(a) for a in va)


def run_once(vocab, tok_parts):
    parts = sorted(glob.glob(f"{DATA}/text/part_*.jsonl"))
    if not parts:
        return 0, 0
    if os.path.exists(TOKENIZER):
        tok = Tokenizer.from_file(TOKENIZER)
    else:
        tok = train_tokenizer(parts[:tok_parts], vocab)
    n_new, n_tok = 0, 0
    for p in parts:
        if os.path.exists(f"{DATA}/tok/train_{part_id(p)}.bin"):
            continue
        n_tok += encode_part(tok, p)
        n_new += 1
        print(f"part {part_id(p)} encodée", flush=True)
    return n_new, n_tok


def totals():
    tr = sum(os.path.getsize(f) for f in glob.glob(f"{DATA}/tok/train_*.bin")) // 2
    va = sum(os.path.getsize(f) for f in glob.glob(f"{DATA}/tok/val_*.bin")) // 2
    return tr, va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--tok-parts", type=int, default=20)
    ap.add_argument("--total-parts", type=int, default=151)
    args = ap.parse_args()
    while True:
        n, _ = run_once(args.vocab, args.tok_parts)
        tr, va = totals()
        done = len(glob.glob(f"{DATA}/tok/train_*.bin"))
        print(f"+{n} parts · {done}/{args.total_parts} encodées · {tr/1e6:.1f}M tokens train, {va/1e6:.2f}M val", flush=True)
        if not args.watch or done >= args.total_parts:
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
