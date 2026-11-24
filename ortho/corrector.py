"""Correcteur d'orthographe « canal bruité » : AUCUN entraînement. Le modèle de langage français (out/ckpt.pt) juge les corrections candidates.

Pour chaque mot suspect (inconnu du lexique, ou appartenant à un groupe d'homophones / d'accords / de conjugaisons), on génère des
corrections candidates ; on remplace le mot si la phrase devient nettement plus probable pour le modèle, après pénalité de « coût de la
faute » (une faute de frappe est plus probable qu'une réécriture). Conservateur par construction : sans gain net, on ne touche à rien.
"""
import json
import os
import re
import sys
import unicodedata

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .model import GPT, GPTConfig
from .paths import DATA, weights_path

# mots à apostrophe interne : traités comme UN bloc (sinon « aujourdh'ui » est coupé en « aujourdh » + « ui » et mal corrigé)
APO_WORDS = [(re.compile(r"(?<![A-Za-zÀ-ÿ])aujourd['’]?h?['’]?ui(?![A-Za-zÀ-ÿ])", re.I), lambda m: "aujourd'hui"),
             (re.compile(r"(?<![A-Za-zÀ-ÿ])quelqu['’]?un(e|s|es)?(?![A-Za-zÀ-ÿ])", re.I), lambda m: "quelqu'un" + (m.group(1) or "").lower())]
PIECE = re.compile(r"[A-Za-zÀ-ÿœŒ]+|[^A-Za-zÀ-ÿœŒ]+")
ALPHA = "abcdefghijklmnopqrstuvwxyzàâäçéèêëîïôöùûüÿœ"
CONF = [{"a", "à", "as"}, {"ou", "où"}, {"et", "est"}, {"son", "sont"}, {"on", "ont"}, {"ces", "ses"}, {"ce", "se"}, {"la", "là"}, {"mais", "mes"},
        {"ça", "sa"}, {"leur", "leurs"}, {"quand", "quant"}, {"peu", "peut"}, {"sur", "sûr"}, {"tout", "tous"}, {"du", "dû"}, {"c", "s"}, {"ni", "n"}]
CONF_V2 = [{"ce", "ces"}, {"se", "ses"}, {"es", "est"}, {"mes", "mais"}, {"on", "ont"}, {"a", "as"}]
CONF_D = {}
for g in CONF:
    for w in g:
        CONF_D.setdefault(w, set()).update(g - {w})
MARGIN = {"apostrophe": 0.0, "faute_valide": 2.0, "morph": 2.5, "accent_valide": 1.0, "accent": 0.0, "faute de frappe": 0.0, "homophone": 1.0, "accord": 2.0, "conjugaison": 2.0, "autre": 2.0}
COST = {"apostrophe": 0.5, "faute_valide": 2.5, "morph": 4.5, "accent_valide": 1.5, "accent": 1.0, "faute de frappe": 2.0, "homophone": 3.0, "accord": 4.0, "conjugaison": 3.5, "autre": 4.0}


def strip_acc(w):
    return "".join(ch for ch in unicodedata.normalize("NFD", w) if unicodedata.category(ch) != "Mn")


def apply_case(orig, cand):
    if len(orig) > 1 and orig.isupper():
        return cand.upper()
    if orig[:1].isupper():
        return cand[:1].upper() + cand[1:]
    return cand


class Corrector:
    def __init__(self, ckpt=None, lex_path=None, device=None, minc=3, rare=3, params=None, v2=True, load_lm=True):
        self.dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = Tokenizer.from_file(os.path.join(DATA, "tokenizer.json"))
        self.eot = self.tok.token_to_id("<|endoftext|>")
        if load_lm:  # load_lm=False : règles seules (tests, outils) — pas de modèle de langage chargé
            ck = torch.load(ckpt or weights_path("lm.pt"), map_location="cpu")
            self.m = GPT(GPTConfig(**ck["cfg"]))
            self.m.load_state_dict(ck["model"])
            self.m.to(self.dev).eval()
        with open(lex_path or os.path.join(DATA, "lexicon.json"), encoding="utf-8") as f:
            self.lex = json.load(f)
        self.minc, self.rare, self.v2 = minc, rare, v2
        self.conf = {k: set(v) for k, v in CONF_D.items()}
        if v2:
            for g in CONF_V2:
                for w in g:
                    self.conf.setdefault(w, set()).update(g - {w})
        self.margin, self.cost = dict(MARGIN), dict(COST)
        if params:
            self.margin.update(params.get("margin", {}))
            self.cost.update(params.get("cost", {}))
        self.by_strip = {}
        for w, c in self.lex.items():
            if c >= minc:
                self.by_strip.setdefault(strip_acc(w), []).append(w)

    # ---------- modèle de langage : surprise totale d'une phrase ----------
    @torch.no_grad()
    def nll(self, sents, bs=48):
        out = []
        for i in range(0, len(sents), bs):
            ids = [[self.eot] + self.tok.encode(s).ids for s in sents[i:i + bs]]
            ids = [x[: self.m.c.block_size] for x in ids]
            L = max(len(x) for x in ids)
            x = torch.tensor([a + [self.eot] * (L - len(a)) for a in ids], device=self.dev)
            mask = torch.tensor([[1] * (len(a) - 1) + [0] * (L - len(a)) for a in ids], device=self.dev, dtype=torch.float32)
            lg, _ = self.m(x[:, :-1])
            lp = F.cross_entropy(lg.reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="none").view(len(ids), L - 1)
            out += (lp * mask).sum(1).tolist()
        return out

    # ---------- mot suivant (saisie assistée) ----------
    @torch.no_grad()
    def next_words(self, text, k=3, steps=6):
        """Propose jusqu'à k suites pour `text` : le mot suivant si le texte finit par un espace, sinon le reste du mot en cours
        (choisi parmi de vrais mots du lexique qui commencent par ce qui est tapé, classés par le modèle de langage).
        Retourne (liste de {"text", "p"}, trailing)."""
        trailing = text.endswith((" ", "\n"))
        base = text.rstrip()
        if not base.strip():
            return [], trailing
        if not trailing:
            return self._complete_word(base, k), False
        ctx = [self.eot] + self.tok.encode(base).ids[-200:]
        prev = self.tok.decode(ctx[1:])
        pr = F.softmax(self.m(torch.tensor([ctx], device=self.dev))[0][0, -1].float(), dim=-1)
        top = torch.topk(pr, 40)
        first = []
        for p_, t_ in zip(top.values.tolist(), top.indices.tolist()):
            piece = self.tok.decode(ctx[1:] + [t_])[len(prev):]
            if piece and re.match(r"^ [A-Za-zÀ-ÿœŒ]" if text.endswith(" ") else r"^\s?[A-Za-zÀ-ÿœŒ]", piece):
                first.append((p_, t_))
            if len(first) == k + 3:
                break
        if not first:
            return [], True
        seqs = torch.tensor([ctx + [t] for _, t in first], device=self.dev)
        for _ in range(steps - 1):
            seqs = torch.cat([seqs, self.m(seqs)[0][:, -1].argmax(-1, keepdim=True)], 1)
        res, seen = [], {}
        for (p_, _t), row in zip(first, seqs.tolist()):
            comp = self.tok.decode(row[1:])[len(prev):]
            m = re.match(r"\s*([A-Za-zÀ-ÿœŒ]+(?:['’][A-Za-zÀ-ÿœŒ]+)?)", comp)
            if not m:
                continue
            w = m.group(1)
            if w in seen:
                res[seen[w]]["p"] += p_
            else:
                seen[w] = len(res)
                res.append({"text": w, "p": p_})
        res.sort(key=lambda r: -r["p"])
        for r in res:
            r["p"] = round(r["p"], 3)
        return res[:k], True

    @torch.no_grad()
    def _complete_word(self, base, k):
        m = re.search(r"[A-Za-zÀ-ÿœŒ]+$", base)
        if not m or len(m.group()) < 1:
            return []
        part, head = m.group(), base[: m.start()]
        low = part.lower()
        cands = sorted((w for w, c in self.lex.items() if c >= 20 and w.startswith(low) and w.isalpha()), key=lambda w: -self.lex[w])[:40]
        if not cands:
            return []
        if low not in cands and self.lex.get(low, 0) >= 20:
            cands.append(low)
        texts = [head + apply_case(part, w) for w in cands]
        sc = self.nll(texts)
        # probabilité relative parmi les candidats (le modèle de langage a le dernier mot)
        mn = min(sc)
        ws = [2.718281828 ** (mn - x) for x in sc]
        tot = sum(ws)
        ranked = sorted(zip(cands, ws), key=lambda t: -t[1])
        out = []
        for w, v in ranked:
            if w == low:
                break  # le mot tapé est déjà complet et meilleur que les suites : rien à proposer
            out.append({"text": apply_case(part, w)[len(part):], "p": round(v / tot, 3)})
            if len(out) == k:
                break
        return out

    # ---------- génération des candidats ----------
    def edits1(self, w):
        sp = [(w[:i], w[i:]) for i in range(len(w) + 1)]
        s = {a + b[1:] for a, b in sp if b} | {a + b[1] + b[0] + b[2:] for a, b in sp if len(b) > 1} | {a + c + b[1:] for a, b in sp if b for c in ALPHA} | {a + c + b for a, b in sp for c in ALPHA}
        s.discard(w)
        return s

    def cands(self, w):
        out = {}
        c = self.lex.get(w, 0)
        if c < self.rare:  # mot inconnu ou très rare : fautes de frappe et accents
            for x in self.by_strip.get(strip_acc(w), []):
                if x != w:
                    out[x] = "accent"
            if len(w) >= 3:
                for x in self.edits1(w):
                    if self.lex.get(x, 0) >= self.minc and x not in out:
                        out[x] = "faute de frappe"
        if c >= self.rare and len(w) >= 3:  # mot valide : variante accentuée de même racine (marche → marché)
            for x in self.by_strip.get(strip_acc(w), []):
                if x != w:
                    out.setdefault(x, "accent_valide")
        for x in self.conf.get(w, ()):
            out.setdefault(x, "homophone")
        if w == "ma":
            out.setdefault("m'a", "homophone"); out.setdefault("m'as", "homophone")
        if c >= self.rare and len(w) >= 3:  # mot valide : seulement accords et conjugaisons
            if w.endswith("s") and self.lex.get(w[:-1], 0) >= self.minc:
                out.setdefault(w[:-1], "accord")
            if not w.endswith(("s", "x", "z")):
                for suf in ("s", "e", "es"):
                    if self.lex.get(w + suf, 0) >= self.minc:
                        out.setdefault(w + suf, "accord")
            for a in ("er", "ez", "ées", "ée", "és", "é", "ait", "ais", "aient", "it", "i", "e"):
                if w.endswith(a) and len(w) > len(a) + 2:
                    stem = w[: -len(a)]
                    for b in ("er", "ez", "ées", "ée", "és", "é", "ait", "ais", "aient", "it", "i", "e", "es", "ent"):
                        x = stem + b
                        if b != a and self.lex.get(x, 0) >= self.minc:
                            out.setdefault(x, "conjugaison")
                    break
        if self.v2:
            if len(w) >= 3:  # apostrophe oubliée : leau → l'eau, jai → j'ai, cest → c'est, dun → d'un
                for pre in ("jusqu", "lorsqu", "puisqu", "qu", "l", "d", "j", "c", "s", "n", "m", "t"):
                    r = w[len(pre):]
                    if w.startswith(pre) and len(r) >= 1 and r[0] in "aeiouyhàâéèêîôùœ" and self.lex.get(r, 0) >= 300 and c * 30 < self.lex.get(r, 0):
                        out.setdefault(pre + "'" + r, "apostrophe")
                        break
            if self.rare <= c < 500 and len(w) >= 4:  # mot valide mais rare, à une lettre d'un mot bien plus fréquent (vielle → vieille)
                for x in self.edits1(w):
                    if self.lex.get(x, 0) >= max(self.minc, 30 * max(c, 1)):
                        out.setdefault(x, "faute_valide")
            if c >= self.rare and len(w) >= 3:  # formes fléchies absentes du lexique (fasse → fasses, acheté → achetée)
                if w.endswith("e") and not w.endswith("ee"):
                    out.setdefault(w + "s", "morph")
                if w[-1] in "éiu":
                    for suf in ("e", "s", "es"):
                        out.setdefault(w + suf, "morph")
            if c >= self.rare and len(w) >= 4:
                for a, bs in (("it", ("ie", "ies", "i", "is")), ("ie", ("it", "i")), ("ue", ("u", "us")), ("u", ("ue", "us", "ues"))):
                    if w.endswith(a):
                        for b in bs:
                            x = w[: -len(a)] + b
                            if self.lex.get(x, 0) >= self.minc:
                                out.setdefault(x, "conjugaison")
        out.pop(w, None)
        return out

    # ---------- correction d'une phrase ----------
    IRREG_TU = {"peut": "peux", "veut": "veux", "va": "vas", "a": "as", "fait": "fais", "dit": "dis", "voit": "vois", "sait": "sais", "doit": "dois", "vient": "viens", "prend": "prends"}

    SUBJ_TU = {"fasse": "fasses", "aille": "ailles", "vienne": "viennes", "prenne": "prennes", "sache": "saches", "puisse": "puisses", "veuille": "veuilles",
               "dise": "dises", "voie": "voies", "soit": "sois", "ait": "aies", "devienne": "deviennes"}
    NOT_VERB = {"même", "comme", "encore", "presque", "quelque", "autre", "votre", "notre", "cette", "telle", "toute", "tellement", "peut-être", "alors", "enfin", "parce", "puisque", "lorsque"}

    def forced(self, prev, w):
        """Règles à haute confiance appliquées sans passer par le juge : « tu » + verbe sans -s, « ils/elles » + verbe au singulier."""
        if w in self.NOT_VERB:
            return None
        if prev == "tu":
            if w in self.IRREG_TU:
                return self.IRREG_TU[w]
            if w in self.SUBJ_TU:
                return self.SUBJ_TU[w]
            if len(w) >= 4 and w.endswith("e") and not w.endswith("es") and self.lex.get(w + "s", 0) >= 3 and self.lex.get(w, 0) >= 3:
                return w + "s"
        elif prev in ("ils", "elles") and len(w) >= 5 and w.endswith("e") and self.lex.get(w + "nt", 0) >= 3:
            return w + "nt"
        return None

    def ctx_cands(self, prev, w):
        """Accord du verbe avec le sujet qui précède (tu → -s, ils/elles → -nt). Le juge décide ensuite."""
        out = {}
        if len(w) < 2:
            return out
        if prev == "tu":
            if w in self.IRREG_TU:
                out[self.IRREG_TU[w]] = "conjugaison"
            elif w.endswith("e") and not w.endswith("es"):
                out[w + "s"] = "conjugaison"
            elif w.endswith("t") and len(w) > 3:
                out[w[:-1] + "s"] = "conjugaison"
        elif prev in ("ils", "elles") and w.endswith("e") and len(w) > 3:
            out[w + "nt"] = "conjugaison"
        return out

    def correct(self, sentence, max_edits=6):
        apo = {}
        if self.v2:
            spans = sorted((m.start(), m.end(), fn(m)) for rx, fn in APO_WORDS for m in rx.finditer(sentence))
            pieces, pos = [], 0
            for a, b, canon in spans:
                if a < pos:
                    continue
                pieces += PIECE.findall(sentence[pos:a])
                pieces.append(sentence[a:b])
                apo[len(pieces) - 1] = canon
                pos = b
            pieces += PIECE.findall(sentence[pos:])
        else:
            pieces = PIECE.findall(sentence)
        orig = list(pieces)
        word_idx = [i for i, p in enumerate(pieces) if p[0].isalpha()]
        first = word_idx[0] if word_idx else -1
        protected = set()
        for i in word_idx:
            p = pieces[i]
            prev = pieces[i - 1] if i > 0 else ""
            sentence_start = i == first or bool(re.search(r"[.!?:]\s*$", prev))
            if p[0].isupper() and not sentence_start and not p.isupper() and len(p) > 1:
                protected.add(i)  # nom propre
        changes, done = [], set()
        for i, canon in apo.items():
            protected.add(i)
            new = apply_case(pieces[i], canon)
            if new != pieces[i]:
                changes.append({"from": pieces[i], "to": new, "reason": "faute de frappe", "gain": 10.0, "idx": i})
                pieces[i] = new
        if self.v2:
            for k, i in enumerate(word_idx):
                if k == 0 or i in protected or word_idx[k - 1] != i - 2 or not pieces[i - 1].isspace():
                    continue
                x = self.forced(pieces[word_idx[k - 1]].lower(), pieces[i].lower())
                if x:
                    new = apply_case(pieces[i], x)
                    changes.append({"from": pieces[i], "to": new, "reason": "conjugaison", "gain": 10.0, "idx": i})
                    pieces[i] = new
                    done.add(i)
        cur = self.nll(["".join(pieces)])[0]
        for _ in range(max_edits):
            batch, meta = [], []
            for i in word_idx:
                if i in protected or i in done:
                    continue
                p = pieces[i]
                cs = dict(self.cands(p.lower()))
                if self.v2:
                    k = word_idx.index(i)
                    for x, reason in self.ctx_cands(pieces[word_idx[k - 1]].lower() if k else "", p.lower()).items():
                        cs.setdefault(x, reason)
                for x, reason in cs.items():
                    new = apply_case(p, x)
                    batch.append("".join(pieces[:i]) + new + "".join(pieces[i + 1:]))
                    meta.append((i, p, new, reason))
            if not batch:
                break
            sc = self.nll(batch)
            best, gain = None, 0.0
            for (i, p, new, reason), s in zip(meta, sc):
                g = cur - (s + self.cost[reason] + self.margin[reason])
                if reason == "apostrophe" and len(word_idx) == 1:
                    g = max(g, 0.01) if s <= cur + 3 else g
                if g > gain:
                    best, gain = (i, p, new, reason, s), g
            if best is None:
                break
            i, p, new, reason, s = best
            pieces[i] = new
            done.add(i)
            changes.append({"from": p, "to": new, "reason": reason, "gain": round(gain, 1), "idx": i})
            cur = s
        self.last_pieces = (orig, list(pieces))
        return "".join(pieces), changes
