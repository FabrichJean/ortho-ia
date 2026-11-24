"""Générateur de fautes d'orthographe françaises (synthétiques) : typos, accents, homophones, accords, conjugaison…

Sert à fabriquer (phrase fautive, phrase correcte) à partir de texte correct. Chaque opération ne touche qu'UN mot et ne modifie
pas les espaces (sauf l'apostrophe), pour que l'alignement mot à mot reste simple.
"""
import random
import re

ACC = str.maketrans("éèêëàâùûôîïç", "eeeeaauuoiic")
ACCENTED = "éèêëàâùûôîïç"
HOMO = [("a", "à"), ("à", "a"), ("et", "est"), ("est", "et"), ("ou", "où"), ("où", "ou"), ("ses", "ces"), ("ces", "ses"), ("son", "sont"),
        ("sont", "son"), ("on", "ont"), ("ont", "on"), ("ce", "se"), ("se", "ce"), ("la", "là"), ("mais", "mes"), ("mes", "mais"),
        ("ça", "sa"), ("sa", "ça"), ("leur", "leurs"), ("leurs", "leur"), ("quand", "quant"), ("peu", "peut"), ("peut", "peu"),
        ("sur", "sûr"), ("tout", "tous"), ("tous", "tout"), ("c'est", "s'est"), ("s'est", "c'est"), ("ni", "n'y"), ("par", "part"),
        ("as", "a"), ("es", "est"), ("ces", "ce"), ("ses", "se"), ("mes", "mais"), ("ont", "on"), ("où", "ou")]
HOMO_D = {}
for a, b in HOMO:
    HOMO_D.setdefault(a, []).append(b)


def _is_word(w):
    return len(w) >= 1 and all(ch.isalpha() for ch in w)


def _cand_positions(ws, pred):
    return [i for i, w in enumerate(ws) if pred(w)]


def op_swap(w, rng):
    if len(w) < 5 or not w.isalpha():
        return None
    k = rng.randrange(1, len(w) - 2)
    return w[:k] + w[k + 1] + w[k] + w[k + 2:]


def op_drop(w, rng):
    if len(w) < 5 or not w.isalpha():
        return None
    k = rng.randrange(1, len(w) - 1)
    return w[:k] + w[k + 1:]


def op_dup(w, rng):
    if len(w) < 4 or not w.isalpha():
        return None
    k = rng.randrange(1, len(w) - 1)
    return w[:k] + w[k] + w[k:]


def op_sub(w, rng):
    if len(w) < 5 or not w.isalpha():
        return None
    k = rng.randrange(1, len(w) - 1)
    near = {"a": "qzs", "e": "rzd", "r": "etf", "t": "ryg", "i": "uok", "o": "ipl", "n": "bhj", "s": "adw", "d": "sfe", "l": "kmo", "m": "ln", "u": "yij", "c": "xvd", "p": "ol"}
    c = near.get(w[k].lower())
    return (w[:k] + rng.choice(c) + w[k + 1:]) if c else None


def op_accent_drop(w, rng):
    return w.translate(ACC) if any(ch in ACCENTED for ch in w) else None


def op_accent_wrong(w, rng):
    idx = [i for i, ch in enumerate(w) if ch in "éèê"]
    if not idx:
        return None
    i = rng.choice(idx)
    return w[:i] + rng.choice([c for c in "éèêe" if c != w[i]]) + w[i + 1:]


def op_homo(w, rng):
    c = HOMO_D.get(w.lower())
    if not c:
        return None
    r = rng.choice(c)
    return r.capitalize() if w[:1].isupper() else r


def op_plural_drop(w, rng):
    if len(w) >= 5 and w.endswith(("s", "x")) and w.isalpha() and not w.endswith("ss"):
        return w[:-1]
    return None


def op_plural_add(w, rng):
    if len(w) >= 4 and w.isalpha() and not w.endswith(("s", "x", "z")):
        return w + "s"
    return None


def op_conj(w, rng):
    for a, b in (("er", "é"), ("é", "er"), ("ez", "é"), ("és", "er"), ("ée", "é"), ("ées", "és")):
        if w.endswith(a) and len(w) > len(a) + 2:
            return w[: -len(a)] + b
    return None


def op_double(w, rng):
    m = re.search(r"([bcdfglmnprst])\1", w)
    if m and len(w) >= 6:
        return w[: m.start()] + m.group(1) + w[m.end():]
    return None


def op_part_agree(w, rng):
    for suf in ("ées", "ée", "és"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            return w[: -len(suf)] + "é"
    return None


def op_cap(w, rng):
    return None


OPS = [("typo", op_swap, 3), ("typo", op_drop, 3), ("typo", op_dup, 2), ("typo", op_sub, 2), ("accent", op_accent_drop, 4), ("accent", op_accent_wrong, 1),
       ("homophone", op_homo, 4), ("accord", op_plural_drop, 3), ("accord", op_plural_add, 1), ("conjugaison", op_conj, 3), ("consonne", op_double, 2), ("accord", op_part_agree, 3)]


SUBJ_IRREG = {"vas": "va", "peux": "peut", "veux": "veut", "fais": "fait", "dis": "dit", "vois": "voit", "sais": "sait", "dois": "doit", "viens": "vient", "prends": "prend", "as": "a"}


def agree_break(ws, rng):
    """Casse l'accord du verbe avec son sujet : tu + verbe sans -s, ils/elles + verbe au singulier. Retourne les modifications."""
    edits = []
    for i in range(1, len(ws)):
        prev, w = ws[i - 1].lower().strip(",;"), ws[i]
        core = re.sub(r"^\W+|\W+$", "", w)
        if not core.isalpha() or rng.random() > 0.8:
            continue
        new = None
        if prev == "tu" and core in SUBJ_IRREG:
            new = SUBJ_IRREG[core]
        elif prev == "tu" and core.endswith("s") and len(core) > 3 and not core.endswith("ss") and core not in ("tous", "plus", "jamais", "vers"):
            new = core[:-1]
        elif prev in ("ils", "elles", "enfants", "amis", "voisins", "élèves", "parents", "femmes", "voisines") and core.endswith("ent") and len(core) > 4:
            new = (core[:-3] + "t") if core.endswith("aient") else core[:-2]
        if new and new != core:
            pre, post = w[: w.index(core)], w[w.index(core) + len(core):]
            ws[i] = pre + new + post
            edits.append((i, core, new, "conjugaison"))
    return edits


def apos_break(ws, rng):
    """Oublie l'apostrophe : l'eau → leau, j'ai → jai, c'est → cest."""
    edits = []
    for i, w in enumerate(ws):
        m = re.match(r"^(\W*)((?:jusqu|lorsqu|puisqu|qu|l|d|j|c|s|n|m|t))'([A-Za-zÀ-ÿ]+)(\W*)$", w, re.I)
        if m and rng.random() < 0.7:
            old = f"{m.group(2)}'{m.group(3)}"
            ws[i] = m.group(1) + m.group(2) + m.group(3) + m.group(4)
            edits.append((i, old, m.group(2) + m.group(3), "apostrophe"))
    return edits


def corrupt(sentence, rng, n=None, weights=None, mode="std", agree=0.0, apos=0.0):
    """Retourne (phrase fautive, liste des (indice, mot correct, mot fautif, type)).
    mode « unaccent » : la phrase est écrite SANS accents (cas très fréquent en vrai) + éventuellement une faute en plus."""
    ws = sentence.split(" ")
    taken, edits = set(), []
    if apos and rng.random() < apos:
        edits += apos_break(ws, rng)
        taken |= {e[0] for e in edits}
    if agree and rng.random() < agree:
        edits += agree_break(ws, rng)
        taken |= {e[0] for e in edits}
    if mode == "unaccent":
        for i, w in enumerate(ws):
            core = re.sub(r"^\W+|\W+$", "", w)
            if core and any(ch in ACCENTED for ch in core) and rng.random() < 0.85:
                new = core.translate(ACC)
                pre, post = w[: w.index(core)], w[w.index(core) + len(core):]
                ws[i] = pre + new + post
                taken.add(i)
                edits.append((i, core, new, "accent"))
        n_extra = rng.choice([0, 0, 1])
    elif mode == "multi":
        n, n_extra = rng.choice([3, 4, 5]), 0
    else:
        n, n_extra = (n or rng.choice([1, 1, 2, 2, 3])), 0
    target = (n or 0) if mode != "unaccent" else n_extra
    base = [o[2] * ((weights or {}).get(o[0], 1)) for o in OPS]
    for _ in range(target * 8):
        if len([e for e in edits if e[3] != "accent" or mode != "unaccent"]) >= target:
            break
        i = rng.randrange(len(ws))
        w = ws[i]
        core = re.sub(r"^\W+|\W+$", "", w)
        if i in taken or not core or (i > 0 and core[0].isupper()) or not core.isalpha() and core not in HOMO_D:
            continue
        kind, fn, _wt = rng.choices(OPS, weights=base)[0]
        new = fn(core, rng)
        if new is None or new == core:
            continue
        pre, post = w[: w.index(core)], w[w.index(core) + len(core):]
        ws[i] = pre + new + post
        taken.add(i)
        edits.append((i, core, new, kind))
    return " ".join(ws), edits
