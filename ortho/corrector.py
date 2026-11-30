"""Correcteur d'orthographe « canal bruité » : AUCUN entraînement. Le modèle de langage français (out/ckpt.pt) juge les corrections candidates.

Pour chaque mot suspect (inconnu du lexique, ou appartenant à un groupe d'homophones / d'accords / de conjugaisons), on génère des
corrections candidates ; on remplace le mot si la phrase devient nettement plus probable pour le modèle, après pénalité de « coût de la
faute » (une faute de frappe est plus probable qu'une réécriture). Conservateur par construction : sans gain net, on ne touche à rien.
"""
import json
import math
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
def _canon_aujourd(m):
    t = m.group(0)
    return t if t.lower() in ("aujourd'hui", "aujourd\u2019hui") else "aujourd'hui"
def _canon_quelqu(m):
    t = m.group(0)
    base = t.lower()
    if base in ("quelqu'un", "quelqu\u2019un") and not m.group(1):
        return t
    return "quelqu'un" + (m.group(1) or "").lower()
APO_WORDS = [(re.compile(r"(?<![A-Za-zÀ-ÿ])aujourd['’]?h?['’]?ui(?![A-Za-zÀ-ÿ])", re.I), _canon_aujourd),
             (re.compile(r"(?<![A-Za-zÀ-ÿ])quelqu['’]?un(e|s|es)?(?![A-Za-zÀ-ÿ])", re.I), _canon_quelqu)]

# élisions deux mots : si il → s'il, je aime → j'aime, que on → qu'on… (sauf h aspiré, trop incertain)
_ELIDE_VOWELS = "aeiouyàâäéèêëîïôöùûüœ"
ELISION = []
for _pre, _ap in (("je", "j"), ("me", "m"), ("te", "t"), ("se", "s"), ("le", "l"), ("la", "l"), ("de", "d"), ("ne", "n"), ("que", "qu")):
    # case-sensitive : « le Onze », « de El-Rukns » (noms propres/titres) ne s'élident pas
    ELISION.append((re.compile(rf"(?<![A-Za-zÀ-ÿœŒ]){_pre}\s+([{_ELIDE_VOWELS}][A-Za-zÀ-ÿœŒ'’]*)"),
                    (lambda m, ap=_ap: ap + "'" + m.group(1))))
for _w in ("il", "ils"):
    ELISION.append((re.compile(rf"(?<![A-Za-zÀ-ÿœŒ])si\s+{_w}(?![A-Za-zÀ-ÿœŒ])"), (lambda m, w=_w: "s'" + w)))
APO_SPANS = [(rx, fn, "apostrophe") for rx, fn in APO_WORDS] + [(rx, fn, "élision") for rx, fn in ELISION]

# petits mots sautés entre le sujet et le verbe (négations, pronoms, adverbes)
FUNC_SKIP = {"ne", "n", "pas", "point", "plus", "jamais", "guère", "rien",
             "me", "te", "se", "le", "la", "les", "lui", "leur", "nous", "vous",
             "bien", "vraiment", "déjà", "toujours", "souvent", "parfois", "encore", "même",
             "enfin", "alors", "donc", "aussi", "surtout", "peut-être", "tres", "très"}
ADVERBS = {"très", "tres", "bien", "vraiment", "assez", "trop", "plutôt", "fort", "si", "tout"}
PLURAL_COPULA = {"sont", "sommes", "êtes", "étaient", "étiez", "seront", "seriez", "seraient", "soient", "furent"}
PLURAL_DET = {"les", "des", "ces", "mes", "tes", "ses", "nos", "vos", "leurs", "plusieurs", "quelques", "certains", "divers", "différents", "aux"}
NOT_ADJ = {"une", "un", "ce", "cette", "mon", "ma", "son", "sa", "notre", "votre", "leur", "leurs", "chaque", "aucune", "aucun", "telle", "tel", "quelque", "même", "autre",
           "ensemble", "contre", "comme", "quatre", "onze", "douze", "treize", "quatorze", "quinze", "seize", "chacun", "chacune", "trente", "quarante", "cinquante"}
# adjectifs de couleur / emprunts invariables au pluriel (à ne jamais mettre au pluriel)
INVARIABLE = {"orange", "marron", "rose", "mauve", "cerise", "olive", "turquoise", "ivoire", "fuchsia", "taupe", "saumon", "abricot",
              "crème", "bordeaux", "indigo", "kaki", "auburn", "pourpre", "azur", "acajou", "bistre", "champagne", "corail", "garance",
              "grenat", "havane", "lilas", "mastic", "prune", "émeraude", "rubis", "saphir", "ébène", "vanille", "chocolat", "caramel",
              "moutarde", "pêche", "framboise", "fraise", "citron", "lavande", "menthe", "pervenche", "pistache", "sable", "sépia"}
# noms invariables au singulier (même forme au pluriel) : à ne jamais « désaccorder » (le temps, le mois, le fonds…)
INV_NOUNS = {"temps", "mois", "bois", "poids", "pois", "fois", "corps", "bras", "dos", "jus", "sens", "fils",
             "os", "bas", "pas", "tas", "cas", "tapis", "colis", "avis", "devis", "logis", "paradis", "souris",
             "brebis", "vis", "tournevis", "semis", "gâchis", "cassis", "fouillis", "taillis", "marais", "relais",
             "ananas", "héros", "velours", "cours", "concours", "parcours", "recours", "secours", "remords", "palais",
             "progrès", "congrès", "accès", "excès", "succès", "décès", "processus", "consensus", "abus", "mets",
             "frais", "fonds", "gens", "patois", "puits", "repas", "matelas", "amas", "embarras", "tracas", "harnais",
             "engrais", "compas", "dessous", "dessus", "repos", "propos", "pays", "taux", "tétras", "lynx",
             "plus", "moins", "tous", "vers", "sous", "creux", "doux", "roux", "faux", "paix", "choix",
             "noix", "voix", "croix", "prix", "poix", "toux", "époux", "campus", "masters", "master"}
# déterminants singuliers (accord déterminant-nom : la cathédrale, un examen, son film)
SING_DET = {"le", "la", "l", "un", "une", "du", "ce", "cet", "cette", "mon", "ma", "ton", "ta", "son", "sa",
            "notre", "votre", "leur", "au", "chaque", "aucun", "aucune"}
# numéraux et quantifieurs pluriels (huit spécialités, plusieurs films)
NUM_PLURAL = {"deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze", "treize",
              "quatorze", "quinze", "seize", "vingt", "trente", "quarante", "cinquante", "soixante", "cent", "mille",
              "milliers", "millions", "milliards"}
# auxiliaires et participes : contexte « être/avoir + participe passé »
ETRE_AUX = {"suis", "es", "est", "sommes", "êtes", "sont", "étais", "était", "étions", "étiez", "étaient", "serai", "seras", "sera",
            "serons", "serez", "seront", "serais", "serait", "serions", "seriez", "seraient", "sois", "soit", "soyons", "soyez", "soient",
            "fus", "fut", "fûmes", "fûtes", "furent", "été"}
AVOIR_AUX = {"ai", "as", "a", "avons", "avez", "ont", "avais", "avait", "avions", "aviez", "avaient", "aurai", "auras", "aura",
             "aurons", "aurez", "auront", "aurais", "aurait", "aurions", "auriez", "auraient", "aie", "aies", "ait", "ayons", "ayez", "aient", "eu"}
PRONOUNS = {"je", "j", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles", "qui", "l", "t", "s", "m"}
# pronoms réfléchis (y compris formes élidées s', m', t') : « il s'expatrie » est un présent, pas un participe
REFLEXIVE = {"se", "me", "te", "nous", "vous", "s", "m", "t"}
# quantifieurs singuliers dont le complément pluriel ne doit pas entraîner un accord au pluriel (chacun de ces X)
SING_QUANT = {"chacun", "chacune", "aucun", "aucune", "nul", "nulle"}
# prépositions/conjonctions fréquentes : jamais à accorder après une copule (« sont par hasard », « sont pendant… »)
FUNC_WORDS = {"par", "pour", "sur", "sous", "avec", "sans", "dans", "vers", "chez", "contre", "entre",
              "avant", "après", "depuis", "pendant", "selon", "malgré", "malgre", "durant", "hormis", "outre",
              "via", "et", "ou", "mais", "donc", "or", "ni", "car", "que", "quand", "comme", "si",
              "lorsque", "puisque", "parce", "parmi", "dès", "des", "jusque",
              "loin", "tard", "tôt", "tot", "debout", "souvent", "peu", "beaucoup", "trop", "bien", "hier", "demain",
              "devant", "derrière", "derriere", "dedans", "dehors", "dessus", "dessous", "partout", "ailleurs"}
DET_FEM = {"la", "une", "cette", "ma", "ta", "sa", "notre", "votre"}
DET_MASC = {"le", "un", "ce", "mon", "ton", "son", "du", "au"}
SUBJ_PRON = {"je", "j", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles", "qui", "ce", "ça", "cela"}
DET_ALL = DET_FEM | DET_MASC | {"les", "des", "ces", "mes", "tes", "ses", "nos", "vos", "leurs", "plusieurs", "quelques",
             "l'", "d'", "n'", "m'", "t'", "s'", "j'", "qu'", "c'", "jusqu'", "lorsqu'", "puisqu'",
             "l", "d", "n", "m", "t", "s", "j", "qu", "c"}
# verbes au singulier qui suivent le groupe nominal : « Leurs format est adapté » → leur (pas formats)
SING_VERB = {"est", "a", "était", "etait", "va", "reste", "demeure", "semble", "parait", "paraît", "fait",
             "possède", "possede", "permet", "représente", "represente", "devient", "reste"}
# mots qui ne sont jamais des noms : à ne jamais mettre au pluriel par une règle contextuelle
NON_NOUN = (FUNC_WORDS | FUNC_SKIP | ADVERBS | NOT_ADJ | DET_ALL | SUBJ_PRON | PRONOUNS | REFLEXIVE
            | {"et", "ou", "mais", "donc", "car", "ni", "or", "que", "qui", "dont", "où", "à", "a", "as", "au", "aux",
               "un", "une", "des", "du", "en", "y", "de", "ne", "pas", "se", "est", "sont", "ont", "fait", "être", "été",
               "oui", "non", "lui", "leur", "leurs", "nous", "vous", "je", "tu", "il", "elle", "ils", "elles", "on", "ce",
               "cela", "ça", "celui", "celle", "ceux", "celles"})
# unités de mesure abréviées : ne jamais mettre au pluriel (« 50 km », « 2 cm »)
UNITS = {"km", "cm", "mm", "dm", "m", "g", "kg", "mg", "l", "ml", "cl", "dl", "hl", "ha", "min", "h", "s", "t", "km²", "km2", "m²", "m2", "cm²", "cm2"}
# mots rares valides absents du lexique (domaine de la coiffure) : ne jamais « corriger » vers un homophone fréquent
RARE_KEEP = {"cranter", "cranteur", "crantage", "cranté", "crantée", "crantés", "crantées", "crantant", "lisseur", "lisseurs"}
# corrections forcées pour des mots hors lexique (emprunt italien : frisotti → frisottis)
RARE_FIX = {"frisotti": "frisottis"}
# participes passés après l'auxiliaire être : « était casse » → cassé (formes nues en -e)
PP_E = {"casse": "cassé", "tombe": "tombé", "passe": "passé", "reste": "resté", "arrive": "arrivé", "monte": "monté"}
# orthographes rectifiées de 1990 : formes valides qu'il ne faut pas « corriger » vers l'orthographe traditionnelle
# (reconnaitre ≠ reconnaître, maitre ≠ maître…). Un correcteur conservateur accepte les deux.
REFORMED = {"connaitre", "reconnaitre", "paraitre", "apparaitre", "disparaitre", "comparaitre", "naitre", "renaitre",
            "entrainer", "entrainement", "entraine", "entraineur", "maitre", "maitresse", "maitriser", "maitrise",
            "traitre", "croute", "gout", "cout", "ile", "aout", "bruler", "couter", "diner", "abime",
            "boite", "chaine", "fraiche", "huitre", "croitre", "accroitre", "decroitre", "murin", "murer"}
PIECE = re.compile(r"[A-Za-zÀ-ÿœŒ]+|[^A-Za-zÀ-ÿœŒ]+")
ALPHA = "abcdefghijklmnopqrstuvwxyzàâäçéèêëîïôöùûüÿœ"
CONF = [{"a", "à", "as"}, {"ou", "où"}, {"et", "est"}, {"son", "sont"}, {"on", "ont"}, {"ces", "ses"}, {"ce", "se"}, {"la", "là"}, {"mais", "mes"},
        {"ça", "sa"}, {"leur", "leurs"}, {"quand", "quant"}, {"peu", "peut"}, {"sur", "sûr"}, {"tout", "tous"}, {"du", "dû"}, {"c", "s"}, {"ni", "n"}]
CONF_V2 = [{"ce", "ces"}, {"se", "ses"}, {"es", "est"}, {"mes", "mais"}, {"on", "ont"}, {"a", "as"}]
CONF_D = {}
for g in CONF:
    for w in g:
        CONF_D.setdefault(w, set()).update(g - {w})
MARGIN = {"apostrophe": 0.0, "faute_valide": 2.0, "morph": 2.5, "accent_valide": 0.5, "accent": 0.0, "faute de frappe": 0.0, "homophone": 1.0, "accord": 2.0, "conjugaison": 2.0, "autre": 2.0}
COST = {"apostrophe": 0.5, "faute_valide": 2.5, "morph": 4.5, "accent_valide": 1.5, "accent": 1.0, "faute de frappe": 2.0, "homophone": 3.0, "accord": 4.0, "conjugaison": 3.5, "autre": 4.0}
RARE_SPELL = 10   # mots dont le lexique < 10 : le LM ne les connaît pas, on se fie au juge d'orthographe
SP_SLACK = 1.5    # le juge d'orthographe doit préférer la correction d'au moins 1,5 nat au texte d'origine
FREQ_K = 0.5      # bonus de fréquence (nats) pour départager des fautes de frappe sur mot inconnu


def strip_acc(w):
    return "".join(ch for ch in unicodedata.normalize("NFD", w) if unicodedata.category(ch) != "Mn")


# les formes fléchies (maitrisé, brulé, maitrisée…) ont la même racine non accentuée : on les protège aussi
REFORMED_STRIP = {strip_acc(r) for r in REFORMED}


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
            ck = torch.load(ckpt or weights_path("lm.pt"), map_location="cpu", weights_only=False)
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
                # suppressions (lettre en trop) : ne supprimer une lettre isolée que si elle est
                # doublée (éditioon → édition, rapiide → rapide) ou si la correction est fréquente
                # (conscricteur → constricteur serait une sur-correction d'un mot rare valide)
                for i in range(len(w)):
                    x = w[:i] + w[i + 1:]
                    xc = self.lex.get(x, 0)
                    if xc < self.minc or x in out:
                        continue
                    doubled = (i > 0 and w[i] == w[i - 1]) or (i + 1 < len(w) and w[i] == w[i + 1])
                    if doubled or xc >= 300:
                        out[x] = "faute de frappe"
                # insertions (lettre oubliée) : plaues → plaques, come → comme
                for i in range(len(w) + 1):
                    for ch in ALPHA:
                        x = w[:i] + ch + w[i:]
                        if self.lex.get(x, 0) >= self.minc and x not in out:
                            out[x] = "faute de frappe"
                # transpositions (lettres voisines inversées) : très fiables (bnones → bonnes)
                for i in range(len(w) - 1):
                    x = w[:i] + w[i + 1] + w[i] + w[i + 2:]
                    if self.lex.get(x, 0) >= self.minc and x not in out:
                        out[x] = "faute de frappe"
                # substitutions (une lettre remplacée) : risquées (cranter → chanter serait faux,
                # démoratisation → démoralisation aussi) : exiger une fréquence nette et préférer
                # une insertion/suppression plus fréquente si elle existe.
                ins_best = max((self.lex.get(x, 0) for x in out if len(x) != len(w)), default=0)
                for i in range(len(w)):
                    for ch in ALPHA:
                        x = w[:i] + ch + w[i + 1:]
                        xc = self.lex.get(x, 0)
                        if x == w or xc < 300 or x in out:
                            continue
                        if ins_best > xc:
                            continue  # une lettre oubliée/en trop est plus plausible qu'une substitution
                        out[x] = "faute de frappe"
            # infinitif écrit avec un é final (« premié → premier », « quartié → quartier »)
            if len(w) >= 4 and w.endswith("é") and self.lex.get(w[:-1] + "er", 0) >= self.minc:
                out.setdefault(w[:-1] + "er", "conjugaison")
        if c >= self.rare and len(w) >= 3:  # mot valide : variante accentuée de même racine (marche → marché)
            if strip_acc(w) in REFORMED_STRIP:
                pass  # orthographe rectifiée valide : ne pas proposer la forme traditionnelle
            else:
                for x in self.by_strip.get(strip_acc(w), []):
                    if x == w:
                        continue
                    # la variante accentuée doit au moins être aussi fréquente que la forme
                    # non accentuée (estime → estimé serait faux, marché → marche non)
                    if self.lex.get(x, 0) < c:
                        continue
                    trema = any(t in x for t in ("ë", "ï", "ü", "ÿ"))
                    # mots de 3 lettres : n'accepter que si la variante domine énormément
                    # (été ≫ ete : oui ; épi ≪ epi : non). Tréma : dominance nette (noëls ≫ noels, pas raïon).
                    need = 100 * max(c, 1) if len(w) == 3 else (15 * max(c, 1) if trema else 0)
                    if self.lex.get(x, 0) < need:
                        continue
                    out.setdefault(x, "accent_valide")
        for x in self.conf.get(w, ()):
            if w == "où" and x == "ou":
                continue  # « où » → « ou » exige le contexte (quatre où cinq) : trop risqué
            out.setdefault(x, "homophone")
        if w == "ma":
            out.setdefault("m'a", "homophone"); out.setdefault("m'as", "homophone")
        if c >= self.rare and len(w) >= 3:  # mot valide : seulement accords et conjugaisons
            if w.endswith("s") and self.lex.get(w[:-1], 0) >= self.minc:
                out.setdefault(w[:-1], "accord")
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
            if self.rare <= c and len(w) >= 4:  # mot valide mais (bien) plus rare que sa correction
                # suppression d'une lettre doublée : fillière → filière, annéee → année (très fiable)
                for i in range(len(w)):
                    x = w[:i] + w[i + 1:]
                    doubled = (i > 0 and w[i] == w[i - 1]) or (i + 1 < len(w) and w[i] == w[i + 1])
                    if doubled and self.lex.get(x, 0) >= max(self.minc, 3 * max(c, 1)):
                        out.setdefault(x, "faute_valide")
                # insertion/suppression (lettre oubliée/en trop) : come → comme, vieille → vieille
                for x in self.edits1(w):
                    if abs(len(x) - len(w)) == 1 and self.lex.get(x, 0) >= max(self.minc, 30 * max(c, 1)):
                        out.setdefault(x, "faute_valide")
                # transposition (lettres voisines inversées) : fiable, seuil modéré (treme → terme, toris → trois)
                for i in range(len(w) - 1):
                    x = w[:i] + w[i + 1] + w[i] + w[i + 2:]
                    if self.lex.get(x, 0) >= max(300, 10 * max(c, 1)):
                        out.setdefault(x, "faute_valide")
                # substitution (même longueur) : uniquement si la correction domine
                # énormément (congre → contre ; pas étalement → également)
                for i in range(len(w)):
                    for ch in ALPHA:
                        x = w[:i] + ch + w[i + 1:]
                        if x != w and self.lex.get(x, 0) >= max(5000, 1000 * max(c, 1)):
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
    IRREG_TU = {"peut": "peux", "peu": "peux", "veut": "veux", "va": "vas", "a": "as", "fait": "fais", "dit": "dis", "voit": "vois",
                "sait": "sais", "doit": "dois", "vient": "viens", "prend": "prends", "comprend": "comprends", "apprend": "apprends",
                "reprend": "reprends", "surprend": "surprends", "répond": "réponds", "attend": "attends", "entend": "entends",
                "vend": "vends", "perd": "perds", "mord": "mords", "fond": "fonds", "coud": "couds", "rend": "rends", "tend": "tends",
                "défend": "défends", "descend": "descends", "met": "mets", "part": "pars", "sort": "sors", "dort": "dors",
                "sert": "sers", "sent": "sens", "ment": "mens", "rit": "ris", "vit": "vis", "suit": "suis", "croit": "crois",
                "boit": "bois", "lit": "lis", "écrit": "écris", "connaît": "connais", "connait": "connais", "paraît": "parais",
                "parait": "parais", "plaît": "plais", "plait": "plais", "naît": "nais", "nait": "nais", "bat": "bats",
                "vainc": "vaincs", "convainc": "convaincs"}

    IRREG_JE = dict(IRREG_TU)
    IRREG_JE.update({"va": "vais", "a": "ai", "est": "suis", "es": "suis"})

    SUBJ_TU = {"fasse": "fasses", "aille": "ailles", "vienne": "viennes", "prenne": "prennes", "sache": "saches", "puisse": "puisses",
               "veuille": "veuilles", "dise": "dises", "voie": "voies", "soit": "sois", "ait": "aies", "devienne": "deviennes",
               "apprenne": "apprennes", "apprene": "apprennes", "comprenne": "comprennes", "comprene": "comprennes",
               "tienne": "tiennes", "retienne": "retiennes", "revienne": "reviennes", "souvienne": "souviennes",
               "croie": "croies", "boive": "boives", "reçoive": "reçoives", "écrive": "écrives", "lise": "lises",
               "mette": "mettes", "sorte": "sortes", "parte": "partes", "dorme": "dormes", "serve": "serves",
               "sente": "sentes", "meure": "meures", "conduise": "conduises", "vive": "vives", "finisse": "finisses",
               "réussisse": "réussisses", "réponde": "répondes", "attende": "attendes", "entende": "entendes"}
    NOT_VERB = {"même", "comme", "encore", "presque", "quelque", "autre", "votre", "notre", "cette", "telle", "toute", "tellement",
                "peut-être", "alors", "enfin", "parce", "puisque", "lorsque"}

    def _subject(self, pieces, word_idx, k, max_dist=3):
        """Remonte depuis word_idx[k] (exclus) pour trouver le sujet, en sautant les petits mots
        (négation, pronoms, adverbes) séparés par un espace. Renvoie (sujet, index) ou (None, -1)."""
        j = k - 1
        while j >= 0 and (k - j) <= max_dist:
            i = word_idx[j]
            if i + 1 >= len(pieces) or not pieces[i + 1].isspace():
                return None, -1
            w = pieces[i].lower()
            if w in FUNC_SKIP:
                j -= 1
                continue
            return w, j
        return None, -1

    def _plural_noun(self, pieces, word_idx, sj):
        """True si word_idx[sj] est un nom au pluriel (se termine par s/x/z et est précédé d'un déterminant pluriel)."""
        w = pieces[word_idx[sj]].lower()
        if not w.endswith(("s", "x", "z")) or len(w) < 3:
            return False
        d = sj - 1
        if d < 0:
            return False
        i = word_idx[d]
        if i + 1 >= len(pieces) or not pieces[i + 1].isspace():
            return False
        return pieces[i].lower() in PLURAL_DET

    def _sing_quant(self, pieces, word_idx, sj):
        """True si le nom pluriel word_idx[sj] est le complément d'un quantifieur singulier
        (« chacun de ces X », « aucun de ces X ») : l'accord du verbe suit alors le quantifieur, pas le nom."""
        if sj < 3:
            return False
        if pieces[word_idx[sj - 2]].lower() != "de":
            return False
        return pieces[word_idx[sj - 3]].lower() in SING_QUANT

    def _obj_pronoun(self, pieces, word_idx, det_pos):
        """True si le mot en det_pos est un pronom objet direct (« je les aime », « je la vois ») plutôt qu'un déterminant."""
        if det_pos < 1:
            return False
        prev = pieces[word_idx[det_pos - 1]].lower()
        return prev in PRONOUNS or prev in ("ne", "n")

    def _plural_form(self, w):
        """Forme plurielle la plus vraisemblable du nom w (plaque → plaques, cheveu → cheveux). None si incertaine."""
        if self.lex.get(w + "s", 0) >= self.minc:
            return w + "s"
        if w.endswith(("eu", "eau")) and self.lex.get(w + "x", 0) >= self.minc:
            return w + "x"
        return None

    def _det_agree(self, pieces, word_idx, k):
        """Accord déterminant-nom à haute confiance : « les plaque » → plaques, « la cathédrales » → cathédrale,
        « huit spécialité » → spécialités, « nombre de membre » → membres. Le pronom objet (« je les aime »)
        n'est jamais un déterminant."""
        w = pieces[word_idx[k]].lower()
        if len(w) < 3 or w in INVARIABLE or w in INV_NOUNS:
            return None
        if pieces[word_idx[k]].isupper():
            return None  # sigle/nom propre (FAES, USA…) : ne jamais désaccorder
        if word_idx[k] + 1 < len(pieces) and pieces[word_idx[k] + 1] in ("-", "‐"):
            return None  # préfixe de mot composé (« contre-coups »)
        if k < 1:
            return None
        di = word_idx[k - 1]
        if di + 1 >= len(pieces) or not pieces[di + 1].isspace():
            return None
        det = pieces[di].lower()
        # « leurs » devant un nom peut être « leur » (possessif singulier) quand un verbe
        # singulier suit (« Leurs format est adapté ») : on ne pluralise pas, le juge
        # choisira entre « leur format » et « leurs formats ».
        if det == "leurs" and k + 1 < len(word_idx) and pieces[word_idx[k + 1]].lower() in SING_VERB:
            return None
        # pluriel : déterminant/numéral pluriel + nom singulier → pluriel
        if det in PLURAL_DET or det in NUM_PLURAL:
            if w in NUM_PLURAL:
                return None  # « des neuf sièges » : le numéral n'est pas le nom
            if det == "les" and self._obj_pronoun(pieces, word_idx, k - 1):
                return None
            # « de/pour/sans les équipé » : les = pronom COD, équipé → équiper (infinitif)
            if det == "les" and w.endswith("é") and k >= 2:
                p2 = pieces[word_idx[k - 2]].lower()
                if p2 in ("de", "pour", "sans", "à", "par", "avec", "sur", "dans", "en"):
                    return None
            if w.endswith(("s", "x", "z")):
                return None
            pl = self._plural_form(w)
            if pl and self.lex.get(pl, 0) >= 30:
                return pl
            return None
        # « nombre de / quantité de + nom » → pluriel
        if det == "de" and k >= 2 and pieces[word_idx[k - 2]].lower() in ("nombre", "quantité", "quantite"):
            if not w.endswith(("s", "x", "z")):
                pl = self._plural_form(w)
                if pl and self.lex.get(pl, 0) >= 30:
                    return pl
            return None
        # singulier : déterminant singulier + nom pluriel → singulier
        if det in SING_DET:
            if det in ("le", "la", "l") and self._obj_pronoun(pieces, word_idx, k - 1):
                return None
            # « son » est souvent « sont » (homophone) après un sujet pluriel ou une coordination :
            # « ils son partis », « Mon père et ma mère son partis » → sont, pas « son parti »
            if det == "son" and k >= 2:
                p2 = pieces[word_idx[k - 2]].lower()
                if p2 in ("ils", "elles", "nous", "vous") or p2.endswith(("s", "x", "z")):
                    return None
                for back in range(3, 6):  # « A et B son… » : le « et » est 2 à 4 mots avant « son »
                    j = k - back
                    if j >= 1 and pieces[word_idx[j]].lower() == "et":
                        return None
            if w.endswith(("s", "x")) and len(w) >= 4 and self.lex.get(w, 0) >= self.rare:
                sing = w[:-1]
                if self.lex.get(sing, 0) >= 3:
                    return sing
        return None

    def forced(self, prev, w):
        """Règles à haute confiance appliquées sans passer par le juge : « tu » + verbe sans -s, « ils/elles » + verbe au singulier, « je » + forme de 3e personne."""
        if w in self.NOT_VERB:
            return None
        if prev == "tu":
            if w in self.IRREG_TU:
                return self.IRREG_TU[w]
            if w in self.SUBJ_TU:
                return self.SUBJ_TU[w]
            if len(w) >= 4 and w.endswith("e") and not w.endswith("es") and self.lex.get(w + "s", 0) >= 3 and self.lex.get(w, 0) >= 3:
                return w + "s"
            if len(w) >= 4 and w.endswith("d") and self.lex.get(w + "s", 0) >= 3:
                return w + "s"
        elif prev == "je":
            if w in self.IRREG_JE:
                return self.IRREG_JE[w]
            if len(w) >= 4 and w.endswith("d") and self.lex.get(w + "s", 0) >= 3:
                return w + "s"
            if len(w) >= 4 and w.endswith("i") and self.lex.get(w + "s", 0) >= 3 and self.lex.get(w, 0) >= 3:
                return w + "s"
            if len(w) >= 4 and w.endswith("t") and self.lex.get(w[:-1] + "s", 0) >= 3 and self.lex.get(w, 0) >= 3:
                return w[:-1] + "s"
        elif prev in ("ils", "elles") and len(w) >= 5 and w.endswith("e") and self.lex.get(w + "nt", 0) >= 3:
            return w + "nt"
        return None

    def _conj_cands(self, pieces, word_idx, k):
        """Accord du verbe avec le sujet qui précède (tu → -s, ils/elles/nom pluriel → -nt), en sautant les petits mots. Le juge décide."""
        out = {}
        w = pieces[word_idx[k]].lower()
        if len(w) < 2 or w in self.NOT_VERB:
            return out
        subj, sj = self._subject(pieces, word_idx, k)
        if not subj:
            return out
        if subj == "tu":
            if w in self.IRREG_TU:
                out[self.IRREG_TU[w]] = "conjugaison"
            elif w.endswith("e") and not w.endswith("es"):
                out[w + "s"] = "conjugaison"
            elif w.endswith("t") and len(w) > 3:
                out[w[:-1] + "s"] = "conjugaison"
            elif w.endswith("d") and len(w) > 3 and self.lex.get(w + "s", 0) >= 3:
                out[w + "s"] = "conjugaison"
        elif subj == "je":
            if w in self.IRREG_JE:
                out[self.IRREG_JE[w]] = "conjugaison"
            elif w.endswith("d") and len(w) > 3 and self.lex.get(w + "s", 0) >= 3:
                out[w + "s"] = "conjugaison"
            elif w.endswith("i") and len(w) > 3 and self.lex.get(w + "s", 0) >= 3:
                out[w + "s"] = "conjugaison"
            elif w.endswith("t") and len(w) > 3 and self.lex.get(w[:-1] + "s", 0) >= 3:
                out[w[:-1] + "s"] = "conjugaison"
        elif subj in ("ils", "elles"):
            if w.endswith("e") and len(w) > 3:
                out[w + "nt"] = "conjugaison"
        elif subj.endswith(("s", "x", "z")) and self._plural_noun(pieces, word_idx, sj) and not self._sing_quant(pieces, word_idx, sj):
            if w.endswith("e") and len(w) > 3 and self.lex.get(w + "nt", 0) >= 3:
                out[w + "nt"] = "conjugaison"
        return out

    def _agree_cands(self, pieces, word_idx, k, w):
        """Accord de l'adjectif dans le groupe nominal ou attribut (belle → belles, sympathique → sympathiques). Le juge décide."""
        out = {}
        if len(w) < 4 or not w.endswith("e") or w.endswith("es") or w.endswith("s") or w in NOT_ADJ:
            return out
        # adjectif attribut : « sont/étaient (très) ADJ » → pluriel
        j = k - 1
        copula = None
        while j >= 0 and (k - j) <= 2:
            i = word_idx[j]
            if i + 1 >= len(pieces) or not pieces[i + 1].isspace():
                break
            pw = pieces[i].lower()
            if pw in ADVERBS:
                j -= 1
                continue
            copula = pw
            break
        if copula in PLURAL_COPULA and self.lex.get(w + "s", 0) >= 3:
            out[w + "s"] = "accord"
        # groupe nominal : « des gens (très) ADJ » → pluriel (déterminant pluriel + nom juste avant)
        j = k - 1
        noun = None
        while j >= 0 and (k - j) <= 2:
            i = word_idx[j]
            if i + 1 >= len(pieces) or not pieces[i + 1].isspace():
                break
            pw = pieces[i].lower()
            if pw in ADVERBS:
                j -= 1
                continue
            noun = j
            break
        if noun is not None:
            d = noun - 1
            if d >= 0:
                i = word_idx[d]
                if i + 1 < len(pieces) and pieces[i + 1].isspace() and pieces[i].lower() in PLURAL_DET and self.lex.get(w + "s", 0) >= 3:
                    out[w + "s"] = "accord"
        return out

    def _agree_forced(self, pieces, word_idx, k):
        """Accord adjectival à haute confiance : « sont (très) belle » → belles, « des gens (très) sympathique » → sympathiques.
        Ne saute que les adverbes (jamais « en », pour ne pas pluraliser « en colère »)."""
        w = pieces[word_idx[k]].lower()
        if len(w) < 4 or not w.endswith("e") or w.endswith(("es", "s")) or w in NOT_ADJ or w in INVARIABLE:
            return None
        if self.lex.get(w + "s", 0) < 3:
            return None
        # attribut du sujet : « sont/étaient (très) ADJ »
        j = k - 1
        while j >= 0 and (k - j) <= 2:
            i = word_idx[j]
            if i + 1 >= len(pieces) or not pieces[i + 1].isspace():
                break
            pw = pieces[i].lower()
            if pw in ADVERBS:
                j -= 1
                continue
            if pw in PLURAL_COPULA:
                return w + "s"
            break
        # groupe nominal : « des gens (très) ADJ »
        j = k - 1
        while j >= 0 and (k - j) <= 2:
            i = word_idx[j]
            if i + 1 >= len(pieces) or not pieces[i + 1].isspace():
                break
            pw = pieces[i].lower()
            if pw in ADVERBS:
                j -= 1
                continue
            if pw.endswith(("s", "x", "z")) and j >= 1 and pw not in NON_NOUN \
                    and not (pieces[i] and pieces[i][0].isupper()) \
                    and not self._sing_quant(pieces, word_idx, j):
                d = j - 1
                di = word_idx[d]
                if di + 1 < len(pieces) and pieces[di + 1].isspace() and pieces[di].lower() in PLURAL_DET:
                    return w + "s"
            break
        return None

    def _reflexive_pp(self, pieces, word_idx, k):
        """Infinitif à la place du participe passé d'un verbe pronominal : « je me suis tromper » → trompé."""
        w = pieces[word_idx[k]].lower()
        if not w.endswith("er") or len(w) < 5 or k < 2:
            return None
        aux = pieces[word_idx[k - 1]].lower()
        refl = pieces[word_idx[k - 2]].lower()
        if aux not in ETRE_AUX or refl not in ("me", "te", "se", "nous", "vous", "s'", "m'", "t'"):
            return None
        pp = w[:-2] + "é"
        if self.lex.get(pp, 0) < self.minc:
            return None
        fem = False
        if k >= 3:
            subj = pieces[word_idx[k - 3]].lower()
            fem = subj in ("elle", "elles")
        if fem and self.lex.get(w[:-2] + "ée", 0) >= self.minc:
            return w[:-2] + "ée"
        return pp

    def _cod_agree(self, pieces, word_idx, k):
        """Participe passé avec avoir + COD antéposé au pluriel : « les pommes que tu as acheté » → achetées."""
        w = pieces[word_idx[k]].lower()
        if not w.endswith("é") or w.endswith(("ée", "és")) or len(w) < 4 or k < 5:
            return None
        def wl(j):
            return pieces[word_idx[j]].lower()
        if wl(k - 1) not in AVOIR_AUX:
            return None
        if wl(k - 2) not in PRONOUNS:
            return None
        if wl(k - 3) != "que":
            return None
        ante = wl(k - 4)
        det = wl(k - 5)
        if det not in PLURAL_DET and det not in DET_FEM and det not in DET_MASC:
            return None
        if not ante.endswith("s"):
            return None  # COD singulier : trop incertain, laissé au juge
        fem = det in DET_FEM or ante[:-1].endswith("e")
        suffix = "es" if fem else "s"
        if self.lex.get(w + suffix, 0) >= self.minc:
            return w + suffix
        return None

    def _pp_agree(self, pieces, word_idx, k):
        """Participe passé avec être et sujet pluriel : « ils sont parti » → partis, « elles sont venu » → venues.
        (les formes en -e, ex. « elles sont partie » → parties, sont déjà couvertes par _agree_forced)."""
        w = pieces[word_idx[k]].lower()
        if len(w) < 4 or w[-1] not in "éiu" or k < 2:
            return None
        j = k - 1
        aux = pieces[word_idx[j]].lower()
        if aux in ADVERBS and j >= 1:
            j -= 1
            aux = pieces[word_idx[j]].lower()
        if aux not in ETRE_AUX:
            return None
        subj, sj = self._subject(pieces, word_idx, j, max_dist=3)
        if not subj:
            return None
        # uniquement les sujets pronominaux (ils/elles) : avec un nom, le « sujet » détecté peut être
        # le complément le plus proche (« un système de soufflage des volets fut testé »).
        plural = subj in ("ils", "elles")
        if not plural:
            return None
        fem = subj == "elles"
        x = w + ("es" if fem else "s")
        return x if self.lex.get(x, 0) >= 3 else None

    def _plural_adj(self, pieces, word_idx, k):
        """Adjectif singulier après copule plurielle : « les enfants sont impatient » → impatients,
        « ils sont gentil » → gentils. Ne touche ni les mots en -e (gérés par _agree_forced),
        ni les prépositions/conjonctions (« sont par hasard »)."""
        w = pieces[word_idx[k]].lower()
        if len(w) < 4 or w.endswith(("s", "x", "z", "e")) or w in INVARIABLE or w in NOT_ADJ or w in FUNC_WORDS:
            return None
        if self.lex.get(w + "s", 0) < 3:
            return None
        j = k - 1
        while j >= 0 and (k - j) <= 2:
            i = word_idx[j]
            if i + 1 >= len(pieces) or not pieces[i + 1].isspace():
                break
            pw = pieces[i].lower()
            if pw in ADVERBS:
                j -= 1
                continue
            if pw in PLURAL_COPULA:
                return w + "s"
            break
        return None

    def _forced_accent(self, w, prev=""):
        """Accent manquant net (plaît ≫ plait) : forme non accentuée rare, variante accentuée bien plus fréquente.

        Garde-fous : on n'agit que sur une forme SANS accent, et seulement si UNE
        variante accentuée domine nettement — sans concurrente fréquente (sinon
        décide deviendrait décide au lieu de décidé selon le contexte).
        On évite les verbes pronominaux au présent (il s'expatrie, il s'imprime)
        et les mots trop courts (epi, terme mathématique, n'est pas épi).
        """
        if len(w) < 4 or strip_acc(w) != w:
            return None  # déjà accentuée (promené → promène serait une sur-correction)
        if strip_acc(w) in REFORMED_STRIP:
            return None  # orthographe rectifiée valide : reconnaitre → reconnaître serait une sur-correction
        if prev in REFLEXIVE and (w.endswith("e") or w.endswith(("er", "ir", "re"))):
            return None  # « il s'expatrie » / « il s'imprime » : présent pronominal, pas un participe passé
        forms = self.by_strip.get(w)
        if not forms:
            return None
        cw = self.lex.get(w, 0)
        if cw < self.rare or cw >= 500:
            return None  # forme non accentuée déjà courante (marche → marché serait faux)
        acc = sorted(((self.lex.get(x, 0), x) for x in forms if x != w), reverse=True)
        if not acc:
            return None
        best_c, best = acc[0]
        second_c = acc[1][0] if len(acc) > 1 else 0
        if best_c < 3 * cw or second_c >= 3 * cw:
            return None  # pas de variante unique dominante : le juge décidera
        if best_c < 300 and best_c < 15 * cw:
            return None  # variante accentuée trop rare ET pas ultra-dominante (raion → raïon serait faux ; noels → noëls reste possible)
        return best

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
            spans = sorted((m.start(), m.end(), fn(m), reason) for rx, fn, reason in APO_SPANS for m in rx.finditer(sentence))
            pieces, pos = [], 0
            for a, b, canon, reason in spans:
                if a < pos:
                    continue
                pieces += PIECE.findall(sentence[pos:a])
                pieces.append(sentence[a:b])
                apo[len(pieces) - 1] = (canon, reason)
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
            if p.lower() in RARE_KEEP:
                protected.add(i)  # mot rare valide hors lexique
        changes, done = [], set()
        for i, (canon, reason) in apo.items():
            protected.add(i)
            new = apply_case(pieces[i], canon)
            if new != pieces[i]:
                changes.append({"from": pieces[i], "to": new, "reason": reason, "gain": 10.0, "idx": i})
                pieces[i] = new
        if self.v2:
            for k, i in enumerate(word_idx):
                if k == 0 or i in protected:
                    continue
                w = pieces[i].lower()
                subj, sj = self._subject(pieces, word_idx, k)
                x, reason = None, "conjugaison"
                if subj:
                    x = self.forced(subj, w)
                # verbe après sujet nominal pluriel : « les chats dorme » → dorment
                # (garde-fous : pas un adverbe/préposition, et la forme en -nt ne doit pas
                #  être anecdotique — sinon « en équipe » deviendrait « en équipent »)
                if not x and sj >= 0 and subj and subj.endswith(("s", "x", "z")) and self._plural_noun(pieces, word_idx, sj) \
                        and not self._sing_quant(pieces, word_idx, sj):
                    if (w not in self.NOT_VERB and w not in NOT_ADJ and w.endswith("e") and len(w) > 3
                            and self.lex.get(w + "nt", 0) >= 3 and self.lex.get(w + "nt", 0) * 50 >= self.lex.get(w, 0)):
                        x = w + "nt"
                # pronom sujet singulier + verbe 3e pers. pluriel : « elle possèdent » → elles possèdent
                # (on corrige le PRONOM, pas le verbe : « ils/elles » au pluriel)
                if not x and sj >= 0 and subj in ("il", "elle"):
                    is_3pl = w in PLURAL_COPULA or (
                        w.endswith("ent") and len(w) > 4 and w not in self.NOT_VERB and w not in NOT_ADJ
                        and self.lex.get(w[:-3] + "e", 0) >= 2 * max(self.lex.get(w, 0), 1)
                    )
                    if is_3pl:
                        new = apply_case(pieces[word_idx[sj]], "ils" if subj == "il" else "elles")
                        changes.append({"from": pieces[word_idx[sj]], "to": new, "reason": "accord", "gain": 10.0, "idx": word_idx[sj]})
                        pieces[word_idx[sj]] = new
                        x = w  # le verbe reste tel quel
                # adjectif attribut / groupe nominal au pluriel : « sont belle » → belles, « des gens sympathique » → sympathiques
                if not x:
                    x = self._agree_forced(pieces, word_idx, k)
                    if x:
                        reason = "accord"
                # accord déterminant-nom : « les plaque » → plaques, « la cathédrales » → cathédrale
                if not x:
                    x = self._det_agree(pieces, word_idx, k)
                    if x:
                        reason = "accord"
                # participe passé d'un verbe pronominal : « je me suis tromper » → trompé
                if not x:
                    x = self._reflexive_pp(pieces, word_idx, k)
                # participe passé avec avoir + COD antéposé : « les pommes que tu as acheté » → achetées
                if not x:
                    x = self._cod_agree(pieces, word_idx, k)
                # participe passé avec être et sujet pluriel : « ils sont parti » → partis
                if not x:
                    x = self._pp_agree(pieces, word_idx, k)
                # adjectif singulier après copule plurielle : « les enfants sont impatient » → impatients
                if not x:
                    x = self._plural_adj(pieces, word_idx, k)
                    if x:
                        reason = "accord"
                # « est là plus importante » → la plus importante (superlatif : la + plus/moins + adjectif)
                if not x and w == "là" and k > 0 and k + 1 < len(word_idx):
                    nxt = pieces[word_idx[k + 1]].lower()
                    if nxt in ("plus", "moins", "meilleur", "meilleure", "meilleurs", "meilleures", "pire", "pires", "mieux"):
                        x, reason = "la", "homophone"
                # « à là composition » → à la composition (« à là » n'est jamais correct)
                if not x and w == "là" and k > 0 and pieces[word_idx[k - 1]].lower() in ("à", "a"):
                    x, reason = "la", "homophone"
                # « en/au cour de » → cours (locution figée)
                if not x and w == "cour" and k > 0 and pieces[word_idx[k - 1]].lower() in ("en", "au"):
                    x, reason = "cours", "homophone"
                # « passant part Durtol », « ou part niveaux », « éditer part LucasArts » → par (préposition)
                # On n'agit que si le mot précédent n'est pas un sujet : pronom, déterminant,
                # nom précédé d'un déterminant (« Le train part »), nom propre, ou locution figée.
                if not x and w == "part" and k > 0:
                    prev = pieces[word_idx[k - 1]].lower()
                    prev2 = pieces[word_idx[k - 2]].lower() if k >= 2 else ""
                    nxt = pieces[word_idx[k + 1]].lower() if k + 1 < len(word_idx) else ""
                    if (prev not in (SUBJ_PRON | DET_ALL | {"à", "a", "de", "quelque", "nulle", "faire", "prendre", "d'une", "d'autre",
                                          "fait", "font", "fais", "faisons", "faites", "prend", "prends", "prenons", "prenez", "prennent"})
                            and not prev.startswith("prend")
                            and not pieces[word_idx[k - 1]][0].isupper()
                            and prev2 not in DET_ALL and nxt not in ("de", "à", "a", "au", "aux")):
                        x, reason = "par", "homophone"
                # « Leurs format est adapté » → leur (possessif singulier devant nom singulier + verbe singulier)
                if not x and w == "leurs" and k + 2 < len(word_idx):
                    nxt = pieces[word_idx[k + 1]].lower()
                    verb = pieces[word_idx[k + 2]].lower()
                    if not nxt.endswith(("s", "x", "z")) and self.lex.get(nxt, 0) >= self.rare \
                            and verb in ("est", "a", "était", "etait", "va", "reste", "demeure", "semble", "parait", "paraît", "fait"):
                        x, reason = "leur", "accord"
                # « Il est parents » → parent (attribut au singulier après il/elle/on + être)
                if not x and w.endswith(("s", "x")) and len(w) >= 4 and k >= 2 and w not in NON_NOUN:
                    prev = pieces[word_idx[k - 1]].lower()
                    prev2 = pieces[word_idx[k - 2]].lower()
                    if prev in SING_VERB and prev2 in ("il", "elle", "on", "cela", "ça", "ce") and self.lex.get(w[:-1], 0) >= 3:
                        x, reason = w[:-1], "accord"
                # « plus de 90 club » → clubs (numéral en chiffres >= 2 suivi d'un nom singulier)
                if not x and k > 0 and i >= 2:
                    numtok = pieces[i - 2] if pieces[i - 1].isspace() else pieces[i - 1]
                    if numtok.strip().isdigit():
                        n = int(numtok.strip())
                        if 2 <= n <= 99 and w not in NON_NOUN and w not in UNITS and not w.endswith(("s", "x", "z")):
                            pl = self._plural_form(w)
                            if pl and self.lex.get(pl, 0) >= 3:
                                x, reason = pl, "accord"
                # coordination : « 90 clubs et association » → associations (nom singulier après « et » coordonné à un nom pluriel)
                if not x and k >= 2 and w not in NON_NOUN and w not in UNITS and not w.endswith(("s", "x", "z")) \
                        and not pieces[word_idx[k]].isupper():
                    prev = pieces[word_idx[k - 1]].lower()
                    prev2 = pieces[word_idx[k - 2]].lower()
                    nxt = pieces[word_idx[k + 1]].lower() if k + 1 < len(word_idx) else ""
                    if prev == "et" and prev2.endswith("s") and self.lex.get(prev2[:-1], 0) >= self.rare \
                            and prev2 not in NON_NOUN and prev2 not in UNITS and prev2 not in INV_NOUNS \
                            and w not in ("demie", "demi", "quart", "quarts") \
                            and nxt not in ("à", "a", "de", "pour", "que", "d'", "d"):
                        pl = self._plural_form(w)
                        if pl and self.lex.get(pl, 0) >= 3:
                            x, reason = pl, "accord"
                # passif « être + participe passé + par » : « fut tue par » → tué
                if not x and k >= 1 and k + 1 < len(word_idx):
                    prev = pieces[word_idx[k - 1]].lower()
                    nxt = pieces[word_idx[k + 1]].lower()
                    if prev in ETRE_AUX and nxt == "par" and w.endswith("e") and not w.endswith("ée"):
                        pp = w[:-1] + "é"
                        if self.lex.get(pp, 0) >= self.minc:
                            x, reason = pp, "conjugaison"
                # « de/pour/sans les équipé » → équiper (infinitif après préposition + pronom COD)
                if not x and w.endswith("é") and len(w) > 2 and k >= 2:
                    prev = pieces[word_idx[k - 1]].lower()
                    prev2 = pieces[word_idx[k - 2]].lower()
                    if prev in ("les", "le", "la", "me", "te", "se", "nous", "vous", "l") and prev2 in ("de", "pour", "sans", "à"):
                        inf = w[:-1] + "er"
                        if self.lex.get(inf, 0) >= self.minc:
                            x, reason = inf, "conjugaison"
                # « était casse » → cassé : après l'auxiliaire être, un mot en -e nu est souvent un participe passé
                if not x and k >= 1 and w in PP_E and pieces[word_idx[k - 1]].lower() in ETRE_AUX:
                    x, reason = PP_E[w], "conjugaison"
                # accent manquant net : « plait » → plaît
                if not x:
                    x = self._forced_accent(w, pieces[word_idx[k - 1]].lower() if k > 0 else "")
                    if x:
                        reason = "accent"
                # lettre doublée superflue dans un mot rare : fillière → filière (correction bien plus fréquente)
                if not x and len(w) >= 4 and self.rare <= self.lex.get(w, 0) < 300 and not w.endswith(("s", "x")):
                    cw = self.lex.get(w, 0)
                    for _i in range(len(w)):
                        xd = w[:_i] + w[_i + 1:]
                        doubled = (_i > 0 and w[_i] == w[_i - 1]) or (_i + 1 < len(w) and w[_i] == w[_i + 1])
                        if doubled and self.lex.get(xd, 0) >= 10 * max(cw, 1) and self.lex.get(xd, 0) >= 100:
                            x, reason = xd, "faute de frappe"
                            break
                # correction forcée hors lexique : frisotti → frisottis
                if not x and w in RARE_FIX:
                    x, reason = RARE_FIX[w], "faute de frappe"
                # pluriel erroné d'un mot rare valide : cranters → cranter
                if not x and w.endswith("s") and w[:-1] in RARE_KEEP:
                    x, reason = w[:-1], "accord"
                if x and x != w:
                    new = apply_case(pieces[i], x)
                    changes.append({"from": pieces[i], "to": new, "reason": reason, "gain": 10.0, "idx": i})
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
                    for x, reason in self._conj_cands(pieces, word_idx, k).items():
                        cs.setdefault(x, reason)
                    for x, reason in self._agree_cands(pieces, word_idx, k, p.lower()).items():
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
                if self.lex.get(p.lower(), 0) < self.rare and reason in ("faute de frappe", "faute_valide"):
                    # mot inconnu du lexique : départager les fautes de frappe par la fréquence
                    # (plaques ≫ planes, démocratisation ≫ démoralisation)
                    g += FREQ_K * math.log(self.lex.get(new.lower(), 0) + 1)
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
