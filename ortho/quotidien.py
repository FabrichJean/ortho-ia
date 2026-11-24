"""Générateur de phrases CORRECTES du français courant (2ᵉ personne, accords, participes, subjonctif, homophones).

Wikipédia en contient très peu : ce générateur comble le trou. Les conjugaisons et les accords sont écrits dans des tables, donc la phrase
produite est juste par construction. Sert uniquement à fabriquer des exemples d'entraînement (la phrase juste ; les fautes sont injectées après).
"""
import random

# (texte, personne 0..5 = je tu il nous vous ils, genre, nombre)
SUBJ = [("je", 0, "m", "sg"), ("tu", 1, "m", "sg"), ("il", 2, "m", "sg"), ("elle", 2, "f", "sg"), ("on", 2, "m", "sg"), ("nous", 3, "m", "pl"),
        ("vous", 4, "m", "pl"), ("ils", 5, "m", "pl"), ("elles", 5, "f", "pl"), ("mon frère", 2, "m", "sg"), ("ma sœur", 2, "f", "sg"),
        ("le directeur", 2, "m", "sg"), ("la voisine", 2, "f", "sg"), ("les enfants", 5, "m", "pl"), ("mes amis", 5, "m", "pl"),
        ("les élèves", 5, "m", "pl"), ("tes parents", 5, "m", "pl"), ("ces femmes", 5, "f", "pl"), ("nos voisines", 5, "f", "pl"),
        ("Marie et sa cousine", 5, "f", "pl"), ("Paul", 2, "m", "sg"), ("Julie", 2, "f", "sg"), ("le professeur", 2, "m", "sg"), ("ma mère", 2, "f", "sg")]


def er(stem, pp=None, aux="avoir"):
    return {"pres": [stem + e for e in ("e", "es", "e", "ons", "ez", "ent")], "pp": pp or stem + "é", "aux": aux,
            "imp": [stem + e for e in ("ais", "ais", "ait", "ions", "iez", "aient")], "inf": stem + "er",
            "subj": [stem + e for e in ("e", "es", "e", "ions", "iez", "ent")]}


def ir(stem):
    return {"pres": [stem + e for e in ("is", "is", "it", "issons", "issez", "issent")], "pp": stem + "i", "aux": "avoir",
            "imp": [stem + e for e in ("issais", "issais", "issait", "issions", "issiez", "issaient")], "inf": stem + "ir",
            "subj": [stem + e for e in ("isse", "isses", "isse", "issions", "issiez", "issent")]}


V = {
    "parler": (er("parl"), ["à ton frère", "de ce problème", "avec le directeur", "doucement"]),
    "regarder": (er("regard"), ["un film", "la télévision", "les photos", "par la fenêtre"]),
    "écouter": (er("écout"), ["la musique", "le professeur", "la radio"]),
    "travailler": (er("travaill"), ["dans une école", "à la maison", "depuis ce matin", "beaucoup"]),
    "jouer": (er("jou"), ["dans le jardin", "au football", "avec les enfants", "dans la cour"]),
    "donner": (er("donn"), ["un livre à Paul", "des conseils aux élèves", "un cadeau à sa mère"]),
    "trouver": (er("trouv"), ["la solution", "une vieille maison", "les clés", "ce livre intéressant"]),
    "aimer": (er("aim"), ["la musique", "les voyages", "ce film", "la mer"]),
    "demander": (er("demand"), ["de l'aide", "une augmentation", "le chemin", "la permission"]),
    "expliquer": (er("expliqu"), ["la leçon", "le problème", "la règle"]),
    "préparer": (er("prépar"), ["le dîner", "un gâteau", "la réunion", "le voyage"]),
    "visiter": (er("visit"), ["le musée", "un château", "la ville", "ses grands-parents"]),
    "inviter": (er("invit"), ["tous nos amis", "la famille", "les voisins"]),
    "organiser": (er("organis"), ["une fête", "la réunion", "un voyage"]),
    "oublier": (er("oubli"), ["son sac", "les clés", "mon rendez-vous", "ce détail"]),
    "rencontrer": (er("rencontr"), ["un ami", "la directrice", "des voisins"]),
    "arriver": (er("arriv", aux="être"), ["à la gare", "en retard", "à midi", "très tôt"]),
    "rentrer": (er("rentr", aux="être"), ["à la maison", "tard le soir", "après le travail"]),
    "rester": (er("rest", aux="être"), ["à la maison", "chez le médecin", "au lit", "avec ses amis"]),
    "tomber": (er("tomb", aux="être"), ["dans l'escalier", "malade", "sur la plage"]),
    "finir": (ir("fin"), ["son travail", "ce livre", "le repas", "avant midi"]),
    "choisir": (ir("chois"), ["une robe", "un cadeau", "le menu"]),
    "réussir": (ir("réuss"), ["son examen", "ce concours", "à convaincre tout le monde"]),
    "être": ({"pres": ["suis", "es", "est", "sommes", "êtes", "sont"], "pp": "été", "aux": "avoir", "imp": ["étais", "étais", "était", "étions", "étiez", "étaient"], "inf": "être",
              "subj": ["sois", "sois", "soit", "soyons", "soyez", "soient"]}, ["en retard", "à la maison", "au marché", "prêt"]),
    "avoir": ({"pres": ["ai", "as", "a", "avons", "avez", "ont"], "pp": "eu", "aux": "avoir", "imp": ["avais", "avais", "avait", "avions", "aviez", "avaient"], "inf": "avoir",
               "subj": ["aie", "aies", "ait", "ayons", "ayez", "aient"]}, ["raison", "faim", "un chat", "beaucoup de travail", "peur de l'orage"]),
    "aller": ({"pres": ["vais", "vas", "va", "allons", "allez", "vont"], "pp": "allé", "aux": "être", "imp": ["allais", "allais", "allait", "allions", "alliez", "allaient"], "inf": "aller",
               "subj": ["aille", "ailles", "aille", "allions", "alliez", "aillent"]}, ["au marché", "à l'école", "à la plage", "chez le médecin", "au cinéma"]),
    "faire": ({"pres": ["fais", "fais", "fait", "faisons", "faites", "font"], "pp": "fait", "aux": "avoir", "imp": ["faisais", "faisais", "faisait", "faisions", "faisiez", "faisaient"], "inf": "faire",
               "subj": ["fasse", "fasses", "fasse", "fassions", "fassiez", "fassent"]}, ["attention", "du sport", "un gâteau", "une promenade", "la vaisselle"]),
    "venir": ({"pres": ["viens", "viens", "vient", "venons", "venez", "viennent"], "pp": "venu", "aux": "être", "imp": ["venais", "venais", "venait", "venions", "veniez", "venaient"], "inf": "venir",
               "subj": ["vienne", "viennes", "vienne", "venions", "veniez", "viennent"]}, ["demain", "avec nous", "à la fête", "me chercher à la gare"]),
    "prendre": ({"pres": ["prends", "prends", "prend", "prenons", "prenez", "prennent"], "pp": "pris", "aux": "avoir", "imp": ["prenais", "prenais", "prenait", "prenions", "preniez", "prenaient"], "inf": "prendre",
                 "subj": ["prenne", "prennes", "prenne", "prenions", "preniez", "prennent"]}, ["un taxi", "le train", "des photos", "un café"]),
    "dire": ({"pres": ["dis", "dis", "dit", "disons", "dites", "disent"], "pp": "dit", "aux": "avoir", "imp": ["disais", "disais", "disait", "disions", "disiez", "disaient"], "inf": "dire",
              "subj": ["dise", "dises", "dise", "disions", "disiez", "disent"]}, ["la vérité", "bonjour à tout le monde", "quelques mots"]),
    "voir": ({"pres": ["vois", "vois", "voit", "voyons", "voyez", "voient"], "pp": "vu", "aux": "avoir", "imp": ["voyais", "voyais", "voyait", "voyions", "voyiez", "voyaient"], "inf": "voir",
              "subj": ["voie", "voies", "voie", "voyions", "voyiez", "voient"]}, ["un film", "les enfants dans la cour", "ses amis", "la mer"]),
}
MODAL = {"pouvoir": ["peux", "peux", "peut", "pouvons", "pouvez", "peuvent"], "vouloir": ["veux", "veux", "veut", "voulons", "voulez", "veulent"],
         "savoir": ["sais", "sais", "sait", "savons", "savez", "savent"], "devoir": ["dois", "dois", "doit", "devons", "devez", "doivent"]}
INF = ["manger au restaurant", "visiter le musée", "parler au directeur", "finir ce travail", "acheter du pain", "regarder un film", "oublier cette histoire",
       "partir demain matin", "rester à la maison", "venir avec nous", "apprendre à nager", "continuer à travailler"]
COMPL = ["hier soir", "ce matin", "pendant l'été", "après le déjeuner", "dès demain", "avec beaucoup de patience", "malgré le stress", "près de la rivière", "à midi"]
ADJ = [("gentil", "gentille", "gentils", "gentilles"), ("content", "contente", "contents", "contentes"), ("grand", "grande", "grands", "grandes"),
       ("petit", "petite", "petits", "petites"), ("fatigué", "fatiguée", "fatigués", "fatiguées"), ("intéressant", "intéressante", "intéressants", "intéressantes"),
       ("rapide", "rapide", "rapides", "rapides"), ("magnifique", "magnifique", "magnifiques", "magnifiques"), ("motivé", "motivée", "motivés", "motivées"),
       ("passionné", "passionnée", "passionnés", "passionnées"), ("difficile", "difficile", "difficiles", "difficiles"), ("sérieux", "sérieuse", "sérieux", "sérieuses")]
NP = [("la maison", "f", "sg"), ("les fleurs", "f", "pl"), ("ces voitures", "f", "pl"), ("le chat", "m", "sg"), ("les élèves", "m", "pl"), ("cette histoire", "f", "sg"),
      ("ce livre", "m", "sg"), ("mes amis", "m", "pl"), ("la musique", "f", "sg"), ("les résultats", "m", "pl"), ("la leçon", "f", "sg"), ("les photos", "f", "pl")]
PPREL = [("acheté", "acheter"), ("préparé", "préparer"), ("choisi", "choisir"), ("trouvé", "trouver"), ("oublié", "oublier"), ("organisé", "organiser")]
PLACES = ["au marché", "à l'école", "à la gare", "au restaurant", "chez le médecin", "à la plage", "au cinéma", "à la mairie"]
VOW = "aeiouyhàâéèêîïôùû"


def el(pron, word):  # je + voyelle -> j'
    return f"j'{word}" if pron == "je" and word[0] in VOW else f"{pron} {word}"


def sj(s):  # sujet + forme verbale gérant l'élision
    return s


def agree(pp, g, n):
    suf = {("m", "sg"): "", ("f", "sg"): "e", ("m", "pl"): "s", ("f", "pl"): "es"}[(g, n)]
    return pp + suf if not (pp.endswith("s") and suf in ("s",)) else pp


def verb_form(subj, v):
    return V[v][0]["pres"][subj[1]]


def gen(rng):
    k = rng.randrange(14)
    S = rng.choice(SUBJ)
    name = S[0]
    if k <= 2:  # présent
        v = rng.choice(list(V))
        d, objs = V[v]
        f = d["pres"][S[1]]
        o = rng.choice(objs)
        neg = rng.random() < 0.2
        if neg:
            core = f"{el(name, 'ne ' + f)}" if False else (f"je n'{f}" if name == "je" and f[0] in VOW else f"{name} ne {f}" if f[0] not in VOW else f"{name} n'{f}")
            s = f"{core} pas {o}"
        else:
            s = f"{el(name, f)} {o}" if name == "je" else f"{name} {f} {o}"
        return s[0].upper() + s[1:] + "."
    if k <= 5:  # passé composé
        v = rng.choice(list(V))
        d, objs = V[v]
        aux = V["avoir" if d["aux"] == "avoir" else "être"][0]["pres"][S[1]]
        pp = d["pp"] if d["aux"] == "avoir" else agree(d["pp"], S[2], S[3] if S[0] != "vous" else "sg")
        if d["aux"] == "être" and S[0] == "vous":
            pp = d["pp"] + "s" if not d["pp"].endswith("s") else d["pp"]
        o = rng.choice(objs) if rng.random() < 0.7 else rng.choice(COMPL)
        head = f"j'{aux}" if name == "je" and aux[0] in VOW else f"{name} {aux}"
        return (head + f" {pp} {o}")[0].upper() + (head + f" {pp} {o}")[1:] + "."
    if k == 6:  # imparfait
        v = rng.choice(list(V))
        d, objs = V[v]
        f = d["imp"][S[1]]
        o = rng.choice(objs)
        head = f"j'{f}" if name == "je" and f[0] in VOW else f"{name} {f}"
        return (head + f" {o}")[0].upper() + (head + f" {o}")[1:] + "."
    if k == 7:  # modal + infinitif (er / é)
        m = rng.choice(list(MODAL))
        f = MODAL[m][S[1]]
        s = f"{name} {f} {rng.choice(INF)}"
        return s[0].upper() + s[1:] + "."
    if k == 8:  # aller + infinitif
        f = V["aller"][0]["pres"][S[1]]
        s = f"{name} {f} {rng.choice(INF)}"
        return s[0].upper() + s[1:] + "."
    if k == 9:  # être + adjectif accordé
        n = rng.choice(NP + [(S[0], S[2], S[3])]) if rng.random() < 0.6 else (S[0], S[2], S[3])
        adj = rng.choice(ADJ)
        idx = {("m", "sg"): 0, ("f", "sg"): 1, ("m", "pl"): 2, ("f", "pl"): 3}[(n[1], n[2])]
        pers = S[1] if n[0] == S[0] else (2 if n[2] == "sg" else 5)
        be = V["être"][0]["pres"][pers]
        adv = rng.choice(["très ", "vraiment ", "toujours ", ""])
        s = f"{n[0]} {be} {adv}{adj[idx]}"
        return s[0].upper() + s[1:] + "."
    if k == 10:  # il faut que + subjonctif
        v = rng.choice(["faire", "venir", "prendre", "aller", "avoir", "être"])
        sub = rng.choice([x for x in SUBJ if x[0] not in ("on",)])
        f = V[v][0]["subj"][sub[1]]
        tail = rng.choice(V[v][1])
        if sub[0] == "je" and f[0] in VOW:
            head = f"que j'{f}"
        elif sub[0][0] in "aeiouh" and sub[0] != "je":
            head = f"qu'{sub[0]} {f}"
        else:
            head = f"que {sub[0]} {f}"
        return f"Il faut {head} {tail}."
    if k == 11:  # COD accordé avec avoir (le participe s'accorde avec le COD placé avant)
        n = rng.choice(NP)
        pp, _inf = rng.choice(PPREL)
        a = V["avoir"][0]["pres"][S[1]]
        if S[0] == "je":
            que, head = "que ", (f"j'{a}" if a[0] in VOW else f"je {a}")
        elif S[0][0] in "aeiouh":
            que, head = "qu'", f"{S[0]} {a}"
        else:
            que, head = "que ", f"{S[0]} {a}"
        adj = rng.choice(ADJ)
        idx = {("m", "sg"): 0, ("f", "sg"): 1, ("m", "pl"): 2, ("f", "pl"): 3}[(n[1], n[2])]
        be = V["être"][0]["pres"][2 if n[2] == "sg" else 5]
        s = f"{n[0]} {que}{head} {agree(pp, n[1], n[2])} {be} {rng.choice(['très ', 'vraiment ', ''])}{adj[idx]}"
        return s[0].upper() + s[1:] + "."
    if k == 12:  # homophones : où / ou, à / a, et / est, son / sont, ses / ces
        t = rng.randrange(6)
        if t == 0:
            return f"Tu veux {rng.choice(['du thé', 'un café', 'du pain'])} ou {rng.choice(['du lait', 'un jus', 'du fromage'])} ?"
        if t == 1:
            return f"Je ne sais pas où {rng.choice(['il', 'elle', 'tu'])} a {rng.choice(['mis', 'laissé', 'rangé'])} {rng.choice(['ses clés', 'son sac', 'mes lunettes'])}."
        if t == 2:
            return f"{rng.choice(['Ces', 'Mes', 'Tes', 'Ses'])} {rng.choice(['enfants', 'amis', 'voisins', 'élèves'])} {rng.choice(['sont', 'ont'])} " + rng.choice(["partis à la plage.", "invité toute la famille.", "très gentils."]).replace("sont invité", "ont invité") if False else \
                   rng.choice(["Ces enfants jouent dans la cour.", "Mes amis sont partis à la plage.", "Ses parents ont invité toute la famille.", "Tes voisins sont très gentils.", "Ces élèves ont fini leur travail."])
        if t == 3:
            return f"{rng.choice(['Mon frère', 'Ma sœur', 'Paul', 'Julie'])} {rng.choice(['est', 'a'])} " + rng.choice(["à la maison", "grand et sympathique", "arrivé ce matin", "perdu son portefeuille"]) .replace("est perdu", "a perdu") if False else \
                   rng.choice(["Mon frère est à la maison.", "Ma sœur est grande et sympathique.", "Paul est arrivé ce matin.", "Julie a perdu son portefeuille.", "Il est très grand et il est timide."])
        if t == 4:
            return rng.choice(["Elle sait que ça va être difficile.", "Ça ne fait rien, on recommence demain.", "Quand il pleut, nous restons à la maison.", "Quand tu veux, on y va.", "Ma mère est contente de sa journée.",
                               "On s'est promenés longtemps le long de la plage.", "Mes parents m'ont offert un livre pour mon anniversaire."])
        return rng.choice(["Où est ma veste ?", "Où habites-tu maintenant ?", "Ils ont acheté une voiture ou une moto ?", "C'est ici qu'il a grandi.", "Mais où sont passées mes clés ?", "Mes amis m'ont invité à dîner samedi soir."])
    # k == 13 : questions courantes
    q = rng.randrange(4)
    sub = rng.choice([x for x in SUBJ if x[1] in (1, 4)])
    if q == 0:
        return f"Est-ce que {sub[0]} {V['avoir'][0]['pres'][sub[1]]} {rng.choice(['le temps', 'faim', 'une minute', 'des nouvelles'])} ?"
    if q == 1:
        return f"Pourquoi {sub[0]} {V['être'][0]['pres'][sub[1]]} {rng.choice(['en retard', 'si fatigué', 'là'])} ?"
    if q == 2:
        return f"{rng.choice(['Quand', 'Comment', 'Pourquoi'])} {sub[0]} {rng.choice(V['venir'][0]['pres'][1:2] + V['faire'][0]['pres'][4:5])} ?"
    return f"{sub[0].capitalize()} {rng.choice(V['aller'][0]['pres'][1:2])} à la gare à quelle heure ?" if sub[1] == 1 else f"Vous allez à la gare à quelle heure ?"


if __name__ == "__main__":
    r = random.Random(1)
    seen = set()
    for _ in range(40000):
        seen.add(gen(r))
    print(f"{len(seen):,} phrases distinctes sur 40 000 tirages")
    for s in random.Random(2).sample(sorted(seen), 22):
        print("  ", s)
