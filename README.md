# ortho

<p><img src="app/logo.svg" alt="Symbole violet d’ortho" width="64"></p>

Bradley Hand, incluse dans `app/fonts/`, signe le logo et les grands titres ; l’interface et les contrôles restent en sans-serif.

Correction d'orthographe française et saisie assistée, avec **de petits modèles entraînés de zéro** (29,6 M de paramètres), qui tournent sur un ordinateur portable. Tout est local : aucun texte n'est envoyé nulle part.

- **Orthographe** : colle un texte, le correcteur propose des corrections (accents, fautes de frappe, homophones, accords, conjugaison, apostrophes oubliées), chacune avec son type et sa confiance, qu'on accepte ou annule une à une.
- **Saisie assistée** : pendant que tu écris, le modèle propose la suite en gris (`Tab` pour l'accepter) et souligne les fautes au fur et à mesure.

> Ce n'est **pas** un correcteur professionnel. Voir « Limites » et les mesures ci-dessous avant de s'y fier.

## Installation

Python ≥ 3.10 et PyTorch (le calcul utilise le GPU Apple `mps` s'il existe, sinon le processeur).

```bash
python3 -m pip install -r requirements.txt
```

Les poids ne sont pas dans le dépôt (≈ 240 Mo) : voir [`weights/README.md`](weights/README.md).

## Utilisation

```bash
python -m ortho "Je suis alle au marche hier matin."          # → Je suis allé au marché hier matin.
python -m ortho --details "Il faut que tu fasse attention."    # chaque correction, son type, son gain
python -m ortho --next "La ville de Paris est "                # suites proposées
python3 app/server.py                                          # démo web : http://127.0.0.1:8800/
```

```python
import ortho
c = ortho.load()
texte, corrections = c.correct("Ils son partis sans dire au revoir a personne.")
suites, _ = c.next_words("La ville de Paris est ")
```

## Studio : vos données, votre version

Le bouton **Studio** de la démo web permet, sans écrire de code, de :

1. **Déposer un dataset** (`.txt`, `.md`, `.jsonl`, `.json`, `.csv`) : soit du texte juste (pour enrichir le modèle), soit des **paires faute → correction** `{"wrong": "…", "right": "…"}` (vos vraies fautes). Le Studio compte textes et tokens, mesure la part de mots connus du lexique, repère les mots nouveaux et signale les jeux trop petits ou douteux.
2. **Entraîner** une nouvelle version à partir d'une version existante : affinage du modèle de langage, enrichissement du lexique, réentraînement du juge. 20 % des paires (au moins 5) sont mises de côté pour l'évaluation et jamais apprises. La progression est suivie en direct (étapes, courbes de perte, temps restant) ; l'entraînement peut être arrêté.
3. **Comparer, activer, publier** : chaque entraînement crée une version candidate (jamais d'écrasement), évaluée sur les mêmes jeux que la version active. L'activation est refusée en cas de régression nette (plus de 3 points de phrases exactes perdues, ou plus de 3 points de phrases justes modifiées) sauf si on force. **Publier** prépare un dossier `studio/releases/vN/` (poids, lexique, tokenizer, fiche modèle `MODEL_CARD.md`, `SHA256SUMS`) et rend la version définitive.

**Rien n'est envoyé sur Internet** : publier = préparer le dossier ; le déposer sur Hugging Face, GitHub ou ailleurs reste une décision de l'utilisateur (voir [`docs/DONNEES.md`](docs/DONNEES.md) pour la licence des données). Tout est stocké dans `studio/` (ignoré par Git).

Limites : les jeux d'évaluation intégrés sont petits (70 + 300 phrases) ; sur un jeu de quelques dizaines de paires, les mesures « Vos paires » sont indicatives, pas probantes. Un entraînement occupe fortement la machine (≈ 1,5 s par pas de modèle de langage sur Apple M1 Pro) ; un autre entraînement en parallèle ralentit les deux et augmente l'usage du swap.

## Comment ça marche (en bref)

1. Des **règles** proposent des corrections candidates pour chaque mot suspect (accent, lettre manquante, homophone, accord, élision…). Aucune réécriture libre : le correcteur ne peut donc pas « inventer » du texte.
2. Deux petits transformers **jugent** chaque candidat : un modèle de langage français (entraîné sur Wikipédia) et un « juge » affiné pour estimer P(phrase juste | phrase fautive).
3. Une correction n'est appliquée que si le gain de plausibilité dépasse un seuil (coût de la faute + marge) : **sans gain net, on ne touche à rien**.
4. Quelques règles à haute confiance (`tu` + verbe sans -s, `aujourd'hui`…) s'appliquent sans passer par le juge.

Détails, essais qui ont échoué et choix : [`docs/METHODE.md`](docs/METHODE.md).

## Mesures

`python eval/bench.py --set <nom>` (jeux dans `eval/data/`). Poids : modèle de langage 20 000 pas + juge v4.

| Jeu | Phrases | Phrases exactes | Fautes corrigées | Corrections justes |
|---|---|---|---|---|
| `indep2` (écrit à la main, 57 phrases fautives + 13 justes) | 70 | 84 % | 86 % | 99 % |
| `dev` (fautes synthétiques, réglage) | 258 | 90 % | 95 % | 98 % |
| `clean` (phrases déjà justes) | 300 | 97 % laissées intactes | – | – |

À lire avec prudence :
- **70 phrases, c'est peu** : la marge d'erreur est large (plusieurs points).
- `indep2` a été écrit par l'auteur avec l'aide d'un assistant IA, pas par des locuteurs extérieurs, et ne reflète pas la distribution réelle des fautes.
- Plusieurs règles (apostrophes, accord avec `tu`) ont été ajoutées après avoir constaté des échecs à la main ; elles ne sont pas évaluées sur un jeu neuf. `dev` a servi au réglage : ses chiffres sont optimistes.
- Les jeux synthétiques (`dev`, `test`) sont fabriqués par le même générateur de fautes que celui de l'entraînement : ils mesurent surtout la fidélité à ce générateur.
- Un jeu de phrases **réelles** (fautes de vraies personnes) reste à constituer : c'est le test qui manque.

## Limites connues

- Grammaire **locale** seulement : les accords à longue distance, la concordance des temps, la ponctuation et les majuscules ne sont pas traités.
- Langue familière, SMS, noms propres rares et mots étrangers : fragile.
- « tu mange » (sans -s) et « j'ai mange » → « mangé » ne sont pas corrigés ; un mot valide mais faux dans le contexte (`ou`/`où` ambigu…) peut passer.
- Les suites proposées par le modèle sont souvent banales ou encyclopédiques (corpus = Wikipédia).
- Le modèle est petit (29,6 M de paramètres) : il ne « comprend » pas le texte.

## Reproduire l'entraînement

Prévoir plusieurs heures de calcul et ≈ 10 Go de disque. Détails des commandes : [`docs/METHODE.md`](docs/METHODE.md#reproduire).

```bash
python train/fetch_data.py --url <parquet Wikipédia FR> --name wiki_fr_03   # corpus → data/text/
python train/prepare.py --total-parts 151                                    # tokens → data/tok/
python train/train_lm.py --preset small --out runs/lm                        # modèle de langage
python train/export_weights.py runs/lm/ckpt.pt weights/lm.pt
python train/build_eval.py                                                   # lexique + jeux synthétiques
python train/train_judge.py --out runs/judge --steps 6000 --quot 0.35 --heavy 0.2 --multi 0.15 --agree 0.4 --apos 0.4
python train/export_weights.py runs/judge/ckpt.pt weights/judge.pt
```

## Tests

```bash
python -m unittest discover -s tests -v     # les tests avec poids sont ignorés si weights/ est vide
```

## Données et licences

Voir [`docs/DONNEES.md`](docs/DONNEES.md). Code : licence MIT (`LICENSE`). Les poids et le lexique dérivent de Wikipédia (CC BY-SA 3.0 / GFDL) : à lire avant toute redistribution.
