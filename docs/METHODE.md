# Méthode

## Modèles

Deux transformers décodeurs (type GPT) **entraînés de zéro**, de même architecture : 8 couches, 8 têtes, dimension 512, contexte 512, vocabulaire de 8 192 tokens (BPE au niveau des octets), 29,6 M de paramètres, plongements d'entrée et de sortie partagés (`ortho/model.py`).

1. **Modèle de langage (LM)** : prédit le token suivant. 20 000 pas, 16 384 tokens par pas (lot 16 × accumulation 2 × 512), AdamW, pas d'apprentissage 6e-4 décroissant en cosinus. Corpus : un fichier parquet de Wikipédia française (141 M de tokens). Environ 8 h sur un Apple M1 Pro (≈ 11 000 tokens/s).
2. **Juge** : le LM affiné sur des exemples `Texte : <fautif>\nCorrection : <juste>` (perte calculée sur la partie « juste » seulement). Entraîné en plusieurs étapes successives (≈ 14 500 pas au total, pas d'apprentissage 1,2e-4 à 2e-4), chaque étape ajoutant un type de bruit : fautes de frappe/accents/homophones (v1), phrases à plusieurs fautes, phrases sans accents et français courant (v2), accord sujet-verbe avec `tu`/`ils` (v3), apostrophes oubliées (v4).

## Correction : candidats puis juge

`ortho/corrector.py` + `ortho/hybrid.py`.

1. **Candidats** (par règles, `Corrector.cands`) pour chaque mot : même mot sans accent / avec un autre accent, mot du lexique à une faute de frappe, groupes d'homophones (a/à/as, ou/où, son/sont, ces/ses…), formes d'accord et de conjugaison, élision oubliée (`leau` → `l'eau`), mot valide mais rare très proche d'un mot fréquent (`vielle` → `vieille`). Le lexique (`ortho/data/lexicon.json`, ≈ 4 Mo) compte les mots du corpus.
2. **Score** : pour chaque phrase candidate, `α · NLL_LM + β · NLL_juge` (α = 1,5 ; β = 1), où NLL_juge = −log P(phrase candidate | phrase fautive). Plus c'est bas, plus la phrase est plausible.
3. **Décision** : on applique la meilleure modification seulement si `gain = score(courant) − score(candidat) − coût[type] − marge[type] > 0`. Les coûts et marges sont dans `corrector.py` (`COST`, `MARGIN`) : une faute de frappe coûte peu, une réécriture d'accord beaucoup. On répète jusqu'à 6 fois par phrase. **Sans gain net, on ne touche à rien** : c'est ce qui limite la sur-correction.
4. **Règles à haute confiance**, appliquées sans le juge (`Corrector.forced`) : `tu` suivi d'un verbe sans -s (`tu va` → `tu vas`, `tu fasse` → `tu fasses`), `ils/elles` + verbe au singulier, et les mots à apostrophe interne `aujourd'hui` / `quelqu'un`, traités comme un seul bloc.
5. Les noms propres (majuscule hors début de phrase) sont protégés.

## Saisie assistée

- **Mot suivant** (texte finissant par un espace) : les 40 jetons les plus probables du LM, prolongés glouton sur quelques jetons jusqu'à un mot entier ; 3 suites au plus.
- **Mot en cours** : parmi les 40 mots les plus fréquents du lexique qui commencent par ce qui est tapé, classement par la vraisemblance du LM sur la phrase complétée ; les pourcentages sont relatifs à ces candidats.
- **Fautes en direct** : le correcteur ci-dessus sur les 800 derniers caractères, hors mot en cours de frappe ; chaque phrase corrigée est mise en cache.

## Ce qui n'a pas marché

- **Faire écrire la correction par le modèle** (génération directe) : il recopie mal la phrase (omet ou déforme des mots) et fait pire qu'un simple canal bruité. D'où l'architecture « les règles proposent, le modèle juge » : le modèle ne produit jamais de texte libre.
- **LM seul comme juge** : bon sur les accents et les fautes de frappe, mais il préfère souvent la forme fautive courante (`tu va`) : il fallait le juge entraîné, puis des règles ciblées.

## Évaluation

Protocole (`eval/bench.py`) : « phrase exacte » (la sortie égale la référence), rappel et précision par alignement mot à mot, et part de phrases justes modifiées (sur-correction). Jeux dans `eval/data/` :

- `synth_dev`, `synth_test` : fautes injectées par `ortho/noise.py` dans des phrases de Wikipédia provenant d'articles de validation (1 sur 100 par fichier, jamais vus à l'entraînement) ; `dev` sert au réglage.
- `clean_test` : 300 phrases justes.
- `indep_test` (92) et `indep2_test` (70) : phrases avec fautes réalistes écrites à la main pour le projet (avec l'aide d'un assistant IA). `indep_test` a été relu pour analyser les échecs ; `indep2_test` ne l'a pas été avant la mesure de la v2, puis a été remesuré une fois pour la v4. Les règles `tu`/apostrophe sont nées de cas trouvés à la main, pas de ces jeux.

Évolution sur `indep2` (phrases exactes / rappel / précision) : v1 73 % / 76 % / 94 % → v4 84 % / 86 % / 99 %. Sur l'ancien `indep` (v1) : 65 % / 67 % / 93 %.

## Reproduire

Pré-requis : ≈ 10 Go de disque libre (le swap du système peut en consommer beaucoup pendant l'entraînement : l'enregistrement des points de reprise est atomique pour ne jamais en perdre un).

1. **Corpus** : `python train/fetch_data.py --url <parquet> --name <nom>` télécharge par blocs reprenables et écrit `data/text/part_NNNN.jsonl` (1 000 textes par fichier). Le parquet est supprimé après extraction (`--keep` pour le garder). Avec `--kind books`, filtre pour des livres numérisés (voir `docs/DONNEES.md`).
2. **Tokens** : `python train/prepare.py --total-parts N` encode avec le tokenizer livré (`ortho/data/tokenizer.json`, réutilisé, jamais réappris).
3. **LM** : `python train/train_lm.py --preset small --out runs/lm` (reprise possible : `--resume` ; départ depuis des poids : `--init`, `--lr`). `--tag nom` ajoute des lignes `[nom] étape X/Y · loss …` faciles à suivre.
4. **Lexique et jeux synthétiques** : `python train/build_eval.py` (nécessite `data/text`). Les jeux écrits à la main sont livrés tels quels.
5. **Juge** : `python train/train_judge.py --init weights/lm.pt --out runs/judge --steps 6000 --quot 0.35 --heavy 0.2 --multi 0.15 --agree 0.4 --apos 0.4`. Options : `--quot` part de phrases du français courant générées par `ortho/quotidien.py`, `--heavy` phrases entièrement sans accents, `--multi` 3 à 5 fautes, `--agree` accord sujet-verbe cassé, `--apos` apostrophes oubliées.
6. **Export** : `python train/export_weights.py runs/<x>/ckpt.pt weights/<lm|judge>.pt`.

## Studio (pipeline d'entraînement intégré)

`ortho/studio.py` (stockage, datasets, versions, publication) et `train/pipeline.py` (exécution) ; l'interface est dans `app/index.html`, les routes dans `app/server.py`.

- **Datasets** : le texte est dédoublonné et filtré (au moins 40 caractères, 60 % de lettres), encodé avec le tokenizer livré ; 1 texte sur 20 sert de validation si le jeu en compte au moins 20. En dessous de 20 000 tokens, le jeu n'affine pas le modèle de langage (il enrichit seulement le lexique et le juge).
- **Pipeline** (un processus détaché, état dans `studio/jobs/<id>/status.json`) : *préparer* (phrases pour le juge ; paires séparées en entraînement / évaluation) → *modèle de langage* (`train_lm.py`, pas d'apprentissage 1e-4, nombre de pas ≈ 3 passes sur les tokens, entre 50 et 1 500 selon l'intensité) → *lexique* (comptages ajoutés) → *juge* (`train_judge.py`, 8e-5, mélange de phrases du jeu, de phrases générées par `quotidien.py` et de vraies paires) → *évaluer* (`indep2`, `clean` et les paires mises de côté) → version candidate.
- **Garde-fou d'activation** : refus si les phrases exactes sur `indep2` baissent de plus de 3 points, ou si les phrases justes modifiées (`clean`) augmentent de plus de 3 points ; l'utilisateur peut forcer.
- **Publication** : liens durs vers les poids (aucune copie), fiche modèle générée avec les mesures, sommes SHA-256 ; la version devient immuable (ni suppression, ni nouvelle publication).
