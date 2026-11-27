# Ortho ✨

<p align="center">
  <img src="app/logo.svg" alt="Symbole violet d’Ortho" width="72">
</p>

<p align="center">
  <strong>Le petit compagnon violet qui aide tes textes à trouver leur juste place.</strong><br>
  Corrige, écris, entraîne ton modèle — tout reste sur ta machine.
</p>

<p align="center">
  <img src="docs/captures/accueil.png" alt="L’accueil d’Ortho, son éditeur et le guide rapide" width="100%">
</p>

## Trois petits coups de pouce

- **Une relecture attentive** : Ortho repère des fautes d’orthographe et te propose des corrections que tu peux accepter ou refuser.
- **Un coup de plume** : pendant que tu écris, la suite proposée apparaît en gris. Appuie sur `Tab` si elle te plaît.
- **Un modèle à toi** : ajoute tes textes dans le Studio, entraîne une nouvelle version, puis compare-la avant de l’activer.

<p align="center">
  <img src="docs/captures/guide-rapide.png" alt="Le guide rapide : déposer ses textes, entraîner son modèle et préparer une version" width="100%">
</p>

## On se lance ?

Il te faut Python 3.10 ou plus récent, ainsi que les fichiers du modèle. Depuis la racine du projet :

```bash
python3 -m pip install -r requirements.txt
python3 app/server.py
```

Puis ouvre **http://127.0.0.1:8800/** dans ton navigateur.

> Les poids du modèle ne sont pas inclus dans le dépôt. Consulte [`weights/README.md`](weights/README.md) pour savoir où les placer avant le premier lancement.

## Tes textes restent chez toi 🔒

Ortho fonctionne en local : les textes saisis et les données du Studio ne sont pas envoyés sur Internet. Entraîner ou préparer une publication ne partage rien automatiquement.

## Petite note honnête

Ortho est un projet expérimental, pas un correcteur professionnel. Il peut manquer une faute ou proposer une correction à vérifier — garde ton œil humain dans la boucle !

## Pour les curieux

- [Comment Ortho fonctionne, ses limites et ses mesures](docs/METHODE.md)
- [D’où viennent les données et ce qu’il faut savoir avant de partager un modèle](docs/DONNEES.md)
- [Les fichiers du modèle](weights/README.md)
- [Licence du code](LICENSE)

<p align="center"><em>À toi les idées. Ortho surveille les coquilles. 💜</em></p>
