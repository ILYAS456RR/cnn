"]# Squelette CNN — reconnaître le type d'être vivant à partir d'un crâne / squelette

Un réseau de neurones convolutif (CNN) qui regarde une image de squelette ou de crâne
(photo, radio, rendu de scan 3D) et dit s'il s'agit d'un **humain, mammifère, oiseau,
reptile, amphibien ou poisson**.

## Fichiers

| Fichier | Rôle |
|---|---|
| `model.py` | Les architectures : un CNN maison (`simple`) et des CNN pré-entraînés (`resnet18`, `resnet50`, `efficientnet_b0`) |
| `donnees.py` | Lecture des images, séparation train/validation, augmentation de données |
| `train.py` | Entraînement, sauvegarde du meilleur modèle, matrice de confusion, courbes |
| `predict.py` | Analyse de nouvelles images |
| `data/` | Un sous-dossier par classe, à remplir avec vos images |

## Installation

```powershell
pip install -r requirements.txt
```

Avec une carte graphique NVIDIA, installez PyTorch avec CUDA (voir pytorch.org) : l'entraînement sera 10 à 50 fois plus rapide.

## 1. Préparer les images

Mettez les images dans le dossier de leur classe :

```
data/
  humain/      crane_001.jpg, crane_002.jpg, ...
  mammifere/   chien_crane.jpg, cheval_squelette.png, ...
  oiseau/
  reptile/
  amphibien/
  poisson/
```

- Le **nom du dossier = le nom de la classe**. Vous pouvez en ajouter (ex. `dinosaure/`) ou en
  supprimer : le modèle s'adapte tout seul. Un dossier vide provoque une erreur, supprimez-le.
- Formats : `.jpg .png .bmp .tif .webp`. Les radios en niveaux de gris sont acceptées.
  Les fichiers DICOM (`.dcm`) doivent d'abord être convertis en PNG.
- Le script garde automatiquement 20 % des images pour la validation. Pour choisir vous-même,
  utilisez `data/train/<classe>/` et `data/val/<classe>/`.

**Combien d'images ?** Visez au moins 100 à 200 images par classe, et un nombre à peu près
égal entre les classes. Avec moins, ça marche quand même grâce au transfer learning, mais les
résultats seront fragiles.

**Où en trouver ?** (vérifiez toujours la licence de chaque image)
- Wikimedia Commons : catégories du type « Skulls of … », « Skeletons of … »
- Smithsonian Open Access : photos de collections de muséums
- MorphoSource et DigiMorph : scans 3D / scanners de crânes (faites des captures sous plusieurs angles)
- Kaggle : cherchez « animal skull » ou « skeleton »
- Vos propres photos (musée, faculté de biologie, os trouvés)

**Piège à éviter :** si tous les crânes humains sont des radios et tous les crânes de poissons
des photos de musée, le CNN apprendra « radio = humain » au lieu de regarder les os. Mélangez
les types d'images (photo, radio, fond, angle) **dans chaque classe**.

## 2. Entraîner

```powershell
python train.py
```

Par défaut : ResNet18 pré-entraîné sur ImageNet (télécharge environ 45 Mo de poids au premier lancement),
25 époques. Le meilleur modèle est enregistré dans `resultats/modele.pt`, avec
`courbes.png`, `matrice_confusion.png` et `historique.json`.

Options utiles :

```powershell
python train.py --arch efficientnet_b0 --epochs 40
```
```powershell
python train.py --arch simple --epochs 80 --lr 3e-3
```
```powershell
python train.py --batch-size 16 --img-size 192
```

| Option | Défaut | Effet |
|---|---|---|
| `--arch` | `resnet18` | `simple` = CNN écrit à la main, entraîné de zéro (il faut beaucoup d'images) |
| `--epochs` | 25 | nombre de passages sur les données |
| `--freeze-epochs` | 3 | au début, seule la dernière couche apprend (stabilise le transfer learning) |
| `--patience` | 8 | arrêt anticipé si la validation ne progresse plus |
| `--val-split` | 0.2 | part des images réservée à la validation |
| `--no-pretrained` | — | pas de poids ImageNet (déconseillé sauf test hors ligne) |

## 3. Prédire

```powershell
python predict.py mon_crane.jpg
```
```powershell
python predict.py dossier_images\ --top 3 --seuil 0.6
```

Exemple de sortie :

```
crane_inconnu.jpg
  => REPTILE  (91.3%)
     Reptile                    91.3% ###########################
     Amphibien                   5.2% ##
     Oiseau                      2.1% #
```

Si la confiance est sous le seuil (`--seuil`, 0.5 par défaut), le résultat est marqué *(incertain)*.

## Comment ça marche

1. **Convolutions** : des filtres 3x3 glissent sur l'image et détectent des motifs (bords, puis
   formes d'os, orbites, dents, mâchoires…). Plus on va loin dans le réseau, plus les motifs sont complexes.
2. **Pooling** : réduit la taille de l'image à chaque bloc pour garder l'essentiel.
3. **Classifieur** : une couche linéaire transforme les caractéristiques en un score par classe,
   puis un softmax donne des probabilités.
4. **Transfer learning** : ResNet / EfficientNet ont déjà appris à « voir » sur 1,2 million
   d'images. On remplace juste leur dernière couche par une couche à 6 sorties et on les
   réentraîne sur les squelettes. C'est ce qui permet d'avoir de bons résultats avec peu d'images.
5. **Augmentation** : à chaque époque, les images sont recadrées, tournées, retournées et
   éclaircies au hasard, pour que le modèle ne mémorise pas les photos.
6. **Poids de classes** : les classes avec peu d'images comptent plus dans la perte, pour que le
   modèle ne les ignore pas.

Remarque : biologiquement, l'humain est un mammifère. Ici « mammifère » veut dire
« mammifère non humain » pour pouvoir distinguer les deux.
