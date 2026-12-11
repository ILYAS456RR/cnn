"""Chargement des images et augmentation de données."""

import random
from collections import Counter, defaultdict
from pathlib import Path

from torch.utils.data import Subset
from torchvision import datasets, transforms

# Normalisation ImageNet (nécessaire pour les modèles pré-entraînés).
MOYENNE = [0.485, 0.456, 0.406]
ECART_TYPE = [0.229, 0.224, 0.225]


def transformations(img_size: int, entrainement: bool):
    if entrainement:
        # Augmentations réalistes pour des photos / radios d'os :
        # cadrage, symétrie, petite rotation, lumière, passage en niveaux de gris.
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            transforms.RandomGrayscale(p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(MOYENNE, ECART_TYPE),
        ])
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(MOYENNE, ECART_TYPE),
    ])


def _image_folder(racine: Path, tf):
    try:
        return datasets.ImageFolder(str(racine), transform=tf)
    except FileNotFoundError as e:
        raise SystemExit(
            f"\nErreur de données dans '{racine}' :\n  {e}\n"
            "Chaque sous-dossier (= une classe) doit contenir au moins une image "
            "(.jpg, .png, .bmp, .tif, .webp). Supprimez les dossiers de classes vides."
        ) from None


def _split_stratifie(cibles, ratio_val: float, seed: int):
    """Sépare les indices en train/val en gardant la même proportion par classe."""
    rng = random.Random(seed)
    par_classe = defaultdict(list)
    for i, c in enumerate(cibles):
        par_classe[c].append(i)
    idx_train, idx_val = [], []
    for c, idx in par_classe.items():
        if len(idx) < 2:
            raise SystemExit(f"La classe n°{c} n'a qu'une image : il en faut au moins 2.")
        rng.shuffle(idx)
        n_val = min(max(1, round(len(idx) * ratio_val)), len(idx) - 1)
        idx_val += idx[:n_val]
        idx_train += idx[n_val:]
    return idx_train, idx_val


def charger_datasets(dossier: str, img_size: int, ratio_val: float, seed: int):
    """Renvoie (dataset_train, dataset_val, classes).

    Deux organisations acceptées :
      data/train/<classe>/*.jpg  +  data/val/<classe>/*.jpg   (split manuel)
      data/<classe>/*.jpg                                     (split automatique)
    """
    racine = Path(dossier)
    tf_train = transformations(img_size, True)
    tf_val = transformations(img_size, False)

    if (racine / "train").is_dir():
        racine_train = racine / "train"
        if (racine / "val").is_dir():
            ds_train = _image_folder(racine_train, tf_train)
            ds_val = _image_folder(racine / "val", tf_val)
            if ds_val.classes != ds_train.classes:
                raise SystemExit("Les classes de train/ et val/ ne correspondent pas.")
            return ds_train, ds_val, ds_train.classes
    else:
        racine_train = racine

    # Même dossier lu deux fois : une version augmentée (train), une non (val).
    base_train = _image_folder(racine_train, tf_train)
    base_val = _image_folder(racine_train, tf_val)
    idx_train, idx_val = _split_stratifie(base_train.targets, ratio_val, seed)
    return Subset(base_train, idx_train), Subset(base_val, idx_val), base_train.classes


def cibles(ds):
    """Liste des étiquettes d'un ImageFolder ou d'un Subset d'ImageFolder."""
    if isinstance(ds, Subset):
        return [ds.dataset.targets[i] for i in ds.indices]
    return list(ds.targets)


def compter_par_classe(ds, classes):
    compte = Counter(cibles(ds))
    return [compte.get(i, 0) for i in range(len(classes))]
