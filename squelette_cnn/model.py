"""Définition des modèles CNN pour classer des squelettes / crânes.

Deux familles :
  - "simple"  : un CNN écrit à la main (pédagogique, entraîné de zéro).
  - "resnet18", "resnet50", "efficientnet_b0" : CNN pré-entraînés sur ImageNet
    dont on remplace la dernière couche (transfer learning). C'est ce qu'il faut
    utiliser quand on a peu d'images (quelques centaines par classe).
"""

import torch.nn as nn
from torchvision import models

ARCHITECTURES = ("simple", "resnet18", "resnet50", "efficientnet_b0")

# Nom lisible de chaque classe (clé = nom du dossier dans data/).
LIBELLES = {
    "humain": "Humain",
    "mammifere": "Mammifère (non humain)",
    "oiseau": "Oiseau",
    "reptile": "Reptile",
    "amphibien": "Amphibien",
    "poisson": "Poisson",
}


def libelle(classe: str) -> str:
    return LIBELLES.get(classe, classe)


class CNNSimple(nn.Module):
    """CNN construit de zéro : 4 blocs (conv-conv-pool) puis un classifieur.

    Entrée  : image RGB 3 x H x W
    Bloc 1  : 3   -> 32  canaux, H/2
    Bloc 2  : 32  -> 64  canaux, H/4
    Bloc 3  : 64  -> 128 canaux, H/8
    Bloc 4  : 128 -> 256 canaux, H/16
    Pooling global -> vecteur de 256 -> Dropout -> Linéaire -> nb_classes
    """

    def __init__(self, nb_classes: int):
        super().__init__()

        def bloc(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            bloc(3, 32), bloc(32, 64), bloc(64, 128), bloc(128, 256)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, nb_classes)
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def creer_modele(arch: str, nb_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "simple":
        return CNNSimple(nb_classes)

    if arch == "resnet18":
        poids = models.ResNet18_Weights.DEFAULT if pretrained else None
        m = models.resnet18(weights=poids)
        m.fc = nn.Linear(m.fc.in_features, nb_classes)
        return m

    if arch == "resnet50":
        poids = models.ResNet50_Weights.DEFAULT if pretrained else None
        m = models.resnet50(weights=poids)
        m.fc = nn.Linear(m.fc.in_features, nb_classes)
        return m

    if arch == "efficientnet_b0":
        poids = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_b0(weights=poids)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, nb_classes)
        return m

    raise ValueError(f"Architecture inconnue : {arch}. Choix : {ARCHITECTURES}")


def nom_tete(arch: str) -> str:
    """Préfixe des paramètres de la dernière couche (celle qu'on entraîne seule au début)."""
    return {"resnet18": "fc", "resnet50": "fc", "efficientnet_b0": "classifier"}.get(arch, "")


def geler_backbone(model: nn.Module, arch: str, geler: bool) -> None:
    """Gèle (ou dégèle) tout le réseau sauf la tête de classification."""
    tete = nom_tete(arch)
    if not tete:  # le CNN simple s'entraîne toujours en entier
        return
    for nom, p in model.named_parameters():
        p.requires_grad = (not geler) or nom.startswith(tete)
