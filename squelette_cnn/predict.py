"""Analyse une ou plusieurs images de squelette / crâne et donne le type d'être vivant.

Exemples :
    python predict.py photo_crane.jpg
    python predict.py mes_images/ --top 3
    python predict.py radio.png --model resultats/modele.pt --seuil 0.6
"""

import argparse
from pathlib import Path

import torch
from PIL import Image

from donnees import transformations
from model import creer_modele, libelle

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def charger_modele(chemin, device):
    ckpt = torch.load(chemin, map_location=device)
    model = creer_modele(ckpt["arch"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["classes"], ckpt["img_size"]


def lister_images(chemins):
    for c in map(Path, chemins):
        if c.is_dir():
            yield from sorted(f for f in c.rglob("*") if f.suffix.lower() in EXTENSIONS)
        elif c.is_file():
            yield c
        else:
            print(f"Introuvable : {c}")


@torch.no_grad()
def predire(model, image_path, tf, device):
    img = Image.open(image_path).convert("RGB")  # radios en niveaux de gris -> RGB
    x = tf(img).unsqueeze(0).to(device)
    return torch.softmax(model(x), dim=1)[0].cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+", help="fichiers image ou dossiers")
    p.add_argument("--model", default="resultats/modele.pt")
    p.add_argument("--top", type=int, default=3, help="nombre de propositions affichées")
    p.add_argument("--seuil", type=float, default=0.5,
                   help="en dessous de cette confiance, le résultat est signalé incertain")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not Path(args.model).is_file():
        raise SystemExit(f"Modèle introuvable : {args.model}. Lancez d'abord : python train.py")
    model, classes, img_size = charger_modele(args.model, device)
    tf = transformations(img_size, entrainement=False)

    for chemin in lister_images(args.images):
        try:
            probas = predire(model, chemin, tf, device)
        except Exception as e:  # image corrompue, format non lu, etc.
            print(f"\n{chemin.name} : impossible de lire l'image ({e})")
            continue
        valeurs, indices = probas.topk(min(args.top, len(classes)))
        meilleure = classes[indices[0]]
        confiance = valeurs[0].item()

        print(f"\n{chemin.name}")
        verdict = libelle(meilleure).upper()
        if confiance < args.seuil:
            verdict += "  (incertain)"
        print(f"  => {verdict}  ({confiance:.1%})")
        for v, i in zip(valeurs.tolist(), indices.tolist()):
            barre = "#" * round(v * 30)
            print(f"     {libelle(classes[i]):<25} {v:6.1%} {barre}")


if __name__ == "__main__":
    main()
