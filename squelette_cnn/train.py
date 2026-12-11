"""Entraîne un CNN à reconnaître le type d'être vivant à partir d'images de squelettes / crânes.

Exemples :
    python train.py                                  # ResNet18 pré-entraîné, données dans data/
    python train.py --arch efficientnet_b0 --epochs 30
    python train.py --arch simple --epochs 60        # CNN maison entraîné de zéro
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from donnees import charger_datasets, compter_par_classe
from model import ARCHITECTURES, creer_modele, geler_backbone, libelle, nom_tete


def lire_arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data", help="dossier des images (défaut : data)")
    p.add_argument("--arch", default="resnet18", choices=ARCHITECTURES)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--freeze-epochs", type=int, default=3,
                   help="époques où seule la dernière couche est entraînée (modèles pré-entraînés)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--val-split", type=float, default=0.2, help="part des images gardées pour la validation")
    p.add_argument("--patience", type=int, default=8, help="arrêt si pas d'amélioration pendant N époques")
    p.add_argument("--no-pretrained", action="store_true", help="ne pas télécharger les poids ImageNet")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="resultats", help="dossier de sortie (modèle, courbes, matrice)")
    return p.parse_args()


def choisir_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def creer_optimiseur(model, arch, lr, nb_epoques):
    """Dernière couche au taux lr, reste du réseau pré-entraîné 10x plus lentement."""
    tete = nom_tete(arch)
    if tete:
        corps = [p for n, p in model.named_parameters() if not n.startswith(tete)]
        tete_p = [p for n, p in model.named_parameters() if n.startswith(tete)]
        groupes = [{"params": corps, "lr": lr * 0.1}, {"params": tete_p, "lr": lr}]
    else:
        groupes = [{"params": list(model.parameters()), "lr": lr}]
    opt = torch.optim.AdamW(groupes, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, nb_epoques))
    return opt, sched


def executer_epoque(model, loader, critere, device, optimiseur=None):
    entrainement = optimiseur is not None
    model.train(entrainement)
    somme_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(entrainement):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            sorties = model(x)
            loss = critere(sorties, y)
            if entrainement:
                optimiseur.zero_grad()
                loss.backward()
                optimiseur.step()
            somme_loss += loss.item() * y.size(0)
            correct += (sorties.argmax(1) == y).sum().item()
            total += y.size(0)
    return somme_loss / total, correct / total


@torch.no_grad()
def matrice_confusion(model, loader, nb_classes, device):
    model.eval()
    m = torch.zeros(nb_classes, nb_classes, dtype=torch.long)
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        for vrai, p in zip(y, pred):
            m[vrai, p] += 1
    return m


def afficher_rapport(m, classes):
    largeur = max(len(c) for c in classes) + 2
    print("\nMatrice de confusion (lignes = vraie classe, colonnes = prédiction) :")
    print(" " * largeur + "".join(f"{c[:8]:>9}" for c in classes))
    for i, c in enumerate(classes):
        print(f"{c:<{largeur}}" + "".join(f"{v:>9}" for v in m[i].tolist()))

    print(f"\n{'classe':<{largeur}}{'précision':>10}{'rappel':>10}{'images':>8}")
    for i, c in enumerate(classes):
        tp = m[i, i].item()
        precision = tp / max(1, m[:, i].sum().item())
        rappel = tp / max(1, m[i].sum().item())
        print(f"{c:<{largeur}}{precision:>10.2%}{rappel:>10.2%}{m[i].sum().item():>8}")


def sauver_graphiques(historique, m, classes, dossier):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib absent : pas de graphiques)")
        return

    ep = [h["epoque"] for h in historique]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(ep, [h["train_loss"] for h in historique], label="train")
    a1.plot(ep, [h["val_loss"] for h in historique], label="validation")
    a1.set_title("Perte"); a1.set_xlabel("époque"); a1.legend()
    a2.plot(ep, [h["train_acc"] for h in historique], label="train")
    a2.plot(ep, [h["val_acc"] for h in historique], label="validation")
    a2.set_title("Précision"); a2.set_xlabel("époque"); a2.legend()
    fig.tight_layout()
    fig.savefig(dossier / "courbes.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(1.2 * len(classes) + 2, 1.2 * len(classes) + 1))
    ax.imshow(m, cmap="Blues")
    noms = [libelle(c) for c in classes]
    ax.set_xticks(range(len(classes)), noms, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), noms)
    ax.set_xlabel("prédiction"); ax.set_ylabel("vraie classe")
    seuil = m.max().item() / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            v = m[i, j].item()
            ax.text(j, i, v, ha="center", va="center", color="white" if v > seuil else "black")
    fig.tight_layout()
    fig.savefig(dossier / "matrice_confusion.png", dpi=120)
    plt.close(fig)


def main():
    args = lire_arguments()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choisir_device()
    # ---------- Données ----------
    ds_train, ds_val, classes = charger_datasets(args.data, args.img_size, args.val_split, args.seed)
    sortie = Path(args.out)
    sortie.mkdir(parents=True, exist_ok=True)
    n_train = compter_par_classe(ds_train, classes)
    n_val = compter_par_classe(ds_val, classes)
    print(f"Appareil : {device}")
    print(f"{len(classes)} classes trouvées :")
    for c, a, b in zip(classes, n_train, n_val):
        print(f"  - {libelle(c):<25} train={a:<5} val={b}")

    train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, drop_last=len(ds_train) > args.batch_size,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, persistent_workers=args.workers > 0)

    # Classes déséquilibrées -> on donne plus de poids aux classes rares.
    total = sum(n_train)
    poids = torch.tensor([total / (len(classes) * max(1, n)) for n in n_train], dtype=torch.float)
    critere_train = nn.CrossEntropyLoss(weight=poids.to(device), label_smoothing=0.1)
    critere_val = nn.CrossEntropyLoss()

    # ---------- Modèle ----------
    pretrained = not args.no_pretrained and args.arch != "simple"
    model = creer_modele(args.arch, len(classes), pretrained=pretrained).to(device)
    nb_params = sum(p.numel() for p in model.parameters())
    print(f"Modèle : {args.arch} ({nb_params / 1e6:.1f} M paramètres, pré-entraîné={pretrained})\n")

    epoques_gel = min(args.freeze_epochs, args.epochs) if pretrained else 0
    phases = [("gel", epoques_gel), ("complet", args.epochs - epoques_gel)]

    historique, sans_progres, epoque = [], 0, 0
    meilleure_acc, meilleure_loss = -1.0, float("inf")
    chemin_modele = sortie / "modele.pt"

    for phase, nb in phases:
        if nb <= 0:
            continue
        geler_backbone(model, args.arch, geler=(phase == "gel"))
        if phase == "gel":
            print(f"--- Phase 1 : seule la dernière couche apprend ({nb} époques) ---")
        elif epoques_gel:
            print(f"--- Phase 2 : tout le réseau apprend ({nb} époques) ---")
        optimiseur, scheduler = creer_optimiseur(model, args.arch, args.lr, nb)

        for _ in range(nb):
            epoque += 1
            t0 = time.time()
            tl, ta = executer_epoque(model, train_loader, critere_train, device, optimiseur)
            vl, va = executer_epoque(model, val_loader, critere_val, device)
            scheduler.step()
            historique.append({"epoque": epoque, "train_loss": tl, "train_acc": ta,
                               "val_loss": vl, "val_acc": va})

            marque = ""
            # Meilleur = plus haute précision ; à égalité, plus faible perte.
            if va > meilleure_acc or (va == meilleure_acc and vl < meilleure_loss):
                meilleure_acc, meilleure_loss = va, vl
                sans_progres, marque = 0, "  <- meilleur, sauvegardé"
                torch.save({"arch": args.arch, "classes": classes, "img_size": args.img_size,
                            "state_dict": model.state_dict(), "val_acc": va, "epoque": epoque},
                           chemin_modele)
            else:
                sans_progres += 1
            print(f"Époque {epoque:>3}/{args.epochs} | train loss {tl:.3f} acc {ta:.1%} | "
                  f"val loss {vl:.3f} acc {va:.1%} | {time.time() - t0:.0f}s{marque}")

            if phase == "complet" and sans_progres >= args.patience and epoque < args.epochs:
                print(f"Arrêt anticipé : pas de progrès depuis {args.patience} époques.")
                break

    # ---------- Bilan ----------
    meilleur = torch.load(chemin_modele, map_location=device)
    model.load_state_dict(meilleur["state_dict"])
    m = matrice_confusion(model, val_loader, len(classes), device)
    print(f"\nMeilleure précision en validation : {meilleure_acc:.1%} (époque {meilleur['epoque']})")
    afficher_rapport(m, classes)

    (sortie / "historique.json").write_text(json.dumps(historique, indent=2), encoding="utf-8")
    sauver_graphiques(historique, m, classes, sortie)
    print(f"\nModèle enregistré dans : {chemin_modele}")
    print(f"Courbes et matrice de confusion dans : {sortie}/")


if __name__ == "__main__":
    main()
