"""Entraîne un classifieur de gestes de tennis sur le dataset THETIS (landmarks MediaPipe).

Exemples :
  python train.py                          # MLP, tous les joueurs d'entraînement
  python train.py --arch cnn --players 5   # CNN avec seulement 5 joueurs
  python train.py --bench                  # plusieurs modèles x plusieurs quantités de données
                                           # -> models/*.pt + bench.csv + bench.png

Le split se fait PAR JOUEUR : les joueurs de test ne sont jamais vus à l'entraînement,
et ce sont toujours les mêmes, quelle que soit la quantité de données d'entraînement.
Les scores des différents modèles sont donc comparables.
"""
import argparse
import csv
import glob
import os
import re
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from gtas_core import (ALL_HEADS, EXTRA_HEADS, HEADS, MODELS, NEUTRAL, RAW_LABELS, TARGET_FPS, aug_yaw, clean_clip, features,
                       raw_to_heads, save_checkpoint)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data", "thetis")          # squelettes d'origine (MediaPipe heavy)
DATA_DIR_FULL = os.path.join(HERE, "data", "thetis_full")  # ré-extraits avec le MediaPipe de la démo


def default_data_dir():
    """Le dataset extrait avec le MediaPipe de la démo (extract.py) s'il existe, sinon l'original."""
    full = DATA_DIR_FULL
    if os.path.exists(full + "_cache.npz") or os.path.exists(os.path.join(full, "labels.csv")):
        return full
    return DATA_DIR
MODELS_DIR = os.path.join(HERE, "models")
PERSO_DIR = os.path.join(HERE, "data", "perso")   # exemples enregistrés avec la démo (touche R)
PERSO_LABELS = HEADS + EXTRA_HEADS + [NEUTRAL]    # neutre = aucun geste (que des 0) ; victoire : perso seulement
NEUTRAL_MIN_S = 0.8      # durée minimale d'attente (avant/après le geste) pour faire un exemple neutre
NEUTRAL_SPEED = 1.2      # vitesse des poignets (tailles de torse / s) sous laquelle on est « au calme »
PERSO_SHARE = 0.2                                 # part minimale des exemples perso dans l'entraînement
DATASET_URL = "https://drive.google.com/file/d/14985toxIs_pWDkwZbV1rWXgQYW8olmzg/view?usp=sharing"

N_TEST_PLAYERS = 10      # joueurs mis de côté pour l'évaluation (sur 55)
SPLIT_SEED = 0


# --------------------------------------------------------------------------- #
# Données
# --------------------------------------------------------------------------- #
def download_dataset(data_dir):
    import gdown
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(os.path.dirname(data_dir), "thetis.zip")
    if not os.path.exists(zip_path):
        print("Téléchargement du dataset (~900 Mo)...")
        gdown.download(DATASET_URL, zip_path, fuzzy=True)
    print("Extraction (seuls les .npz et labels.csv)...")
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith((".npz", "labels.csv")):
                z.extract(name, data_dir)


def calm_segments(lm):
    """Début et fin du clip où les poignets ne bougent pas (joueur en attente)."""
    torso = np.linalg.norm(lm[:, 11] - lm[:, 23], axis=-1).mean() + 1e-6
    speed = np.linalg.norm(np.diff(lm[:, [15, 16]], axis=0), axis=-1).max(1) / torso * TARGET_FPS
    moving = np.flatnonzero(speed >= NEUTRAL_SPEED)
    if len(moving) == 0:
        return [lm]
    return [seg for seg in (lm[:moving[0]], lm[moving[-1] + 2:]) if len(seg) >= NEUTRAL_MIN_S * TARGET_FPS]


def add_neutral(clips, Y, players):
    """Ajoute des exemples « neutre » (label 0, 0, 0) tirés des moments d'attente de THETIS.

    Chaque segment calme est rejoué en aller-retour pour durer ~3 s, comme une fenêtre live."""
    n_clips, n_Y, n_p = [], [], []
    target = int(3 * TARGET_FPS)
    for lm, p in zip(clips, players):
        for seg in calm_segments(lm):
            loop = np.concatenate([seg, seg[::-1]])
            n_clips.append(np.resize(loop, (target,) + seg.shape[1:]).astype(np.float32))
            n_p.append(p)
    return (list(clips) + n_clips, np.concatenate([Y, np.zeros((len(n_clips), Y.shape[1]), np.float32)]),
            np.concatenate([players, np.array(n_p, dtype=players.dtype)]))


def load_dataset(data_dir):
    """-> clips (liste de (T, 33, 3) à TARGET_FPS), Y (N, 3), joueurs (N,).

    Les exemples neutres (Y = 0, 0, 0) issus des temps d'attente sont inclus."""
    cache = os.path.normpath(data_dir) + "_cache.npz"       # ex. data/thetis_cache.npz
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return add_neutral(list(d["clips"]), raw_to_heads(d["Y"]), d["players"])

    labels = glob.glob(os.path.join(data_dir, "**", "labels.csv"), recursive=True)
    if not labels:
        download_dataset(data_dir)
        labels = glob.glob(os.path.join(data_dir, "**", "labels.csv"), recursive=True)
    index = {os.path.basename(p): p for p in glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True)}

    clips, Y, players = [], [], []
    with open(labels[0]) as f:
        rows = list(csv.DictReader(f))
    print(f"Lecture de {len(rows)} clips...")
    for row in rows:
        d = np.load(index[os.path.basename(row["path"])])
        lm = clean_clip(d["world_landmarks"], float(d["fps"]))
        if len(lm) < 10:
            continue
        clips.append(lm)
        Y.append([float(row[h]) for h in RAW_LABELS])
        players.append(int(re.match(r"p(\d+)_", os.path.basename(row["path"])).group(1)))
    Y, players = np.array(Y, np.float32), np.array(players)

    arr = np.empty(len(clips), dtype=object); arr[:] = clips
    np.savez(cache, clips=arr, Y=Y, players=players)      # labels bruts (4 colonnes) en cache
    return add_neutral(clips, raw_to_heads(Y), players)


def load_perso(perso_dir=PERSO_DIR):
    """Exemples enregistrés avec la démo : data/perso/<geste>/*.npz -> clips, Y (colonnes ALL_HEADS)."""
    clips, Y = [], []
    for label in PERSO_LABELS:
        folders = [label] + (["autre"] if label == NEUTRAL else [])     # "autre" = ancien nom
        for path in sorted(p for f in folders for p in glob.glob(os.path.join(perso_dir, f, "*.npz"))):
            lm = np.load(path)["world_landmarks"]       # déjà à TARGET_FPS, repère Y up
            if len(lm) >= 10:
                clips.append(lm.astype(np.float32))
                Y.append([float(label == h) for h in ALL_HEADS])
    return clips, np.array(Y, np.float32).reshape(-1, len(ALL_HEADS))


def count_perso(perso_dir=PERSO_DIR):
    n = {l: len(glob.glob(os.path.join(perso_dir, l, "*.npz"))) for l in PERSO_LABELS}
    n[NEUTRAL] += len(glob.glob(os.path.join(perso_dir, "autre", "*.npz")))
    return n


def split_players(players):
    """Joueurs de test (fixes) + joueurs d'entraînement dans un ordre aléatoire fixe."""
    uniq = np.unique(players)
    rng = np.random.default_rng(SPLIT_SEED)
    rng.shuffle(uniq)
    return list(uniq[N_TEST_PLAYERS:]), list(uniq[:N_TEST_PLAYERS])


class ClipDataset(Dataset):
    def __init__(self, clips, Y, idx, mean, std, augment, body="full"):
        self.clips, self.Y, self.idx, self.body = clips, Y, idx, body
        self.mean, self.std, self.augment = mean, std, augment

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        lm = self.clips[self.idx[k]]
        if self.augment:
            # Fenêtre aléatoire (70-100 % du clip) : imite la fenêtre glissante de la démo live.
            n = len(lm)
            w = np.random.randint(int(0.7 * n), n + 1)
            s = np.random.randint(0, n - w + 1)
            lm = lm[s:s + w]
            lm = aug_yaw(lm, np.random.uniform(-40, 40)) * np.random.uniform(0.9, 1.1)
        x = (features(lm, self.body) - self.mean) / self.std
        return torch.as_tensor(x), torch.as_tensor(self.Y[self.idx[k]])


def collate(batch):
    xs, ys = zip(*batch)
    return pad_sequence(xs, batch_first=True), torch.tensor([len(x) for x in xs]), torch.stack(ys)


# --------------------------------------------------------------------------- #
# Entraînement / évaluation
# --------------------------------------------------------------------------- #
def to_class(probs, threshold=0.5):
    """Probabilités (N, K) -> classe 0..K-1, ou K = neutre si aucune sortie ne dépasse le seuil."""
    probs = np.asarray(probs)
    return np.where(probs.max(1) >= threshold, probs.argmax(1), probs.shape[1])


@torch.no_grad()
def evaluate(model, loader, device):
    """Précision sur 4 classes : coup droit, revers, service/smash, neutre (comme dans la démo)."""
    model.eval()
    good = total = 0
    for x, L, t in loader:
        p = torch.sigmoid(model(x.to(device), L)).cpu().numpy()
        good += (to_class(p) == to_class(t.numpy())).sum()
        total += len(t)
    return good / max(total, 1)


def finetune(base_path, perso, out, steps=200, lr=1e-3, replay=800, batch=64, seed=0, progress=None):
    """Fine-tuning : on part d'un modèle déjà entraîné (base_path) au lieu de repartir de zéro.
    Un geste hors THETIS (victoire) avec des exemples ajoute un neurone de sortie, les autres poids sont
    gardés. Quelques centaines de pas sur les exemples perso, mélangés à des clips THETIS rejoués pour
    que le modèle n'oublie pas le tennis. La normalisation (mean, std) du modèle de départ est gardée."""
    torch.manual_seed(seed); np.random.seed(seed)
    ck = torch.load(base_path, map_location="cpu", weights_only=False)
    arch, hidden, body, mean, std = ck["arch"], ck["hidden"], ck.get("body", "full"), ck["mean"], ck["std"]
    base_heads = list(ck["heads"])
    clips, Y, players = load_dataset(default_data_dir())
    extra = [h for h in EXTRA_HEADS if perso[1][:, ALL_HEADS.index(h)].any()]
    heads = base_heads + [h for h in extra if h not in base_heads]
    perso_Y = perso[1][:, [ALL_HEADS.index(h) for h in heads]]
    Y = np.concatenate([Y, np.zeros((len(Y), len(heads) - Y.shape[1]), np.float32)], 1)

    model = MODELS[arch](len(mean), hidden, len(heads))
    state = dict(ck["state"])
    w_key, b_key = list(state)[-2:]                  # la dernière couche : une ligne par sortie
    new = model.state_dict()
    new[w_key][:len(base_heads)], new[b_key][:len(base_heads)] = state[w_key], state[b_key]
    new[b_key][len(base_heads):] = -3.0              # le nouveau neurone part de « non » (proba ~5 %)
    state[w_key], state[b_key] = new[w_key], new[b_key]
    model.load_state_dict(state)

    train_p, test_p = split_players(players)
    tr = [i for i, p in enumerate(players) if p in set(train_p)]
    te = [i for i, p in enumerate(players) if p in set(test_p)]
    rng = np.random.default_rng(seed)
    start = len(clips)
    all_clips, all_Y = list(clips) + list(perso[0]), np.concatenate([Y, perso_Y])
    n_perso = len(perso[0])
    replay_idx = list(rng.choice(tr, min(replay, len(tr)), replace=False))
    reps = max(1, int(np.ceil(0.5 * len(replay_idx) / max(n_perso, 1))))     # moitié perso, moitié THETIS
    idx = replay_idx + list(range(start, start + n_perso)) * reps
    loader = DataLoader(ClipDataset(all_clips, all_Y, idx, mean, std, True, body),
                        batch_size=batch, shuffle=True, collate_fn=collate, drop_last=True)
    test_loader = DataLoader(ClipDataset(all_clips, all_Y, te, mean, std, False, body), batch_size=256, collate_fn=collate)
    pos = all_Y[idx].sum(0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(idx) - pos) / np.maximum(pos, 1), dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    step = 0
    while step < steps:
        model.train()
        for x, L, t in loader:
            loss = criterion(model(x, L), t)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            step += 1
            if progress:
                progress(step / steps)
            if step >= steps:
                break
    acc = evaluate(model, test_loader, "cpu")
    info = dict(ck.get("info", {}))
    info.update({"test_acc": acc, "perso_clips": n_perso, "finetuned_from": os.path.basename(base_path)})
    save_checkpoint(out, model, arch, hidden, mean, std, info, body, heads)
    return acc


def train_one(clips, Y, players, arch="mlp", n_players=None, epochs=60, hidden=128,
              lr=2e-3, batch=64, seed=0, device="cpu", out=None, verbose=True,
              perso=None, progress=None, body="full"):
    """perso = (clips, Y) d'exemples perso, toujours ajoutés à l'entraînement.
    progress = fonction appelée avec l'avancement (0..1) à chaque epoch."""
    torch.manual_seed(seed); np.random.seed(seed)
    train_p, test_p = split_players(players)
    train_p = train_p[:n_players] if n_players is not None else train_p
    tr_idx = [i for i, p in enumerate(players) if p in set(train_p)]
    te_idx = [i for i, p in enumerate(players) if p in set(test_p)]
    n_perso, heads = 0, list(HEADS)
    if perso is not None and len(perso[0]):
        # Un geste hors THETIS (victoire) avec des exemples : une sortie de plus, à 0 pour tous les clips THETIS.
        extra = [h for h in EXTRA_HEADS if perso[1][:, ALL_HEADS.index(h)].any()]
        heads = list(HEADS) + extra
        cols = [ALL_HEADS.index(h) for h in heads]
        perso = (perso[0], perso[1][:, cols])
        Y = np.concatenate([Y, np.zeros((len(Y), len(extra)), np.float32)], 1)
        # Exemples perso ajoutés en fin de liste, et répétés pour peser au moins PERSO_SHARE.
        n_perso = len(perso[0])
        start = len(clips)
        clips, Y = list(clips) + list(perso[0]), np.concatenate([Y, perso[1]])
        reps = max(1, int(np.ceil(PERSO_SHARE * len(tr_idx) / n_perso)))
        tr_idx = tr_idx + list(range(start, start + n_perso)) * reps

    allf = np.concatenate([features(clips[i], body) for i in tr_idx])
    mean, std = allf.mean(0), allf.std(0) + 1e-6

    train_loader = DataLoader(ClipDataset(clips, Y, tr_idx, mean, std, True, body),
                              batch_size=batch, shuffle=True, collate_fn=collate, drop_last=len(tr_idx) > batch)
    test_loader = DataLoader(ClipDataset(clips, Y, te_idx, mean, std, False, body),
                             batch_size=256, collate_fn=collate)

    model = MODELS[arch](allf.shape[1], hidden, len(heads)).to(device)
    pos = Y[tr_idx].sum(0)
    pos_weight = torch.tensor((len(tr_idx) - pos) / np.maximum(pos, 1), dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    # Même nombre de pas de gradient quelle que soit la quantité de données
    # (~25 pas/epoch = tout le dataset) : avec peu de joueurs, on fait plus d'epochs.
    steps_per_epoch = max(1, len(train_loader))
    n_epochs = int(np.ceil(epochs * max(1.0, 25 / steps_per_epoch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=n_epochs * steps_per_epoch)

    t0 = time.time()
    for ep in range(n_epochs):
        model.train()
        for x, L, t in train_loader:
            if len(t) < 2:
                continue
            loss = criterion(model(x.to(device), L), t.to(device))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if progress:
            progress((ep + 1) / n_epochs)
        if verbose and (ep + 1) % max(1, n_epochs // 6) == 0:
            print(f"  epoch {ep + 1:4d}/{n_epochs}  loss {loss.item():.3f}  test {evaluate(model, test_loader, device):.3f}")

    acc = evaluate(model, test_loader, device)
    info = {"players": len(train_p), "clips": len(tr_idx), "test_players": len(test_p),
            "test_clips": len(te_idx), "test_acc": acc, "perso_clips": n_perso}
    if verbose:
        print(f"-> {arch.upper()} {body} | {len(train_p)} joueurs ({len(tr_idx)} clips) | "
              f"précision test {acc:.1%} ({len(te_idx)} clips, {len(test_p)} joueurs jamais vus) | {time.time() - t0:.0f}s")
    if out:
        save_checkpoint(out, model.cpu(), arch, hidden, mean, std, info, body, heads)
    return acc


# --------------------------------------------------------------------------- #
# Benchmark : précision en fonction de la quantité de données
# --------------------------------------------------------------------------- #
def plot_bench(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"mlp": "#2a78d6", "cnn": "#eb6834"}          # slots catégoriels 1 et 2
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
    for arch in ("mlp", "cnn"):
        r = [x for x in rows if x["arch"] == arch]
        if not r:
            continue
        ps = sorted({x["players"] for x in r})
        m = np.array([np.mean([x["acc"] for x in r if x["players"] == p]) for p in ps])
        ax.plot(ps, m * 100, color=colors[arch], lw=2, marker="o", ms=8,
                markeredgecolor="#fcfcfb", markeredgewidth=2, label=arch.upper())
        ax.annotate(f"{arch.upper()}  {m[-1]:.0%}", (ps[-1], m[-1] * 100), xytext=(8, 0),
                    textcoords="offset points", va="center", color="#333333", fontsize=10)
    ax.axhline(25, color="#999999", lw=1, ls="--")
    ax.text(1, 26.5, "hasard (1 chance sur 4)", color="#777777", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(sorted({x["players"] for x in rows}))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0, 100)
    ax.set_xlabel("Nombre de joueurs dans les données d'entraînement", color="#555555")
    ax.set_ylabel("Gestes bien reconnus (%)", color="#555555")
    ax.set_title("Plus de données = meilleure reconnaissance\n(test sur 10 joueurs jamais vus)",
                 color="#222222", loc="left", fontsize=12)
    ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors="#555555")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    print("Graphique :", path)


def bench(clips, Y, players, args, device):
    n_train = len(split_players(players)[0])
    sizes = [p for p in args.sizes if p < n_train] + [n_train]
    rows = []
    for arch in args.archs:
        for n in sizes:
            for seed in range(args.seeds):
                last = seed == 0
                suffix = "_haut" if args.body == "upper" else ""
                out = os.path.join(MODELS_DIR, f"{arch}_{n:02d}joueurs{suffix}.pt") if last else None
                print(f"\n=== {arch.upper()} - {n} joueurs - seed {seed} ===")
                acc = train_one(clips, Y, players, arch, n, args.epochs, args.hidden, args.lr,
                                seed=seed, device=device, out=out, body=args.body)
                rows.append({"arch": arch, "players": n, "seed": seed, "acc": acc})
    tag = "_haut" if args.body == "upper" else ""
    with open(os.path.join(MODELS_DIR, f"bench{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arch", "players", "seed", "acc"])
        w.writeheader(); w.writerows(rows)
    plot_bench(rows, os.path.join(MODELS_DIR, f"bench{tag}.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=default_data_dir(),
                    help="dossier du dataset (défaut : data/thetis_full si extrait, sinon data/thetis)")
    ap.add_argument("--arch", default="mlp", choices=list(MODELS))
    ap.add_argument("--players", type=int, default=None, help="nb de joueurs d'entraînement (défaut : tous)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default=None, help="fichier .pt de sortie")
    ap.add_argument("--body", default="full", choices=["full", "upper"],
                    help="upper = haut du corps seulement (pas besoin de voir les jambes)")
    ap.add_argument("--perso", action="store_true", help="ajouter les exemples enregistrés (data/perso)")
    ap.add_argument("--bench", action="store_true", help="entraîne une série de modèles")
    ap.add_argument("--archs", nargs="+", default=["mlp", "cnn"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[1, 2, 5, 10, 20])
    ap.add_argument("--seeds", type=int, default=1, help="répétitions par point du bench")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clips, Y, players = load_dataset(args.data)
    print(f"{len(clips)} clips, {len(np.unique(players))} joueurs, device={device}")
    os.makedirs(MODELS_DIR, exist_ok=True)

    if args.bench:
        bench(clips, Y, players, args, device)
    else:
        n = args.players if args.players is not None else len(split_players(players)[0])
        perso = load_perso() if args.perso else None
        suffix = ("_haut" if args.body == "upper" else "") + ("_perso" if args.perso else "")
        out = args.out or os.path.join(MODELS_DIR, f"{args.arch}_{n:02d}joueurs{suffix}.pt")
        train_one(clips, Y, players, args.arch, args.players, args.epochs, args.hidden, args.lr,
                  device=device, out=out, perso=perso, body=args.body)
        print("Modèle sauvegardé :", out)


if __name__ == "__main__":
    main()
