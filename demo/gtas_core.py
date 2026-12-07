"""Code partagé entre l'entraînement (train.py) et la démo live (demo.py).

Même logique que le notebook GTAS_mediapipe.ipynb : 33 landmarks MediaPipe 3D
-> features (positions normalisées + vitesses) -> classifieur (MLP ou CNN 1D).

Différence : tout est rééchantillonné à TARGET_FPS, pour que les vitesses aient
le même sens sur le dataset (THETIS, ~18 fps) et sur la webcam (~30 fps).
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

# 3 sorties indépendantes (sigmoïdes). Aucune sortie > 50 % = « neutre / ne sais pas ».
HEADS = ["forehand", "backhand", "overhead"]
# Geste absent de THETIS, appris seulement à partir des exemples enregistrés (touche R) : le modèle
# perso a alors une sortie de plus. Les modèles de la grille gardent les 3 gestes de tennis.
EXTRA_HEADS = ["victory"]
ALL_HEADS = HEADS + EXTRA_HEADS
HEADS_FR = {"forehand": "COUP DROIT", "backhand": "REVERS", "overhead": "SERVICE / SMASH", "victory": "VICTOIRE !"}
NEUTRAL = "neutre"
NEUTRAL_FR = "NEUTRE / NE SAIS PAS"
# Colonnes du labels.csv THETIS -> nos sorties (service et smash fusionnés : trop proches sans balle).
RAW_LABELS = ["forehand", "backhand", "service", "smash"]


def raw_to_heads(Y4):
    """(N, 4) forehand/backhand/service/smash -> (N, 3) forehand/backhand/overhead."""
    Y4 = np.asarray(Y4, np.float32)
    return np.stack([Y4[:, 0], Y4[:, 1], np.maximum(Y4[:, 2], Y4[:, 3])], axis=1)

TARGET_FPS = 18.0        # fps de référence (celui de la majorité des vidéos THETIS)
SMOOTH_SIGMA = 1.0       # lissage temporel, en images à TARGET_FPS

# MediaPipe : Y vers le bas, Z vers la caméra -> repère Y vers le haut.
MP_FLIP = np.array([1.0, -1.0, -1.0], np.float32)

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]
LEFT_IDX = {1, 2, 3, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31}
RIGHT_IDX = {4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32}


# --------------------------------------------------------------------------- #
# Mouvement : nettoyage, rééchantillonnage, features
# --------------------------------------------------------------------------- #
def gaussian_smooth_time(arr, sigma):
    """Lissage temporel qui tolère les trous (NaN) : convolution normalisée."""
    if sigma <= 0:
        return arr
    mask = np.isfinite(arr).astype(np.float32)
    filled = np.nan_to_num(arr, nan=0.0)
    num = gaussian_filter1d(filled, sigma, axis=0, mode="nearest")
    den = gaussian_filter1d(mask, sigma, axis=0, mode="nearest")
    out = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 1e-6)
    return out


def resample(lm, times, fps=TARGET_FPS):
    """Interpole une séquence (T, 33, 3) aux instants réguliers 1/fps.

    `times` = horodatage (secondes) de chaque image. Les images NaN sont ignorées.
    """
    lm = np.asarray(lm, np.float32)
    times = np.asarray(times, np.float64)
    ok = np.isfinite(lm).all(axis=(1, 2))
    lm, times = lm[ok], times[ok]
    if len(lm) < 2:
        return np.zeros((0, 33, 3), np.float32)
    t_new = np.arange(times[0], times[-1] + 1e-9, 1.0 / fps)
    flat = lm.reshape(len(lm), -1)
    out = np.empty((len(t_new), flat.shape[1]), np.float32)
    for j in range(flat.shape[1]):
        out[:, j] = np.interp(t_new, times, flat[:, j])
    return out.reshape(len(t_new), 33, 3)


def clean_clip(world_landmarks, fps):
    """Séquence brute du dataset (T, 33, 3) à `fps` -> (T', 33, 3) à TARGET_FPS, Y up."""
    lm = gaussian_smooth_time(np.asarray(world_landmarks, np.float32), SMOOTH_SIGMA)
    times = np.arange(len(lm)) / float(fps)
    return resample(lm, times) * MP_FLIP


UPPER_JOINTS = list(range(23))   # tête, épaules, coudes, poignets, mains (sans bassin ni jambes)


def features(lm, body="full"):
    """(T, 33, 3) -> (T, 198) : positions normalisées par la taille du torse + vitesses.

    body="upper" : seulement le haut du corps, centré sur le milieu des épaules et
    normalisé par la largeur d'épaules -> (T, 138). Marche sans voir les jambes.
    """
    lm = np.asarray(lm, np.float32)
    if body == "upper":
        center = (lm[:, 11] + lm[:, 12]) / 2
        scale = np.linalg.norm(lm[:, 11] - lm[:, 12], axis=-1).mean() + 1e-6
        lm = (lm[:, UPPER_JOINTS] - center[:, None]) / scale
    else:
        torso = np.linalg.norm(lm[:, 11] - lm[:, 23], axis=-1).mean() + 1e-6
        lm = lm / torso
    vel = np.zeros_like(lm)
    vel[1:] = lm[1:] - lm[:-1]
    feat = np.concatenate([lm, vel], axis=-1)
    return feat.reshape(len(feat), -1).astype(np.float32)


def aug_yaw(lm, deg):
    """Rotation autour de l'axe vertical = autre angle de caméra."""
    t = np.deg2rad(deg); c, s = np.cos(t), np.sin(t)
    x, y, z = lm[..., 0], lm[..., 1], lm[..., 2]
    return np.stack([x * c + z * s, y, -x * s + z * c], axis=-1).astype(np.float32)


# --------------------------------------------------------------------------- #
# Modèles
# --------------------------------------------------------------------------- #
def _mask(x, lengths):
    T = x.shape[1]
    return (torch.arange(T, device=x.device)[None, :] < lengths[:, None].to(x.device)).unsqueeze(-1)


class MLPClassifier(nn.Module):
    """MLP sur un résumé statistique de la séquence (moyenne, écart-type, min, max)."""
    def __init__(self, in_dim=198, hidden=128, n_out=4):
        super().__init__()
        self.fc1 = nn.Linear(4 * in_dim, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, n_out)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, lengths):
        mask = _mask(x, lengths)
        n = mask.sum(dim=1).clamp(min=1)
        mean = (x * mask).sum(dim=1) / n
        std = (((x - mean.unsqueeze(1)) ** 2 * mask).sum(dim=1) / n).sqrt()
        mn = x.masked_fill(~mask, float("inf")).amin(dim=1)
        mx = x.masked_fill(~mask, float("-inf")).amax(dim=1)
        h = torch.cat([mean, std, mn, mx], dim=1)
        h = self.dropout(F.relu(self.bn1(self.fc1(h))))
        h = self.dropout(F.relu(self.fc2(h)))
        return self.fc3(h)


class CNNClassifier(nn.Module):
    """Conv1D empilées (dilatation croissante) -> pooling masqué (mean+max) -> MLP."""
    def __init__(self, in_dim=198, hidden=128, n_out=4):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(in_dim, hidden, kernel_size=5, padding=2, dilation=1),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=8, dilation=4),
        ])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in self.convs])
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(hidden, n_out))
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, lengths):
        mask = _mask(x, lengths)                      # (B, T, 1)
        h = x.transpose(1, 2)                         # (B, C, T)
        for conv, bn in zip(self.convs, self.norms):
            h = self.dropout(F.relu(bn(conv(h))))
        h = h.transpose(1, 2)                         # (B, T, H)
        n = mask.sum(dim=1).clamp(min=1)
        mean = (h * mask).sum(dim=1) / n
        mx = h.masked_fill(~mask, float("-inf")).amax(dim=1)
        return self.head(torch.cat([mean, mx], dim=1))


MODELS = {"mlp": MLPClassifier, "cnn": CNNClassifier}


# --------------------------------------------------------------------------- #
# Sauvegarde / chargement d'un modèle entraîné
# --------------------------------------------------------------------------- #
def save_checkpoint(path, model, arch, hidden, mean, std, info, body="full", heads=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"arch": arch, "hidden": hidden, "body": body, "state": model.state_dict(),
                "mean": mean, "std": std, "heads": list(heads or HEADS), "fps": TARGET_FPS,
                "info": info}, path)


class Predictor:
    """Modèle entraîné + normalisation, prêt pour l'inférence sur une séquence."""
    def __init__(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model = MODELS[ck["arch"]](len(ck["mean"]), ck["hidden"], len(ck["heads"]))
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.mean, self.std = ck["mean"], ck["std"]
        self.heads = ck["heads"]
        self.info = ck.get("info", {})
        self.arch = ck["arch"]
        self.body = ck.get("body", "full")
        self.path = path
        self.n_weights = sum(x.numel() for x in self.model.parameters())
        self.ms = None                                # temps de calcul d'un geste, mesuré par measure()

    def measure(self, n=20):
        """Temps moyen (ms) pour classer un geste de 2 s : pour comparer les réseaux à l'écran."""
        import time
        lm = np.random.default_rng(0).normal(0, 0.3, (60, 33, 3)).astype(np.float32)
        self(lm)
        t0 = time.perf_counter()
        for _ in range(n):
            self(lm)
        self.ms = (time.perf_counter() - t0) / n * 1000
        return self.ms

    @torch.no_grad()
    def __call__(self, lm):
        """lm : (T, 33, 3) à TARGET_FPS, repère Y up -> probabilités (n_heads,)."""
        f = (features(lm, self.body) - self.mean) / self.std
        x = torch.as_tensor(f, dtype=torch.float32)[None]
        return torch.sigmoid(self.model(x, torch.tensor([len(f)])))[0].numpy()

    def attention(self, lm, k):
        """Ce que le réseau regarde pour la sortie k : gradient × entrée -> (T, 33) >= 0."""
        f = (features(lm, self.body) - self.mean) / self.std
        x = torch.as_tensor(f, dtype=torch.float32)[None].requires_grad_()
        logit = self.model(x, torch.tensor([len(f)]))[0, k]
        g = torch.autograd.grad(logit, x)[0]
        a = (g * x).abs()[0].detach().numpy()                 # (T, D), D = n points x 6
        a = a.reshape(len(f), -1, 6).sum(-1)
        out = np.zeros((len(f), 33), np.float32)
        out[:, :a.shape[1]] = a                               # haut du corps : les 23 premiers points
        return out


# --------------------------------------------------------------------------- #
# Caches : on « gèle » une partie du corps pour voir ce que le modèle utilise
# --------------------------------------------------------------------------- #
# Indices dans l'espace du modèle, c.-à-d. comme dans les vidéos THETIS (Kinect, en miroir) :
# le bras de la raquette d'un droitier y est le bras « gauche » de MediaPipe.
RACKET_ARM = [11, 13, 15, 17, 19, 21]
FREE_ARM = [12, 14, 16, 18, 20, 22]
LEGS = list(range(23, 33))
HEAD = list(range(11))
CACHES = [("aucun", []), ("bras de la raquette", RACKET_ARM), ("bras libre", FREE_ARM),
          ("les deux bras", RACKET_ARM + FREE_ARM), ("jambes", LEGS), ("tête", HEAD)]


def apply_cache(lm, joints):
    """Gèle les articulations `joints` à leur position moyenne : le modèle n'en voit plus le mouvement."""
    if not joints:
        return lm
    lm = np.array(lm, np.float32, copy=True)
    lm[:, joints] = lm[:, joints].mean(0, keepdims=True)
    return lm
