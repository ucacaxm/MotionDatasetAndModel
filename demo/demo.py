"""Démo live : on se filme, l'app reconnaît le geste de tennis.

Webcam -> MediaPipe (33 points 3D) -> fenêtre des dernières secondes -> classifieur.
Un geste est détecté quand les poignets accélèrent puis ralentissent : on classe
alors les dernières secondes de mouvement et on affiche le résultat en grand.
Si les jambes ne sont pas visibles, la démo passe automatiquement sur un modèle
« haut du corps » (s'il a été entraîné : python train.py --body upper).

Au démarrage : le menu des étapes du parcours (voir parcours.py). M : revenir au menu.

Touches pendant les étapes 4 et 5 :
  1..9    quantité de données : modèle entraîné avec 1, 2, 5... joueurs
  TAB     changer de classifieur : MLP <-> CNN 1D
  ESPACE  mode « compte à rebours » : 3, 2, 1, on fait son geste, résultat
  R       enregistrer un exemple (on choisit le geste, puis 3, 2, 1 et 3 s de geste)
  T       entraîner un modèle avec THETIS + les exemples enregistrés (~30 s)
  0       utiliser ce modèle « perso »
  C       mode continu : la confiance du modèle est recalculée en permanence
  X       « ce que voit l'ordinateur » : l'image en nombres (+ / - : taille des cases)
  K       cacher une partie du corps au modèle (bras de la raquette, bras libre, jambes...)
  V       jeu « Soyez le classifieur » : la salle devine le geste d'après le squelette
  P       photo + explication pas à pas : comment un CNN trouve le squelette
  G       mode gaucher (miroir du squelette)
  H       afficher / masquer l'aide
  S       afficher / masquer le squelette
  F       plein écran
  Q, ÉCHAP, M retour au menu (Q dans le menu : quitter)

Exemples :
  python demo.py
  python demo.py --camera 1 --pose lite
  python demo.py --video ma_video.mp4      # sans webcam (secours)
"""
import argparse
import collections
import glob
import os
import shutil
import threading
import time
import urllib.request

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageDraw, ImageFont

import train
from explain import Explainer
from parcours import CARDS, Essai, Menu, PhotoStage, VideoCNN, VideoCNNStage, VideoStrip, draw_attention, draw_card, draw_movement, make_attention
from quiz import Quiz
from gtas_core import (CACHES, HEADS, HEADS_FR, NEUTRAL, NEUTRAL_FR, LEFT_IDX, apply_cache, MP_FLIP, POSE_CONNECTIONS, RIGHT_IDX,
                       TARGET_FPS, Predictor, gaussian_smooth_time, resample)

HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURE_DIR = os.path.join(HERE, "captures")
POSE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_{0}/float16/latest/pose_landmarker_{0}.task"

WINDOW_S = 4.0           # durée de mouvement donnée au classifieur (~ durée des clips THETIS)
SPEED_ON = 2.5           # vitesse des poignets (en tailles de torse / s) qui démarre un geste
SPEED_OFF = 1.2          # ... et en dessous de laquelle le geste est fini
MIN_GESTURE_S = 0.25     # geste trop bref = bruit
MAX_GESTURE_S = 3.0      # qui ne s'arrête jamais de bouger obtient quand même une réponse
CALM_S = 0.4             # le geste est fini quand les poignets sont calmes depuis CALM_S
RESULT_HOLD_S = 4.0      # durée d'affichage du résultat
VIEW_HOLD_S = 0.8         # un bras ou un genou qui sort du champ le temps d'un geste ne coupe rien
MIN_CONF = 0.5           # en dessous : « geste non reconnu »
COUNTDOWN_S, RECORD_S = 3, 3.0
MIN_VISIBILITY = 0.5     # en dessous, MediaPipe devine le point au lieu de le voir
FRAME_JOINTS = [11, 12, 23, 24, 25, 26]   # épaules, hanches, genoux : doivent être vus
ARM_JOINTS = [13, 14, 15, 16]             # coudes, poignets : souvent cachés par le corps
                                          # pendant le geste -> on exige seulement qu'ils soient dans l'image
DRAW_VISIBILITY = 0.3
OTHER_LABEL = (NEUTRAL_FR, (200, 200, 200))
LABEL_FR = {**HEADS_FR, NEUTRAL: "NEUTRE"}
LIVE_PERIOD_S = 0.2      # mode continu : on reclasse la fenêtre glissante toutes les 0,2 s
UPPER_JOINTS_2D = [11, 12]                # mode haut du corps : épaules vues, bras dans l'image

# Couleurs (BGR pour OpenCV, RGB pour PIL)
GESTURE_RGB = {"forehand": (42, 120, 214), "backhand": (235, 104, 52), "overhead": (27, 175, 122),
               "victory": (235, 190, 40)}
LEFT_BGR, RIGHT_BGR, TRUNK_BGR = (214, 120, 42), (52, 104, 235), (230, 230, 230)
HIDDEN_BGR = (70, 70, 70)

# Miroir gauche <-> droite des 33 points (mode gaucher).
MIRROR_IDX = list(range(33))
for a, b in zip(sorted(LEFT_IDX), sorted(RIGHT_IDX)):
    MIRROR_IDX[a], MIRROR_IDX[b] = b, a


def mirror(lm):
    out = lm[..., MIRROR_IDX, :].copy()
    out[..., 0] *= -1
    return out


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
def pose_model_path(kind):
    path = os.path.join(HERE, f"pose_landmarker_{kind}.task")
    if not os.path.exists(path):
        print(f"Téléchargement du modèle MediaPipe ({kind})...")
        urllib.request.urlretrieve(POSE_URL.format(kind), path)
    return path


def make_landmarker(kind):
    opts = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=pose_model_path(kind)),
        running_mode=mp_vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
    return mp_vision.PoseLandmarker.create_from_options(opts)


def load_models(models_dir):
    """-> {arch: {nb_joueurs: Predictor}} pour le corps entier, idem pour le haut du corps"""
    models, upper = {}, {}
    for path in sorted(glob.glob(os.path.join(models_dir, "*.pt"))):
        p = Predictor(path)
        if p.info.get("perso_clips"):               # modèle perso : touche 0, pas dans la grille
            continue
        grid = upper if p.body == "upper" else models   # haut du corps : choisi automatiquement
        grid.setdefault(p.arch, {})[p.info.get("players", 0)] = p
    if not models and not upper:
        raise SystemExit(f"Aucun modèle dans {models_dir} : lancer d'abord  python train.py")
    for arch in sorted(models):
        print(f"  {arch.upper()} : " + ", ".join(f"{n} joueur(s) {p.info.get('test_acc', 0):.0%}"
                                                for n, p in sorted(models[arch].items())))
    for arch in sorted(upper):
        print(f"  {arch.upper()} haut du corps : " + ", ".join(f"{n} joueur(s) {p.info.get('test_acc', 0):.0%}"
                                                              for n, p in sorted(upper[arch].items())))
    return models, upper


def fr_int(n):
    return f"{n:,}".replace(",", " ")


def describe(p):
    i = p.info
    perso = f" + {i['perso_clips']} exemples à vous" if i.get("perso_clips") else ""
    body = " (haut du corps)" if p.body == "upper" else ""
    kind = "CNN 1D" if p.arch == "cnn" else p.arch.upper()
    return (f"{kind}{body}  |  {fr_int(p.n_weights)} poids  |  {i.get('players', '?')} joueur(s){perso}  |  "
            f"{i.get('test_acc', 0):.0%} sur des inconnus")


# --------------------------------------------------------------------------- #
# Affichage
# --------------------------------------------------------------------------- #
def load_font(size, bold=False):
    names = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else \
            ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        for d in ("", "C:/Windows/Fonts/", "/usr/share/fonts/truetype/dejavu/", "/Library/Fonts/"):
            try:
                return ImageFont.truetype(d + n, size)
            except OSError:
                pass
    return ImageFont.load_default()


class Painter:
    def __init__(self):
        self.f_small, self.f_med, self.f_key = load_font(22), load_font(30, True), load_font(22, True)
        self.f_big, self.f_huge = load_font(80, True), load_font(220, True)

    def skeleton(self, img, pts2d, vis, flipped, hidden=()):
        """Dessine le squelette 2D, sans les points que MediaPipe ne voit pas vraiment.
        Les points `hidden` (cachés au modèle) sont dessinés en gris foncé."""
        h, w = img.shape[:2]
        pts = [(int(((1 - x) if flipped else x) * w), int(y * h)) for x, y in pts2d]
        for a, b in POSE_CONNECTIONS:
            if vis[a] < DRAW_VISIBILITY or vis[b] < DRAW_VISIBILITY:
                continue
            if a in hidden or b in hidden:
                cv2.line(img, pts[a], pts[b], HIDDEN_BGR, 4, cv2.LINE_AA)
                continue
            c = LEFT_BGR if a in LEFT_IDX and b in LEFT_IDX else RIGHT_BGR if a in RIGHT_IDX and b in RIGHT_IDX else TRUNK_BGR
            cv2.line(img, pts[a], pts[b], c, 4, cv2.LINE_AA)
        for i, p in enumerate(pts):
            if vis[i] < DRAW_VISIBILITY:
                continue
            if i in hidden:
                cv2.circle(img, p, 6, HIDDEN_BGR, -1, cv2.LINE_AA)
                continue
            cv2.circle(img, p, 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, p, 6, LEFT_BGR if i in LEFT_IDX else RIGHT_BGR if i in RIGHT_IDX else TRUNK_BGR, 2, cv2.LINE_AA)

    def pixels(self, img, cell, numbers_only, dim=1.0):
        """L'image telle que la reçoit un réseau : un tableau de nombres (gris de 0 à 255).
        dim < 1 : l'image en cases est assombrie (sous-impression) et les nombres écrits en blanc."""
        h, w = img.shape[:2]
        gw, gh = max(1, w // cell), max(1, h // cell)
        gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (gw, gh), interpolation=cv2.INTER_AREA)
        if numbers_only:
            img[:] = 0
        else:
            small = cv2.resize(img, (gw, gh), interpolation=cv2.INTER_AREA)
            img[:] = (cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST) * dim).astype(np.uint8)
        scale = cell / 75.0                              # taille du texte proportionnelle à la case
        for gy in range(gh):
            for gx in range(gw):
                v = int(gray[gy, gx])
                if numbers_only:                         # le nombre seul, sa luminosité = sa valeur
                    col = (max(60, v),) * 3
                else:                                    # noir sur clair, blanc sur foncé
                    col = (0, 0, 0) if v > 128 and dim >= 1 else (255, 255, 255)
                x, y = gx * cell + cell // 2, gy * cell + cell // 2
                (tw, th), _ = cv2.getTextSize(str(v), cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
                cv2.putText(img, str(v), (x - tw // 2, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX,
                            scale, col, 1, cv2.LINE_AA)

    def choices_bar(self, d, w, y, labels):
        """Ligne des modèles : touche, nom ; le modèle en cours encadré en jaune ; TAB : suivant."""
        x = 28
        for k, (name, active) in enumerate(labels):
            key = "0" if name == "perso" else str(k + 1)
            text = f"{key}  {name}"
            tw = d.textlength(text, font=self.f_key if active else self.f_small)
            if active:
                d.rounded_rectangle((x - 8, y - 17, x + tw + 8, y + 17), 6, outline=(255, 210, 90), width=2)
            d.text((x, y), text, font=self.f_key if active else self.f_small,
                   fill=(255, 210, 90) if active else (230, 230, 230), anchor="lm")
            x += tw + 24

    def weights_panel(self, d, w, rows):
        """Barres proportionnelles au nombre de poids : le CNN vidéo écrase les réseaux du squelette."""
        x0, y = w // 2 - 440, 72
        d.text((x0, y), "Le poids des réseaux", font=self.f_med, fill=(255, 210, 90))
        d.text((w // 2 + 440, y + 8), "I : fermer", font=self.f_small, fill=(170, 170, 170), anchor="ra")
        y += 48
        big = max(n for _, n, _, _, _ in rows)
        for name, n, ms, acc, active in rows:
            col = (255, 210, 90) if active else (230, 230, 230)
            d.text((x0, y), name, font=self.f_key if active else self.f_small, fill=col)
            bw = max(4, int(540 * n / big))
            d.rounded_rectangle((x0 + 360, y + 6, x0 + 360 + bw, y + 22), 4, fill=col)
            info = f"{fr_int(n)} poids" + (f"  ·  {ms:.1f} ms".replace(".", ",") if ms else "") +                    (f"  ·  {acc:.0%}" if acc else "")
            if bw > 300:                              # barre longue : le texte dessous
                d.text((x0 + 360, y + 24), info, font=self.f_small, fill=col)
            else:
                d.text((x0 + 360 + bw + 12, y), info, font=self.f_small, fill=col)
            y += 56
        for t in ["Même réseau, plus ou moins d'exemples : même nombre de poids, mais pas le même score.",
                  "Le CNN (1D) fait glisser ses filtres dans le temps. Le MLP ne voit qu'un résumé du geste",
                  "(moyenne, écart, min, max) : plus léger, mais il ne sait plus dans quel ordre le corps a bougé.",
                  "Pour le squelette, il faut aussi MediaPipe, qui trouve les 33 points à chaque image."]:
            d.text((x0, y), t, font=self.f_small, fill=(200, 200, 200))
            y += 28

    def _panel(self, img, box, alpha=0.65):
        x0, y0, x1, y1 = box
        roi = img[y0:y1, x0:x1]
        roi[:] = (roi * (1 - alpha) + np.array([20, 20, 20]) * alpha).astype(np.uint8)

    def overlay(self, img, st):
        h, w = img.shape[:2]
        # Fonds semi-transparents (numpy), puis texte (PIL, pour les accents).
        self._panel(img, (0, 0, w, 50))
        if st["result"]:
            self._panel(img, (0, h - 170, w, h))
        if st["probs"] is not None and not st.get("weights"):
            self._panel(img, (w - 360, 70, w - 20, 70 + 40 * len(st["heads"]) + 20 + (30 if st["live"] else 0)))
        if st["help"]:
            self._panel(img, (w // 2 - 330, h // 2 - 322, w // 2 + 330, h // 2 + 322), 0.8)
        elif st.get("weights"):
            self._panel(img, (w // 2 - 470, 60, w // 2 + 470, 60 + 200 + 56 * len(st["weights"])), 0.88)
        if st["choose"]:
            self._panel(img, (w // 2 - 260, h // 2 - 150, w // 2 + 340, h // 2 + 215), 0.8)
        if st["perso_counts"] and not st["result"]:
            self._panel(img, (0, h - 50, w, h))
        if st.get("choices") and not st["result"]:
            y_sel = h - 80 if st["perso_counts"] else h - 30
            self._panel(img, (0, y_sel - 22, w, y_sel + 22 if st["perso_counts"] else h))

        im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(im)
        d.text((20, 12), st["model_desc"], font=self.f_small, fill=(255, 255, 255))
        tags = ([f"CACHE : {st['cache']}"] if st["cache"] else []) + \
               (["GAUCHER"] if st["lefty"] else []) + (["CONTINU"] if st["live"] else []) + \
               [f"{st['fps']:.0f} img/s"] + (["TAB : modèle suivant"] if st.get("choices") else []) +                (["E : explications"] if st.get("cards") else []) + ["H : aide"]
        # Pas de chevauchement avec la description : on retire d'abord les indications les moins utiles.
        room = w - 60 - d.textlength(st["model_desc"], font=self.f_small)
        for drop in ("E : explications", "TAB : modèle suivant", f"{st['fps']:.0f} img/s", "H : aide"):
            if d.textlength("    ".join(tags), font=self.f_small) <= room:
                break
            tags = [t for t in tags if t != drop]
        d.text((w - 20, 12), "    ".join(tags), font=self.f_small, fill=(190, 190, 190), anchor="ra")

        # Résultat + confiance du modèle pour ce geste.
        if st["result"]:
            label, color = st["result"]
            d.text((w // 2, h - 85), label, font=self.f_big, fill=color, anchor="mm")
        if st["probs"] is not None and not st.get("weights"):
            x0, y0 = w - 345, 82
            if st["live"]:
                d.text((x0, y0), "EN DIRECT", font=self.f_key, fill=(255, 90, 90))
                y0 += 30
            # Les sorties du modèle qui a répondu (victoire : modèle perso seulement).
            for k, head in enumerate(st["heads"][:len(st["probs"])]):
                y, p = y0 + 40 * k, float(st["probs"][k])
                d.text((x0, y), HEADS_FR[head], font=self.f_small, fill=(255, 255, 255))
                d.rounded_rectangle((x0 + 195, y + 8, x0 + 265, y + 22), 4, fill=(70, 70, 70))
                if p > 0.01:
                    d.rounded_rectangle((x0 + 195, y + 8, x0 + 195 + max(6, int(70 * p)), y + 22), 4,
                                        fill=GESTURE_RGB[head])
                d.text((x0 + 325, y), f"{p:.0%}", font=self.f_small, fill=(255, 255, 255), anchor="ra")

        if st["countdown"] is not None:
            d.text((w // 2, h // 2), st["countdown"], font=self.f_huge, fill=(255, 255, 255),
                   anchor="mm", stroke_width=6, stroke_fill=(0, 0, 0))
        elif st["message"]:
            d.text((w // 2, 70), st["message"], font=self.f_med, fill=(255, 255, 255),
                   anchor="mt", stroke_width=3, stroke_fill=(0, 0, 0))

        if st.get("choices"):
            self.choices_bar(d, w, h - 80 if st["perso_counts"] and not st["result"] else h - 30, st["choices"])
        if st["perso_counts"] and not st["result"]:
            txt = "Vos exemples :  " + "   ".join(f"{LABEL_FR[l]} {n}" for l, n in st["perso_counts"].items())
            d.text((20, h - 38), txt, font=self.f_small, fill=(230, 230, 230))
            d.text((w - 20, h - 38), "R : enregistrer    T : fine-tuning", font=self.f_small,
                   fill=(255, 210, 90), anchor="ra")
        if st["training"] is not None:
            bw = 400; x0, y0 = w // 2 - bw // 2, 130
            d.text((w // 2, y0 - 10), f"Fine-tuning en cours... {st['training']:.0%}", font=self.f_med,
                   fill=(255, 255, 255), anchor="mb", stroke_width=3, stroke_fill=(0, 0, 0))
            d.rounded_rectangle((x0, y0, x0 + bw, y0 + 18), 5, fill=(70, 70, 70))
            d.rounded_rectangle((x0, y0, x0 + max(10, int(bw * st["training"])), y0 + 18), 5, fill=(255, 210, 90))
        if st["choose"]:
            x0, y = w // 2 - 230, h // 2 - 130
            d.text((x0, y), "Enregistrer un exemple : quel geste ?", font=self.f_med, fill=(255, 255, 255))
            for i, l in enumerate(train.PERSO_LABELS):
                d.text((x0, y + 55 + 38 * i), str(i + 1), font=self.f_key, fill=(255, 210, 90))
                d.text((x0 + 50, y + 55 + 38 * i), LABEL_FR[l].capitalize() +
                       ("  (immobile, ou autre mouvement)" if l == NEUTRAL else
                        "  (un geste à vous, inventé)" if l == "victory" else ""),
                       font=self.f_small, fill=(230, 230, 230))
                n = st["counts"].get(l, 0)
                if n:                                 # exemples déjà enregistrés pour ce geste
                    d.text((w // 2 + 320, y + 55 + 38 * i), f"{n} déjà", font=self.f_small,
                           fill=(255, 210, 90), anchor="ra")
            d.text((x0, y + 55 + 38 * len(train.PERSO_LABELS) + 10), "Puis 3, 2, 1 : vous avez 3 s pour le faire.",
                   font=self.f_small, fill=(255, 210, 90))
            d.text((x0, y + 55 + 38 * len(train.PERSO_LABELS) + 42), "Échap : annuler", font=self.f_small, fill=(170, 170, 170))
        if st.get("weights") and not st["help"]:
            self.weights_panel(d, w, st["weights"])
        if st["help"]:
            x0, y = w // 2 - 300, h // 2 - 304
            d.text((x0, y), "Faites un coup droit, un revers, un service ou un smash,", font=self.f_small, fill=(255, 255, 255))
            d.text((x0, y + 30), "puis restez immobile une seconde.", font=self.f_small, fill=(255, 255, 255))
            d.text((x0, y + 60), "Face à la caméra, buste et bras visibles (corps entier si possible).", font=self.f_small, fill=(255, 255, 255))
            keys = [("E", "explications, fiche par fiche"),
                    ("1 ... %d" % st["n_sizes"], "choisir le modèle (liste en bas de l'écran)"),
                    ("TAB", "modèle suivant"),
                    ("I", "le poids des réseaux : MLP, CNN, CNN vidéo"),
                    ("A", "afficher / masquer les points rouges"),
                    ("W", "caméra suivante"),
                    ("ESPACE", "compte à rebours 3, 2, 1 puis geste"),
                    ("R", "enregistrer un exemple de geste"),
                    ("T", "fine-tuning avec vos exemples (~5 s), puis 0"),
                    ("D D", "supprimer le modèle perso et vos exemples"),
                    ("C", "mode continu : confiance du modèle en direct"),
                    ("X", "l'image vue par l'ordinateur : des nombres"),
                    ("K", "cacher une partie du corps au modèle"),
                    ("V", "jeu : soyez le classifieur"),
                    ("P", "photo : comment un CNN trouve le squelette"),
                    ("G", "mode gaucher"), ("S", "afficher / masquer le squelette"),
                    ("F", "plein écran"), ("H", "afficher / masquer cette aide"), ("M", "menu des étapes")]
            for i, (k, txt) in enumerate(keys):
                yy = y + 104 + 25 * i
                d.text((x0, yy), k, font=self.f_key, fill=(255, 210, 90))
                d.text((x0 + 140, yy), txt, font=self.f_small, fill=(230, 230, 230))
        img[:] = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------- #
# Boucle principale
# --------------------------------------------------------------------------- #
class GestureSpotter:
    """Découpe le flux en gestes à partir de la vitesse des poignets."""
    def __init__(self):
        self.active_since = None
        self.last_fast = 0.0

    def update(self, t, wrist_speed):
        """Renvoie True quand un geste vient de se terminer (poignets calmes depuis CALM_S)."""
        if wrist_speed > (SPEED_OFF if self.active_since is not None else SPEED_ON):
            if self.active_since is None:
                self.active_since = t
            self.last_fast = t
            if t - self.active_since >= MAX_GESTURE_S:
                self.active_since = None
                return True
            return False
        if self.active_since is not None and t - self.last_fast > CALM_S:
            done = self.last_fast - self.active_since >= MIN_GESTURE_S
            self.active_since = None
            return done
        return False


def window_closed(win):
    """Fenêtre fermée par sa croix ? OpenCV 4 renvoie -1, OpenCV 5 lève une erreur : on accepte les deux."""
    try:
        return cv2.getWindowProperty(win, cv2.WND_PROP_AUTOSIZE) < 0
    except cv2.error:
        return True


def visible_view(landmarks2d):
    """Ce que la caméra voit vraiment : "full" (corps entier), "upper" (buste + bras) ou None."""
    inside = lambda p: -0.05 <= p.x <= 1.05 and -0.05 <= p.y <= 1.05
    seen = lambda joints: all(landmarks2d[i].visibility >= MIN_VISIBILITY and inside(landmarks2d[i]) for i in joints)
    if not all(inside(landmarks2d[i]) for i in ARM_JOINTS):
        return None
    if seen(FRAME_JOINTS):
        return "full"
    return "upper" if seen(UPPER_JOINTS_2D) else None


def body_visible(landmarks2d):
    return visible_view(landmarks2d) == "full"


def fit_frame(frame, w, h):
    """Image à la taille de la fenêtre, sans déformation (bandes noires si besoin)."""
    fh, fw = frame.shape[:2]
    if (fw, fh) == (w, h):
        return frame
    s = min(w / fw, h / fh)
    nw, nh = int(fw * s), int(fh * s)
    out = np.zeros((h, w, 3), np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def window_motion(buf, t_end, seconds, lefty):
    """Les `seconds` dernières secondes du buffer -> (T, 33, 3) à TARGET_FPS."""
    items = [(t, lm) for t, lm in buf if t >= t_end - seconds]
    if len(items) < 5:
        return None
    times = np.array([t for t, _ in items])
    lm = np.stack([l for _, l in items])
    lm = resample(lm, times)
    lm = gaussian_smooth_time(lm, 1.0)
    return mirror(lm) if lefty else lm


def window_unseen(shown, t_end, seconds, lefty):
    """Les articulations non vues, aux mêmes instants que window_motion -> (T, 33) booléens."""
    items = [(t, s) for t, _, s in shown if t >= t_end - seconds]
    if len(items) < 5:
        return None
    times = np.array([t for t, _ in items])
    seen = np.stack([s for _, s in items]).astype(np.float32)
    t_new = np.arange(times[0], times[-1] + 1e-9, 1.0 / TARGET_FPS)
    vis = np.stack([np.interp(t_new, times, seen[:, j]) for j in range(33)], 1)
    off = vis < 0.5
    return off[:, MIRROR_IDX] if lefty else off


def wrist_speed(buf):
    """Vitesse max des poignets sur les ~0,15 dernières secondes, en tailles de torse / s."""
    if len(buf) < 3:
        return 0.0
    (t0, a), (t1, b) = buf[-3], buf[-1]
    torso = np.linalg.norm(b[11] - b[23]) + 1e-6
    v = np.linalg.norm(b[[15, 16]] - a[[15, 16]], axis=-1).max()
    return v / torso / max(t1 - t0, 1e-3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None, help="fichier vidéo à la place de la webcam")
    ap.add_argument("--models", default=os.path.join(HERE, "models"))
    ap.add_argument("--arch", default="cnn", choices=["mlp", "cnn"], help="classifieur au démarrage")
    ap.add_argument("--pose", default="full", choices=["lite", "full", "heavy"], help="taille du modèle MediaPipe")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    print("Chargement des modèles...")
    models, upper_models = load_models(args.models)
    arch = args.arch if args.arch in (models or upper_models) else next(iter(models or upper_models))
    sizes = sorted({n for g in (models, upper_models) for m in g.values() for n in m})   # touches 1..9
    n_players = sizes[-1]                                    # par défaut : le plus de données
    # Une seule liste, dans l'ordre où on les montre : CNN 1D (1, 5, 45 joueurs), puis MLP.
    # Touches 1..N pour choisir, TAB pour le suivant. Jambes hors champ : version « haut du corps » du même choix.
    choice_grid = models or upper_models
    choices = [(a, n) for a in sorted(choice_grid) for n in sorted(choice_grid[a])]
    for g in (models, upper_models):                         # temps de calcul, pour la touche I
        for m in g.values():
            for p in m.values():
                p.measure()

    perso_path = os.path.join(args.models, "perso_mlp.pt")
    perso_model = Predictor(perso_path) if os.path.exists(perso_path) else None
    use_perso = False
    view = "full"                                    # ce que la caméra voit : "full", "upper" ou None (stable)
    view_seen, view_since = "full", 0.0              # dernière vue brute, et depuis quand

    def current():
        """Modèle actif : perso, haut du corps (si les jambes sont hors champ) ou grille (arch, n_players)."""
        if use_perso and perso_model is not None and (perso_model.body == "upper" or view == "full"):
            return perso_model
        grid = upper_models if (view == "upper" and upper_models) or not models else models
        m = grid.get(arch) or next(iter(grid.values()))
        return m.get(n_players) or m[min(m, key=lambda n: abs(n - n_players))]
    print("Chargement de MediaPipe et ouverture de la caméra...")
    landmarker = make_landmarker(args.pose)

    def open_camera(i):
        c = cv2.VideoCapture(i, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        c.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        c.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        return c

    cam_idx = args.camera
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        cap = open_camera(cam_idx)
    if not cap.isOpened():
        raise SystemExit("Impossible d'ouvrir la caméra / la vidéo.")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    win = "GTAS - reconnaissance de gestes de tennis"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, args.width, args.height)
    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)   # sinon Windows l'ouvre souvent derrière
    print("Fenêtre ouverte (Q pour quitter).")
    painter, spotter = Painter(), GestureSpotter()
    buf = collections.deque()                         # (temps, landmarks 3D) des dernières secondes
    shown = collections.deque()                       # idem pour l'affichage : gardé même bras hors de vue
    t_start, frame_i = time.time(), 0
    fps_ema, t_prev = 0.0, time.time()
    show_skel, lefty, fullscreen = True, False, False
    show_help, help_until = False, None
    show_weights, weights_until = False, 0.0         # touche I
    card = None                                      # touche E : n° de la fiche d'explication affichée
    show_att = True                                  # touche A : le cadre des points rouges (étape 5)
    probs, result, result_until = None, None, 0.0
    live, live_probs, last_live = False, None, 0.0   # mode continu (touche C)
    cache_idx = 0                                    # partie du corps cachée au modèle (touche K)
    pixel_view, pixel_cell = 0, 40                   # 0 image, 1 image + nombres, 2 nombres seuls (touche X)
    quiz = None                                      # jeu « Soyez le classifieur » (touche V)
    explainer = None                                 # explication pas à pas sur une photo (touche P)
    # Un seul thread : deux imports simultanés de torchvision se bloquent.
    threading.Thread(target=lambda: (Explainer.preload(), VideoCNN.preload()), daemon=True).start()
    stage = Menu(painter)                            # écran plein en cours (menu, étapes 1 à 3)
    step = None                                      # étape du parcours en cours
    essai = None                                     # banc d'essai (touche E du menu)
    attention = None                                 # étape 5 : ce que le réseau a regardé

    def go_menu():
        nonlocal stage, step, essai, quiz, explainer
        stage, step, essai, quiz, explainer = Menu(painter), None, None, None, None
        reset_view()

    def reset_view():
        """Remet l'affichage et le suivi du corps dans l'état du lancement de la démo."""
        nonlocal view, view_seen, view_since, pixel_view, show_skel, live, live_probs, attention
        nonlocal countdown_end, record_end, choosing, cache_idx, show_help, show_weights, weights_until, card
        view, view_seen, view_since = "full", "full", 0.0
        card = None
        pixel_view, show_skel, live, live_probs, attention = 0, True, False, None, None
        countdown_end = record_end = None
        choosing, cache_idx, show_help, show_weights, weights_until = False, 0, False, False, 0.0
        buf.clear(); shown.clear(); spotter.active_since = None

    def go_step(goal):
        nonlocal stage, step, essai, quiz, result, probs
        stage, step, result, probs = None, goal if isinstance(goal, int) else None, None, None
        reset_view()
        if goal == 1:
            stage = VideoStrip(painter)
        elif goal == 2:
            stage = VideoCNNStage(painter)
        elif goal == 3:
            stage = PhotoStage(painter)
        elif goal == 6:
            print("Jeu « Soyez le classifieur » (chargement des clips...)")
            quiz = Quiz(painter, GESTURE_RGB, NEUTRAL_FR, MIN_CONF)
        elif goal == "essai":
            essai = Essai()

    def grid_model():
        """Modèle de la grille (arch, n_players), corps entier de préférence : pour le jeu."""
        grid = models or upper_models
        m = grid.get(arch) or next(iter(grid.values()))
        return m.get(n_players) or m[min(m, key=lambda n: abs(n - n_players))]

    def choice_labels():
        """La liste des modèles en bas de l'écran : (libellé, choisi ?)."""
        labels = [(f"{'CNN 1D' if a == 'cnn' else a.upper()} · {n} joueur{'s' if n > 1 else ''}",
                   not use_perso and (a, n) == (arch, n_players)) for a, n in choices]
        if perso_model is not None:
            labels.append(("perso", use_perso))
        return labels

    def weights_rows():
        """Lignes du panneau « le poids des réseaux » : CNN vidéo, puis chaque réseau du squelette."""
        cur = current()
        grid = upper_models if cur.body == "upper" and upper_models else models or upper_models
        body = " (haut du corps)" if grid is upper_models else ""
        rows = [("CNN 3D sur la vidéo (étape 2)", VideoCNN.n_weights, VideoCNN.ms, None, False)]
        for a in sorted(grid):                        # cnn puis mlp
            for n, p in sorted(grid[a].items()):
                kind = "CNN 1D" if a == "cnn" else a.upper()
                rows.append((f"{kind}, {n} joueur{'s' if n > 1 else ''}{body}", p.n_weights, p.ms,
                             p.info.get("test_acc"), cur is p))
        return rows

    def hidden_drawn():
        """Articulations cachées, dans l'image affichée (en mode gaucher, le modèle voit le miroir)."""
        return {MIRROR_IDX[j] if lefty else j for j in CACHES[cache_idx][1]}
    countdown_end = record_end = None
    choosing, record_label = False, None             # enregistrement d'un exemple (touche R)
    perso_counts = train.count_perso()
    delete_armed_until = 0.0                         # touche D : il faut appuyer deux fois
    note, note_until = None, 0.0                     # court message à l'écran (suppression...)

    def trash_perso():
        """Modèle perso et exemples déplacés dans data/corbeille/<date> : récupérables, pas effacés."""
        nonlocal perso_model, use_perso, perso_counts
        moved = [p for p in (perso_path, train.PERSO_DIR) if os.path.exists(p)]
        if not moved:
            return "Pas de modèle perso ni d'exemples à supprimer"
        bin_dir = os.path.join(HERE, "data", "corbeille", time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(bin_dir, exist_ok=True)
        for p in moved:
            shutil.move(p, os.path.join(bin_dir, os.path.basename(p)))
        perso_model, use_perso, perso_counts = None, False, train.count_perso()
        print("Modèle perso et exemples déplacés dans", bin_dir)
        return "Modèle perso et exemples supprimés (copie dans data/corbeille)"
    training = {"progress": None, "model": None, "error": None}   # entraînement en arrière-plan

    def train_in_background(body):
        try:
            import torch
            torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))   # laisser du CPU à MediaPipe
            # Fine-tuning du MLP 45 joueurs (corps entier ou haut du corps) : ~5 s au lieu de ~1 min
            # pour un réentraînement complet. Victoire enregistrée : un neurone de sortie en plus.
            # Toujours le MLP « haut du corps » s'il existe : il marche jambes visibles ou non, donc la touche 0
            # donne vraiment le modèle perso (un modèle corps entier serait remplacé sans prévenir, jambes hors champ).
            grid = upper_models if upper_models.get("mlp") else models
            base = grid["mlp"][max(grid["mlp"])].path
            train.finetune(base, train.load_perso(), perso_path, progress=lambda f: training.update(progress=f))
            training["model"] = Predictor(perso_path)
            print("Fine-tuning fini, à partir de", os.path.basename(base))
        except Exception as e:                       # affiché dans le terminal, la démo continue
            training["error"] = e
        training["progress"] = None

    def save_example(t_now, label):
        lm = window_motion(buf, t_now, RECORD_S, lefty)
        if lm is None or len(lm) < 10:
            print("Exemple ignoré : corps pas assez visible pendant l'enregistrement")
            return "Exemple raté : corps pas assez visible. R pour recommencer"
        folder = os.path.join(train.PERSO_DIR, label)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, time.strftime("%Y%m%d_%H%M%S") + ".npz")
        np.savez(path, world_landmarks=lm, fps=TARGET_FPS)
        perso_counts[label] += 1
        print(f"Exemple « {label} » enregistré : {path}")
        return (f"Exemple n° {perso_counts[label]} de {LABEL_FR[label]} enregistré.   "
                "R : un autre exemple    T : fine-tuning")

    def classify(t_now, seconds):
        nonlocal probs, result, result_until, attention
        lm = window_motion(buf, t_now, seconds, lefty)
        if lm is None or len(lm) < 5:
            return
        p_new = current()(apply_cache(lm, CACHES[cache_idx][1]))
        k = int(np.argmax(p_new))
        recognized = p_new[k] >= MIN_CONF
        heads = current().heads
        label = (HEADS_FR[heads[k]], GESTURE_RGB[heads[k]]) if recognized else OTHER_LABEL
        # Toujours une réponse à l'écran, mais le retour du bras après un geste reconnu
        # (« ne sais pas ») ne doit pas effacer ce geste pendant qu'il est affiché.
        if recognized or result is None or time.time() >= result_until:
            probs, result = p_new, label
            result_until = time.time() + RESULT_HOLD_S
            if step == 5:                             # même sans geste reconnu : pour son meilleur choix
                masked = apply_cache(lm, CACHES[cache_idx][1])
                why = f"pour {HEADS_FR[heads[k]].lower()} : {p_new[k]:.0%}" + ("" if recognized else " ?")
                attention = make_attention(masked, current().attention(masked, k), why)
        print(f"{label[0]:20s} " + "  ".join(f"{h}={p:.2f}" for h, p in zip(heads, p_new))
              + f"   ({fps_ema:.0f} img/s, {len(lm)} images)")
        # Sauvegarde pour analyse (fenêtre classée + buffer brut avec ses temps).
        os.makedirs(CAPTURE_DIR, exist_ok=True)
        np.savez(os.path.join(CAPTURE_DIR, time.strftime("%Y%m%d_%H%M%S") + ".npz"),
                 window=lm, raw=np.stack([l for _, l in buf]), times=np.array([t for t, _ in buf]),
                 probs=p_new, model=current().path, lefty=lefty, fps=fps_ema)

    fails = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            if args.video:                           # vidéo : on boucle
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
            fails += 1                               # webcam : quelques ratés sont normaux
            if fails > 100:
                print("Arrêt : la caméra ne renvoie plus d'images (utilisée par une autre application ?)")
                break
            cv2.waitKey(10); continue
        fails = 0
        frame = fit_frame(frame, args.width, args.height)
        # Temps : réel pour la webcam, celui de la vidéo pour un fichier.
        t = frame_i / video_fps if args.video else time.time() - t_start
        frame_i += 1

        if stage is not None:                        # menu, étapes 1 à 3 : écran plein, sans MediaPipe
            cv2.imshow(win, stage.render(frame if args.video else cv2.flip(frame, 1), args.width, args.height, time.time()))
            key = cv2.waitKey(15) & 0xFF
            leave = key != 255 and not stage.handle_key(key)
            if leave or getattr(stage, "done", False):
                goal = stage.goal
                if goal == "quit":
                    print("Arrêt : touche Q du menu")
                    break
                if goal == "menu":
                    go_menu()
                elif goal == "photo":
                    explainer, stage = Explainer(painter, stage.photo), None
                else:
                    go_step(goal)
            if frame_i > 30 and window_closed(win):
                break
            continue

        if explainer is not None:                    # explication sur photo : la caméra est en pause
            cv2.imshow(win, explainer.render(args.width, args.height))
            key = cv2.waitKey(15) & 0xFF
            if key == ord("m"):
                go_menu()
            elif key == ord("r") and (explainer.images or explainer.error):   # reprendre une photo
                explainer, stage = None, PhotoStage(painter)
            elif key != 255 and not explainer.handle_key(key):
                explainer = None
                if step == 3:
                    go_menu()
            if frame_i > 30 and window_closed(win):
                break
            continue

        if quiz is not None:                         # jeu : pas de caméra, squelettes du dataset
            m = grid_model()
            cv2.imshow(win, quiz.render(args.width, args.height, time.time(), describe(m)))
            key = cv2.waitKey(15) & 0xFF
            if key == ord("m"):
                go_menu()
            elif key != 255 and not quiz.handle_key(key, m):
                quiz = None
                if step == 6:
                    go_menu()
            if frame_i > 30 and window_closed(win):
                break
            continue

        # Webcam : image retournée en miroir AVANT MediaPipe. Les vidéos THETIS (Kinect) sont en
        # miroir : un droitier y tient la raquette du côté droit de l'image. Sans ce retournement,
        # un droitier devant la webcam ressemblerait à un gaucher (coup droit <-> revers).
        if not args.video:
            frame = cv2.flip(frame, 1)
        photo = frame.copy()                         # image propre (sans dessins), pour la touche P
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
        pts2d, vis, raw_view = None, None, None
        if res.pose_world_landmarks:
            pts2d = [(p.x, p.y) for p in res.pose_landmarks[0]]
            vis = np.array([p.visibility for p in res.pose_landmarks[0]])
            raw_view = visible_view(res.pose_landmarks[0])
        # On ne change d'avis qu'après VIEW_HOLD_S : sinon le bras levé d'un service, sorti un
        # instant du champ, effaçait tout le geste (et le modèle changeait en plein mouvement).
        if raw_view != view_seen:
            view_seen, view_since = raw_view, t
        if t - view_since >= VIEW_HOLD_S:
            view = view_seen
        # Corps entier, ou buste seul si le modèle actif est un modèle « haut du corps ».
        body_ok = view == "full" or (view == "upper" and current().body == "upper")
        # Deux mémoires : `shown` pour afficher le mouvement dès qu'un corps est trouvé (même bras hors de vue),
        # `buf` pour reconnaître le geste, seulement quand les bras sont vraiment vus.
        person = bool(res.pose_world_landmarks)
        if person:
            lm = np.array([[p.x, p.y, p.z] for p in res.pose_world_landmarks[0]], np.float32) * MP_FLIP
            lm2d = res.pose_landmarks[0]
            seen = np.array([q.visibility >= MIN_VISIBILITY and -0.05 <= q.x <= 1.05 and -0.05 <= q.y <= 1.05
                             for q in lm2d])
            shown.append((t, lm, seen))
        while shown and shown[0][0] < t - 2 * WINDOW_S:
            shown.popleft()
        if body_ok and person:
            buf.append((t, lm))
        elif not body_ok and countdown_end is None and record_end is None and essai is None:
            # Corps hors champ : MediaPipe "invente" les membres manquants -> on oublie tout.
            buf.clear(); spotter.active_since = None
        while buf and buf[0][0] < t - 2 * WINDOW_S:
            buf.popleft()

        now = time.time()
        message = None
        countdown = None
        if essai is not None:                         # banc d'essai : gestes guidés
            message, countdown = essai.update(now, lambda s: window_motion(buf, t, s, lefty), current())
        elif countdown_end is not None:               # mode compte à rebours
            if now < countdown_end:
                countdown = str(int(np.ceil(countdown_end - now)))
            else:
                countdown_end, record_end = None, now + RECORD_S
        elif record_end is not None:
            message = (f"Faites le geste {LABEL_FR[record_label]} maintenant ({record_end - now:.0f} s)"
                       if record_label else "À vous ! Faites votre geste")
            if now >= record_end:
                record_end = None
                if record_label:                      # exemple pour le fine-tuning : on l'enregistre, sans le juger
                    note, note_until = save_example(t, record_label), now + 5.0
                    record_label = None
                else:
                    classify(t, RECORD_S)
        elif not body_ok and person:                  # quelqu'un, mais bras ou mains hors de vue
            if step != 4:                             # étape 4 : les articulations non vues sont en noir, à 0
                message = "Bras ou mains hors de vue : reconnaissance du geste impossible"
        elif not body_ok:
            message = ("Placez-vous face à la caméra : buste et bras visibles" if upper_models
                       else "Reculez : il faut voir tout le corps (bras, hanches, genoux)")
        else:
            if step == 4:                             # squelette seul : pas encore de classifieur
                pass
            elif spotter.update(t, wrist_speed(buf)):
                classify(t, WINDOW_S)
            if spotter.active_since is not None:
                message = "Geste en cours..."
        # Mode continu : fenêtre glissante (la nouvelle image entre, la plus ancienne sort).
        if live and body_ok and now - last_live > LIVE_PERIOD_S and buf and buf[-1][0] - buf[0][0] > 1.5:
            last_live = now
            lm_live = window_motion(buf, t, WINDOW_S, lefty)
            if lm_live is not None and len(lm_live) >= 5:
                p_new = current()(apply_cache(lm_live, CACHES[cache_idx][1]))
                live_probs = p_new if live_probs is None else 0.5 * live_probs + 0.5 * p_new
        elif not body_ok:
            live_probs = None
        if now > result_until:
            result = None
        if help_until and now > help_until:
            show_help, help_until = False, None
        if training["model"] is not None:            # entraînement fini -> modèle perso actif
            perso_model, use_perso, training["model"] = training["model"], True, None
            print("Nouveau modèle :", describe(perso_model))
        if training["error"] is not None:
            print("Erreur pendant l'entraînement :", training["error"]); training["error"] = None

        # Affichage : l'image analysée (en miroir pour la webcam, plus naturel pour se voir).
        if step == 4:                                 # plus d'image : il ne reste que le squelette
            # Touche X : les nombres viennent de la vraie image, qui reste en sous-impression, assombrie.
            if pixel_view == 1:
                painter.pixels(frame, pixel_cell, numbers_only=False, dim=0.45)
            elif pixel_view == 2:
                under = (frame * 0.35).astype(np.uint8)
                painter.pixels(frame, pixel_cell, numbers_only=True)
                frame[:] = np.maximum(frame, under)
            else:
                frame[:] = 18
        elif pixel_view:
            painter.pixels(frame, pixel_cell, numbers_only=pixel_view == 2)
        # Le squelette : toujours à l'étape 4 (c'est son sujet), ailleurs seulement sans la vue en nombres.
        if show_skel and pts2d is not None and (step == 4 or not pixel_view):
            painter.skeleton(frame, pts2d, vis, flipped=False, hidden=hidden_drawn())

        if step == 4:
            items = [(ts, l) for ts, l, _ in shown]
            draw_movement(frame, painter, window_motion(items, t, WINDOW_S, lefty), now,
                          unseen=window_unseen(shown, t, WINDOW_S, lefty))
        dt = now - t_prev; t_prev = now
        fps_ema = 0.9 * fps_ema + 0.1 / max(dt, 1e-3)
        if now < note_until:                          # prioritaire : réponse directe à une touche
            message = note
        painter.overlay(frame, {
            "model_desc": ("4. Le squelette seul : 33 points, et rien d'autre" if step == 4 else
                           "Banc d'essai" if essai is not None else
                           describe(current())), "n_sizes": len(choices),
            "help": show_help, "choose": choosing, "training": training["progress"],
            "cache": CACHES[cache_idx][0] if cache_idx else None,
            "perso_counts": None,                    # plus de bandeau en bas : les nombres sont dans le menu R
            "counts": perso_counts,
            "fps": fps_ema, "lefty": lefty, "result": None if show_help else result, "live": live,
            "probs": None if show_help else probs if result else (live_probs if live else None),
            "countdown": countdown, "message": None if show_help else message, "heads": current().heads, "cards": step in CARDS,
            "weights": weights_rows() if show_weights or now < weights_until else None,
            "choices": choice_labels() if step in (5, None) and essai is None else None})
        if card is not None and step in CARDS:        # fiche d'explication : à gauche, à la place des points rouges
            draw_card(frame, painter, step, card)
        elif step == 5 and attention is not None and show_att:   # après les fonds de l'overlay, pour rester lisible
            draw_attention(frame, painter, attention, now)
        cv2.imshow(win, frame)

        key = cv2.waitKey(1) & 0xFF
        if choosing:                                  # choix du geste à enregistrer
            if key == 27:
                choosing = False
            elif ord("1") <= key < ord("1") + len(train.PERSO_LABELS):
                record_label, choosing = train.PERSO_LABELS[key - ord("1")], False
                countdown_end, record_end, result = now + COUNTDOWN_S, None, None
            key = 255
        if key in (ord("q"), 27, ord("m")):           # jamais d'arrêt par erreur en pleine démo
            go_menu()
            continue
        if ord("1") <= key <= ord("9") and key - ord("1") < len(choices):
            (arch, n_players), use_perso = choices[key - ord("1")], False
            print("Modèle :", describe(current()))
            attention = None                          # les points rouges d'un autre modèle : on les efface
        elif key == ord("0") and perso_model is not None:
            use_perso = True
            note_until = now + 4.0
            note = ("Votre modèle : " + ", ".join(HEADS_FR[h] for h in perso_model.heads) if current() is perso_model
                    else "Modèle perso corps entier : reculez, il faut voir les jambes (ou D D puis T pour le refaire)")
            print("Modèle :", describe(current()))
            attention = None                          # les points rouges d'un autre modèle : on les efface
        elif key == 9:                                # TAB : modèle suivant de la liste
            i = -1 if use_perso or (arch, n_players) not in choices else choices.index((arch, n_players))
            (arch, n_players), use_perso = choices[(i + 1) % len(choices)], False
            print("Modèle :", describe(current()))
            attention = None                          # les points rouges d'un autre modèle : on les efface
        elif key == ord("d") and training["progress"] is None:
            if now < delete_armed_until:
                note, note_until, delete_armed_until = trash_perso(), now + 4.0, 0.0
            else:
                delete_armed_until = now + 3.0
                note, note_until = "Appuyez encore sur D pour supprimer le modèle perso et vos exemples", now + 3.0
        elif key == ord("e") and step in CARDS:      # fiche suivante ; après la dernière, on ferme
            card = 0 if card is None else (card + 1 if card + 1 < len(CARDS[step]) else None)
            show_help = False
        elif key == ord("w") and not args.video:     # caméra suivante (0, 1, 2...) qui répond
            for j in range(1, 5):
                i = (cam_idx + j) % 5
                c = open_camera(i)
                if c.isOpened() and c.read()[0]:
                    cap.release()
                    cap, cam_idx = c, i
                    buf.clear(); shown.clear(); spotter.active_since = None
                    break
                c.release()
            note, note_until = f"Caméra {cam_idx}", now + 2.0
            print("Caméra", cam_idx)
        elif key == ord("a"):
            show_att = not show_att
            note = ("Points rouges masqués (A pour les revoir)" if not show_att else
                    "Points rouges affichés" if attention is not None else
                    "Points rouges : ils apparaîtront après votre prochain geste")
            note_until = now + 2.5
        elif key == ord("i"):
            show_weights, weights_until = not show_weights, 0.0
        elif key == ord("r") and countdown_end is None and record_end is None:
            choosing, show_help = True, False
        elif key == ord("t") and training["progress"] is None:
            if not any(perso_counts.values()):
                print("Aucun exemple enregistré : touche R d'abord")
            else:
                training["progress"] = 0.0
                body = "upper" if view == "upper" else "full"
                threading.Thread(target=train_in_background, args=(body,), daemon=True).start()
        elif key == ord(" "):
            countdown_end, record_end, result = now + COUNTDOWN_S, None, None
        elif key == ord("c"):
            live, live_probs = not live, None
        elif key == ord("x"):
            pixel_view = (pixel_view + 1) % 3
        elif key in (ord("+"), ord("=")) and pixel_view:
            pixel_cell = min(120, pixel_cell + 8)
        elif key == ord("-") and pixel_view:
            pixel_cell = max(16, pixel_cell - 8)
        elif key == ord("k"):
            cache_idx = (cache_idx + 1) % len(CACHES)
            print("Cache :", CACHES[cache_idx][0])
        elif key == ord("p"):
            print("Explication pas à pas (premier usage : téléchargement/chargement du réseau)...")
            explainer = Explainer(painter, photo)
        elif key == ord("v"):
            print("Jeu « Soyez le classifieur » (chargement des clips...)")
            quiz = Quiz(painter, GESTURE_RGB, NEUTRAL_FR, MIN_CONF)
            quiz.cache_idx = cache_idx
        elif key == ord("g"):
            lefty = not lefty
        elif key == ord("h"):
            show_help, help_until = not show_help, None
        elif key == ord("s"):
            show_skel = not show_skel
        elif key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        if frame_i > 30 and window_closed(win):
            print("Arrêt : fenêtre fermée")
            break

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
