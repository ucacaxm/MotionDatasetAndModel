"""Le parcours de la démo (20 min) : menu, étapes sur la vidéo, panneaux du squelette, banc d'essai.

Chaque écran plein (Menu, VideoStrip, VideoCNNStage, PhotoStage) a la même interface :
  render(frame, w, h, now) -> image BGR      handle_key(key) -> False pour quitter l'écran
En quittant, `goal` dit où aller : un numéro d'étape, "essai", "menu", "photo" ou "quit".
"""
import collections
import os
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from kinetics_fr import ACTIONS_FR
from gtas_core import CACHES, FREE_ARM, HEAD, HEADS, HEADS_FR, LEGS, NEUTRAL, NEUTRAL_FR, POSE_CONNECTIONS, RACKET_ARM, TARGET_FPS

HERE = os.path.dirname(os.path.abspath(__file__))
YELLOW, WHITE, GREY = (255, 210, 90), (255, 255, 255), (170, 170, 170)
BG = (24, 24, 28)

STEPS = [
    ("Une vidéo, c'est quoi ?", "une pile d'images, donc des millions de nombres"),
    ("Un CNN regarde la vidéo", "il nomme l'action, et on voit où il regarde"),
    ("Du CNN au squelette", "des filtres aux articulations, sur votre photo"),
    ("Le squelette seul", "plus d'image : le mouvement devient un tableau"),
    ("Reconnaître le geste de tennis", "à vous ! et ce que le réseau regarde"),
    ("Soyez le classifieur", "la salle contre l'IA"),
]


def _pil(img):
    return Image.fromarray(img[:, :, ::-1].copy())


def _bgr(im):
    return np.asarray(im)[:, :, ::-1].copy()


def _title(d, p, w, title, hint):
    d.rectangle((0, 0, w, 56), fill=(20, 20, 20))
    d.text((20, 10), title, font=p.f_med, fill=YELLOW)
    d.text((w - 20, 16), hint, font=p.f_small, fill=(190, 190, 190), anchor="ra")


class Menu:
    goal = None

    def __init__(self, painter):
        self.p = painter

    def render(self, frame, w, h, now):
        im = Image.new("RGB", (w, h), BG)
        d = ImageDraw.Draw(im)
        p = self.p
        d.text((60, 40), "Comment un ordinateur reconnaît un geste", font=p.f_med, fill=YELLOW)
        d.text((60, 82), "Appuyez sur le numéro de l'étape.  M : revenir à ce menu depuis n'importe où.",
               font=p.f_small, fill=GREY)
        y = 145
        for i, (name, sub) in enumerate(STEPS):
            d.text((60, y), str(i + 1), font=p.f_med, fill=YELLOW)
            d.text((110, y), name, font=p.f_med, fill=WHITE)
            d.text((110, y + 38), sub, font=p.f_small, fill=GREY)
            y += 84
        d.text((60, h - 42), "E : banc d'essai (préparation, pas devant le public)     Q : quitter",
               font=p.f_small, fill=GREY)
        return _bgr(im)

    def handle_key(self, key):
        if ord("1") <= key < ord("1") + len(STEPS):
            self.goal = key - ord("0")
        elif key == ord("e"):
            self.goal = "essai"
        elif key in (ord("q"), 27):
            self.goal = "quit"
        return self.goal is None


# --------------------------------------------------------------------------- #
# Étape 1 : une vidéo = une pile d'images = des nombres
# --------------------------------------------------------------------------- #
class VideoStrip:
    """ESPACE : direct -> image figée -> la même en nombres -> ce qui change -> direct."""
    goal = "menu"
    SECONDS, THUMBS = 3.0, 8

    def __init__(self, painter):
        self.p = painter
        self.buf = collections.deque()
        self.mode, self.still, self.prev = 0, None, None

    def render(self, frame, w, h, now):
        frame = cv2.resize(frame, (w, h))
        tw, th = w // self.THUMBS, h // self.THUMBS
        self.buf.append((now, cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)))
        while self.buf[0][0] < now - self.SECONDS:
            self.buf.popleft()
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        moved = cv2.absdiff(gray, self.prev if self.prev is not None else gray) > 25   # > 25 : au-dessus du bruit du capteur
        self.prev = gray
        if self.mode == 3:                           # le seul écran où l'on compte vraiment ce qui change
            big = (frame * 0.25).astype(np.uint8)
            big[moved] = (90, 235, 255)
            self.changed = 0.8 * getattr(self, "changed", 0.0) + 0.2 * float(moved.mean())
        elif self.mode == 0 or self.still is None:
            self.still = frame
            big = frame.copy()
        else:
            big = self.still.copy()
            if self.mode == 2:
                self.p.pixels(big, 40, numbers_only=False)
        items = list(self.buf)
        y0 = h - th - 72
        if self.mode in (0, 1):
            for i in range(self.THUMBS):
                big[y0:y0 + th, i * tw:(i + 1) * tw] = items[int(i * (len(items) - 1) / (self.THUMBS - 1))][1]
        im = _pil(big)
        d = ImageDraw.Draw(im)
        p = self.p
        _title(d, p, w, "1. Une vidéo, c'est quoi ?", "ESPACE : suite     M : menu")
        d.rectangle((0, h - 72, w, h), fill=(20, 20, 20))
        n = len(items)
        millions = n * frame.shape[0] * frame.shape[1] * 3 / 1e6
        text = [f"{self.SECONDS:.0f} secondes = {n} images de {frame.shape[1]} × {frame.shape[0]} points × 3 couleurs = {millions:.0f} millions de nombres, immobile ou non.",
                "Une seule image : que fait cette personne ? Va-t-elle lever le bras, ou le baisser ?",
                "Pour l'ordinateur, il n'y a que ces nombres. Reconnaître une action : passer d'eux à un mot.",
                f"Caméra fixe : en jaune, ce qui change d'une image à la suivante ({getattr(self, 'changed', 0.0):.0%} des points). Le mouvement, c'est ça."][self.mode]
        d.text((w // 2, h - 36), text, font=p.f_small, fill=WHITE, anchor="mm")
        return _bgr(im)

    def handle_key(self, key):
        if key == 32:
            self.mode = (self.mode + 1) % 4
        return key not in (27, ord("q"), ord("m"))


# --------------------------------------------------------------------------- #
# Étape 2 : un vrai CNN vidéo (R3D-18 entraîné sur Kinetics-400) + Grad-CAM
# --------------------------------------------------------------------------- #
class VideoCNN:
    _model, _cats = None, None
    MEAN = np.array([0.43216, 0.394666, 0.37645], np.float32)
    STD = np.array([0.22803, 0.22145, 0.216989], np.float32)

    @classmethod
    def load(cls):
        if cls._model is None:
            import torch
            from torchvision.models.video import R3D_18_Weights, r3d_18
            torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
            w = R3D_18_Weights.DEFAULT
            cls._cats = w.meta["categories"]
            cls._model = r3d_18(weights=w).eval()
        return cls._model

    @classmethod
    def preload(cls):
        try:
            cls.load()
        except Exception as e:
            print("CNN vidéo (étape 2) indisponible :", e)

    @classmethod
    def analyze(cls, frames_bgr):
        """Extraits de 16 images carrées BGR -> ([(action, proba)] top 5, moyenne sur les extraits,
        carte (T, H, W) 0..1 de la 1re réponse sur l'extrait où elle est la plus sûre, n° de cet extrait)."""
        import torch
        model = cls.load()
        x = np.stack([[cv2.resize(f, (112, 112), interpolation=cv2.INTER_AREA)[:, :, ::-1] for f in clip] for clip in frames_bgr]).astype(np.float32) / 255
        x = torch.from_numpy((x - cls.MEAN) / cls.STD).permute(0, 4, 1, 2, 3)
        feats = {}
        hook = model.layer4.register_forward_hook(lambda m, i, o: feats.update(o=o))
        out = model(x)
        hook.remove()
        probs = out.softmax(1)
        top = probs.mean(0).topk(5)
        best = int(probs[:, top.indices[0]].argmax())
        g = torch.autograd.grad(out[best, top.indices[0]], feats["o"])[0][best]
        cam = (g.mean((1, 2, 3), keepdim=True) * feats["o"][best]).sum(0).clamp(min=0).detach().numpy()
        cam = cam / (cam.max() + 1e-6)
        return [(cls._cats[i], p) for p, i in zip(top.values.tolist(), top.indices.tolist())], cam, best


class VideoCNNStage:
    """ESPACE : 3, 2, 1, on filme 2 s -> le CNN répond, et sa carte s'affiche sur la vidéo rejouée."""
    goal = "menu"
    RECORD_S, N_FRAMES, CLIP_FPS, N_CLIPS, SIDE = 2.0, 16, 15.0, 3, 560

    def __init__(self, painter):
        self.p = painter
        self.phase, self.t_end = "idle", 0.0
        self.rec, self.frames, self.top, self.cam, self.error = [], None, None, None, None
        self.show_cam, self.show_info = True, False

    def _infer(self):
        try:
            # Le réseau a appris sur 16 images à 15 img/s (~1 s) : on lui donne la même vitesse.
            times = np.array([t for t, _ in self.rec])
            at = np.arange(times[0], times[-1], 1 / self.CLIP_FPS)
            seq = [self.rec[int(np.argmin(np.abs(times - t)))][1] for t in at]
            starts = np.linspace(0, max(0, len(seq) - self.N_FRAMES), self.N_CLIPS).astype(int)
            clips = [[seq[min(i, len(seq) - 1)] for i in range(a, a + self.N_FRAMES)] for a in starts]
            self.top, self.cam, best = VideoCNN.analyze(clips)
            self.frames = clips[best]
        except Exception as e:
            self.error = f"Erreur : {e}"
        self.phase = "result"

    def _square(self, frame):
        h, w = frame.shape[:2]
        s = int(min(h, w) * 0.875)                   # 112 / 128 : le recadrage appris par le réseau
        x0, y0 = (w - s) // 2, (h - s) // 2
        return cv2.resize(frame[y0:y0 + s, x0:x0 + s], (self.SIDE, self.SIDE), interpolation=cv2.INTER_AREA)

    def render(self, frame, w, h, now):
        p = self.p
        sq = self._square(frame)
        if self.phase == "countdown" and now >= self.t_end:
            self.phase, self.t_end, self.rec = "record", now + self.RECORD_S, []
        if self.phase == "record":
            self.rec.append((now, sq))
            if now >= self.t_end:
                self.phase = "wait"
                threading.Thread(target=self._infer, daemon=True).start()
        if self.phase == "result" and self.top:
            i = int(now * 8) % len(self.frames)
            sq = self.frames[i].copy()
            if self.show_cam:
                c = self.cam[min(len(self.cam) - 1, i * len(self.cam) // len(self.frames))]
                c = cv2.resize(c, (self.SIDE, self.SIDE), interpolation=cv2.INTER_CUBIC)
                heat = cv2.applyColorMap((np.clip(c, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
                sq = cv2.addWeighted(sq, 0.55, heat, 0.45, 0)
        canvas = np.full((h, w, 3), BG[::-1], np.uint8)
        s = min(self.SIDE, h - 140)
        canvas[66:66 + s, 20:20 + s] = cv2.resize(sq, (s, s))
        im = _pil(canvas)
        d = ImageDraw.Draw(im)
        _title(d, p, w, "2. Un CNN regarde la vidéo", "ESPACE : filmer    C : carte    I : fiche    M : menu")
        x0 = s + 60
        if self.phase == "countdown":
            d.text((20 + s // 2, 66 + s // 2), str(int(np.ceil(self.t_end - now))), font=p.f_huge, fill=WHITE,
                   anchor="mm", stroke_width=6, stroke_fill=(0, 0, 0))
        elif self.phase == "record":
            d.text((20 + s // 2, 90), "On filme : bougez !", font=p.f_med, fill=WHITE, anchor="mt", stroke_width=3, stroke_fill=(0, 0, 0))
        y = 90
        if self.show_info:
            self._fiche(d, x0, 76)
        elif self.phase == "idle":
            for t in ["Un réseau qui connaît 400 actions, appris sur", "environ 240 000 extraits de vidéos YouTube.", "",
                      "Ses filtres glissent dans l'image ET dans le temps.", "", "Faites une action, puis on regarde sa réponse.", "",
                      "I : la fiche du réseau"]:
                d.text((x0, y), t, font=p.f_small, fill=WHITE); y += 34
        elif self.phase == "wait":
            d.text((x0, y), "Le réseau calcule...", font=p.f_med, fill=WHITE)
        elif self.phase == "result":
            if self.error or not self.top:
                d.text((x0, y), self.error or "Pas de réponse", font=p.f_small, fill=(240, 120, 120))
            else:
                d.text((x0, y), "Sa réponse", font=p.f_med, fill=YELLOW); y += 50
                bar = w - x0 - 110
                for name, pr in self.top:
                    d.text((x0, y), ACTIONS_FR.get(name, name), font=p.f_small, fill=WHITE)
                    d.rounded_rectangle((x0, y + 32, x0 + bar, y + 44), 4, fill=(70, 70, 70))
                    d.rounded_rectangle((x0, y + 32, x0 + max(6, int(bar * pr)), y + 44), 4, fill=(42, 120, 214))
                    d.text((w - 30, y + 26), f"{pr:.0%}", font=p.f_small, fill=WHITE, anchor="ra")
                    y += 62
                d.text((x0, y + 8), "En rouge : ce qui a le plus pesé dans sa réponse.", font=p.f_small, fill=WHITE)
                d.text((x0, y + 40), "Vous, ou le décor ?", font=p.f_med, fill=YELLOW)
        d.text((w // 2, h - 30), "Il ne connaît qu'un seul mot pour le tennis : pas de revers, pas de coup droit. Il nous faut autre chose.",
               font=p.f_small, fill=GREY, anchor="mm")
        return _bgr(im)

    def _fiche(self, d, x, y):
        p = self.p
        for font, color, text, dy in [
                (p.f_key, YELLOW, "Le réseau : R3D-18 (Tran et al., 2018)", 30),
                (p.f_small, WHITE, "Un ResNet en 3D : 18 couches, 33 millions de réglages.", 28),
                (p.f_small, WHITE, "Il reçoit 16 images de 112 × 112, soit environ 1 seconde.", 28),
                (p.f_small, WHITE, "64 filtres, puis 128, 256, 512, et enfin 400 scores.", 28),
                (p.f_small, WHITE, "À chaque étage, moins de détails, plus de sens.", 42),
                (p.f_key, YELLOW, "Ses données : Kinetics-400 (DeepMind, 2017)", 30),
                (p.f_small, WHITE, "400 actions, environ 240 000 extraits YouTube de 10 s,", 28),
                (p.f_small, WHITE, "étiquetés à la main. Personne ici n'en fait partie !", 42),
                (p.f_key, YELLOW, "Son score, sur des vidéos Kinetics mises de côté", 30),
                (p.f_small, WHITE, "1re réponse juste : 63 fois sur 100.", 28),
                (p.f_small, WHITE, "Bonne réponse parmi ses 5 premières : 83 fois sur 100.", 42),
                (p.f_key, YELLOW, "La carte rouge : Grad-CAM", 30),
                (p.f_small, WHITE, "Remonte la réponse du réseau jusqu'à son dernier étage,", 28),
                (p.f_small, WHITE, "une grille de 7 × 7 cases : d'où son aspect flou.", 28)]:
            d.text((x, y), text, font=font, fill=color)
            y += dy

    def handle_key(self, key):
        if key == ord("i"):
            self.show_info = not self.show_info
        elif key == 32 and self.phase in ("idle", "result"):
            self.phase, self.t_end, self.top, self.error = "countdown", time.time() + 3, None, None
        elif key == ord("c"):
            self.show_cam = not self.show_cam
        return key not in (27, ord("q"), ord("m"))


# --------------------------------------------------------------------------- #
# Étape 3 : prise de la photo, ensuite explain.Explainer prend le relais
# --------------------------------------------------------------------------- #
class PhotoStage:
    goal = "menu"

    def __init__(self, painter):
        self.p = painter
        self.t_end, self.photo, self.done = None, None, False

    def render(self, frame, w, h, now):
        im = cv2.resize(frame, (w, h))
        if self.t_end is not None and now >= self.t_end:
            self.photo, self.goal, self.done = frame.copy(), "photo", True
        pi = _pil(im)
        d = ImageDraw.Draw(pi)
        _title(d, self.p, w, "3. Du CNN au squelette", "ESPACE : photo     M : menu")
        if self.t_end is not None:
            d.text((w // 2, h // 2), str(int(np.ceil(self.t_end - now))), font=self.p.f_huge, fill=WHITE,
                   anchor="mm", stroke_width=6, stroke_fill=(0, 0, 0))
        return _bgr(pi)

    def handle_key(self, key):
        if key == 32 and self.t_end is None:
            self.t_end = time.time() + 3
        return key not in (27, ord("q"), ord("m"))


# --------------------------------------------------------------------------- #
# Étape 4 : le mouvement vu comme une image
# --------------------------------------------------------------------------- #
def draw_movement(img, p, lm, now):
    """Panneau : lignes = coordonnées des 33 points, colonnes = temps, cadre = filtre du CNN."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = int(w * 0.5), 100, w - 30, int(h * 0.72)
    img[y0 - 40:y1 + 100, x0 - 20:x1 + 20] = (img[y0 - 40:y1 + 100, x0 - 20:x1 + 20] * 0.25 + 12).astype(np.uint8)
    if lm is None or len(lm) < 5:
        pi = _pil(img); d = ImageDraw.Draw(pi)
        d.text((x0, y0), "Placez-vous devant la caméra, corps entier visible", font=p.f_small, fill=WHITE)
        img[:] = _bgr(pi)
        return
    torso = np.linalg.norm(lm[:, 11] - lm[:, 23], axis=-1).mean() + 1e-6
    m = (lm - lm[:, [23, 24]].mean(1, keepdims=True)) / torso
    m = m.reshape(len(m), -1).T                                  # (99, T)
    u = np.clip((m + 2) / 4, 0, 1)
    cell = cv2.resize((u * 255).astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    img[y0:y1, x0:x1] = cv2.applyColorMap(cell, cv2.COLORMAP_VIRIDIS)
    T = len(lm)
    kw = max(6, int((x1 - x0) * 5 / T))                          # filtre de 5 images du CNN
    kx = x0 + int(((now * 0.25) % 1.0) * (x1 - x0 - kw))
    cv2.rectangle(img, (kx, y0), (kx + kw, y1), (255, 255, 255), 3)
    pi = _pil(img); d = ImageDraw.Draw(pi)
    d.text((x0, y0 - 34), "Ce que reçoit le réseau : une image du mouvement", font=p.f_key, fill=YELLOW)
    d.text((x1, y1 + 6), "temps →", font=p.f_small, fill=WHITE, anchor="ra")
    d.text((x0, y1 + 6), "33 points × (x, y, z)", font=p.f_small, fill=WHITE)
    d.text((x0, y1 + 36), "Le filtre (cadre blanc) glisse dans le temps :", font=p.f_small, fill=WHITE)
    d.text((x0, y1 + 62), "il cherche des motifs, comme sur une photo.", font=p.f_small, fill=WHITE)
    img[:] = _bgr(pi)


# --------------------------------------------------------------------------- #
# Étape 5 : ce que le réseau regarde
# --------------------------------------------------------------------------- #
GROUPS = [("bras de la raquette", RACKET_ARM), ("autre bras", FREE_ARM), ("jambes et bassin", LEGS), ("tête", HEAD)]


def make_attention(lm, att, label):
    tot = att.sum() + 1e-6
    shares = sorted(((float(att[:, j].sum() / tot), n) for n, j in GROUPS), reverse=True)
    return {"lm": lm, "att": att / (att.max() + 1e-6), "label": label, "shares": shares}


def draw_attention(img, p, a, now):
    """Le geste rejoué : plus un point est gros et rouge, plus il a pesé dans la réponse."""
    h = img.shape[0]
    x0, y0, x1, y1 = 20, 70, 390, h - 190
    roi = img[y0:y1 + 130, x0:x1]
    roi[:] = (roi * 0.15 + 12).astype(np.uint8)
    lm, att = a["lm"], a["att"]
    T = len(lm)
    f = int(now * TARGET_FPS * 0.75) % T
    xy = lm[:, :, :2]
    lo, hi = xy.reshape(-1, 2).min(0), xy.reshape(-1, 2).max(0)
    s = min((x1 - x0) / (hi[0] - lo[0] + 1e-6), (y1 - y0 - 40) / (hi[1] - lo[1] + 1e-6)) * 0.9
    c = (lo + hi) / 2
    pts = [(int((x0 + x1) / 2 + (q[0] - c[0]) * s), int((y0 + y1 + 40) / 2 - (q[1] - c[1]) * s)) for q in xy[f]]
    for u, v in POSE_CONNECTIONS:
        cv2.line(img, pts[u], pts[v], (150, 150, 150), 3, cv2.LINE_AA)
    w = att[max(0, f - 2):f + 3].mean(0)                         # léger lissage du clignotement
    for j in np.argsort(w):
        cv2.circle(img, pts[j], 3 + int(20 * w[j]), (40, 60, 255) if w[j] > 0.15 else (200, 200, 200), -1, cv2.LINE_AA)
    # Quand le réseau regarde, dans le temps.
    prof = att.sum(1); prof = prof / (prof.max() + 1e-6)
    by = y1 + 8
    for i in range(T):
        xa = x0 + 10 + int(i * (x1 - x0 - 20) / T)
        cv2.line(img, (xa, by + 28), (xa, by + 28 - int(26 * prof[i])), (40, 60, 255), 2)
    cur = x0 + 10 + int(f * (x1 - x0 - 20) / T)
    cv2.line(img, (cur, by), (cur, by + 30), (255, 255, 255), 2)
    pi = _pil(img); d = ImageDraw.Draw(pi)
    d.text((x0 + 10, y0 + 6), "Ce que le réseau regarde", font=p.f_key, fill=YELLOW)
    y = by + 36
    for share, name in a["shares"][:3]:
        d.text((x0 + 10, y), f"{share:.0%}  {name}", font=p.f_small, fill=WHITE); y += 28
    img[:] = _bgr(pi)


# --------------------------------------------------------------------------- #
# Banc d'essai : gestes guidés, sauvés avec leur étiquette, pour mesurer le direct
# --------------------------------------------------------------------------- #
PROMPTS = {**HEADS_FR, NEUTRAL: "BOUGEZ SANS GESTE DE TENNIS"}


class Essai:
    PAUSE_S, COUNT_S, RECORD_S, WINDOW_S = 2.5, 3.0, 3.0, 4.0

    def __init__(self, reps=5):
        rng = np.random.default_rng()
        self.plan = list(rng.permutation((HEADS + [NEUTRAL]) * reps))
        self.i, self.phase, self.t_end, self.good, self.last = 0, "pause", time.time() + self.PAUSE_S, 0, ""
        self.folder = os.path.join(HERE, "data", "essai", time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.folder, exist_ok=True)

    @property
    def done(self):
        return self.i >= len(self.plan)

    def update(self, now, get_window, model):
        """-> (message, compte à rebours). Appelé à chaque image du flux de la caméra."""
        if self.done:
            return f"Terminé : {self.good} / {len(self.plan)} bons. Dossier : {os.path.basename(self.folder)}.  M : menu", None
        label = str(self.plan[self.i])
        head = f"{self.i + 1}/{len(self.plan)}  "
        if self.phase == "pause":
            if now >= self.t_end:
                self.phase, self.t_end = "count", now + self.COUNT_S
            return f"{self.last}   Prochain : {PROMPTS[label]}", None
        if self.phase == "count":
            if now >= self.t_end:
                self.phase, self.t_end = "record", now + self.RECORD_S
            return head + PROMPTS[label], str(int(np.ceil(self.t_end - now)))
        if now < self.t_end:
            return head + "À VOUS : " + PROMPTS[label], None
        lm = get_window(self.WINDOW_S)
        if lm is None or len(lm) < 10:
            self.last = "(corps pas vu : essai perdu)"
        else:
            probs = model(lm)
            k = int(np.argmax(probs))
            said = HEADS[k] if probs[k] >= 0.5 else NEUTRAL
            self.good += said == label
            self.last = ("OK" if said == label else f"raté : le modèle a dit {PROMPTS[said]}")
            np.savez(os.path.join(self.folder, f"{self.i:02d}_{label}.npz"), world_landmarks=lm, fps=TARGET_FPS,
                     label=label, probs=probs, model=model.path)
            print(f"{self.i + 1:2d} {label:10s} -> {said:10s} " + " ".join(f"{v:.2f}" for v in probs))
        self.i += 1
        self.phase, self.t_end = "pause", now + self.PAUSE_S
        return self.last, None
