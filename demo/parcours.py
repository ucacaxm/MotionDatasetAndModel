"""Le parcours de la démo (atelier d'1 h) : menu, étapes sur la vidéo, panneaux du squelette, banc d'essai.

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
    ("Image et apprentissage profond", "des nombres, des neurones, des filtres, puis la vidéo"),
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
# Filtres 3 × 3 faits à la main pour l'étape 1 : les mêmes motifs que ceux appris par le CNN (étape 3).
HAND_FILTERS = [("bords verticaux", np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)),
                ("bords horizontaux", np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float32))]


class VideoStrip:
    """ESPACE : image en direct -> la même en nombres -> un petit réseau de neurones -> réseau complètement connecté
    -> un filtre qui glisse -> le CNN apprend ses filtres -> la vidéo (3 s enregistrées) -> une image figée de cette vidéo
    -> ce qui change d'une image à la suivante -> image en direct."""
    LIVE, STILL, NUM, NN, FC, FILTER, TRAIN, MOTION, VIDEO = range(9)
    ORDER = [LIVE, NUM, NN, FC, FILTER, TRAIN, VIDEO, STILL, MOTION]
    goal = "menu"
    SECONDS, THUMBS = 3.0, 8
    CELL = 40                                        # taille d'une case de l'image en nombres
    SWEEP_S = 12.0                                   # durée du passage du filtre sur toute l'image

    def __init__(self, painter):
        self.p = painter
        self.buf = collections.deque()
        self.mode, self.still, self.prev = self.LIVE, None, None
        self.filter_idx, self.t_filter, self.filtered = 0, 0.0, None
        self.fc, self.traj = None, None
        self.clock, self.t_last, self.paused = 0.0, None, False   # horloge des animations, arrêtée par P

    # -- écran « un petit réseau de neurones » : 4 entrées, 2 couches cachées, 2 sorties -------------- #
    NN_SIZES = [4, 5, 5, 2]
    # Exemple météo : la pression chute, la pluie arrive. Le réseau reçoit les mesures ramenées entre 0 et 1
    # (température ÷ 30, pression : écart à 990 hPa ÷ 40).
    NN_IN = [("température hier", "16 °C", 16 / 30), ("température aujourd'hui", "13 °C", 13 / 30),
             ("pression hier", "1021 hPa", (1021 - 990) / 40), ("pression aujourd'hui", "1006 hPa", (1006 - 990) / 40)]
    NN_INPUT = np.round([v for _, _, v in NN_IN], 2)
    NN_OUT = ["il va pleuvoir", "du soleil"]
    NN_X = [300, 540, 780, 1020]
    NN_STEP_S = 3.0                                  # un neurone détaillé toutes les 3 s

    def _nn(self):
        """Poids fixes (tirés une fois) et passage avant : somme pondérée, puis on garde si positif."""
        if not hasattr(self, "nn_w"):
            rng = np.random.default_rng(109)           # graine choisie : des neurones actifs, une sortie nette
            self.nn_w = [np.round(rng.normal(0, 1, (a, b)), 1) + 0.0 for a, b in zip(self.NN_SIZES, self.NN_SIZES[1:])]
            vals = [self.NN_INPUT]
            for k, wm in enumerate(self.nn_w):
                z = vals[-1] @ wm
                vals.append(np.maximum(z, 0) if k < len(self.nn_w) - 1 else z)
            e = np.exp(vals[-1] - vals[-1].max())
            self.nn_vals, self.nn_prob = vals, e / e.sum()
        return self.nn_w, self.nn_vals

    def _nn_draw(self, w, h):
        weights, vals = self._nn()
        canvas = np.full((h, w, 3), BG[::-1], np.uint8)
        xs = self.NN_X
        pos = [[(x, int(y)) for y in np.linspace(150, 470, n)] for x, n in zip(xs, self.NN_SIZES)]
        pos[-1] = [(xs[-1], 240), (xs[-1], 380)]
        hidden = [(l, j) for l in range(1, len(self.NN_SIZES)) for j in range(self.NN_SIZES[l])]
        hl, hj = hidden[int(self.clock / self.NN_STEP_S) % len(hidden)]   # le neurone détaillé
        for l, wm in enumerate(weights):
            for i, a in enumerate(pos[l]):
                for j, b in enumerate(pos[l + 1]):
                    v = wm[i, j]
                    mine = l + 1 == hl and j == hj
                    col = (90, 210, 255) if mine else (214, 120, 42) if v > 0 else (60, 80, 214)   # BGR : bleu +, rouge -
                    cv2.line(canvas, a, b, col, max(1, int(abs(v) * 3)) + (1 if mine else 0), cv2.LINE_AA)
        for l, layer in enumerate(pos):
            for j, c in enumerate(layer):
                mine = l == hl and j == hj
                cv2.circle(canvas, c, 32, (60, 60, 60), -1, cv2.LINE_AA)
                cv2.circle(canvas, c, 32, (90, 210, 255) if mine else (230, 230, 230), 4 if mine else 2, cv2.LINE_AA)
        return canvas, pos, (hl, hj)

    def _nn_panel(self, d, w, pos, focus):
        p = self.p
        weights, vals = self._nn()
        fr = lambda v: f"{v:.2f}".replace(".", ",")
        for l, layer in enumerate(pos):
            for j, (x, y) in enumerate(layer):
                d.text((x, y), fr(vals[l][j]), font=p.f_small, fill=WHITE, anchor="mm")
        for x, t in zip(self.NN_X, ["4 entrées", "couche cachée 1", "couche cachée 2", "2 sorties"]):
            d.text((x, 96), t, font=p.f_key, fill=YELLOW, anchor="mm")
        for (x, y), (name, measure, _) in zip(pos[0], self.NN_IN):
            d.text((x - 44, y - 14), name, font=p.f_small, fill=WHITE, anchor="rm")
            d.text((x - 44, y + 14), measure, font=p.f_key, fill=YELLOW, anchor="rm")
        d.text((40, 504), "(mesures ramenées entre 0 et 1)", font=p.f_small, fill=GREY)
        for (x, y), name, pr in zip(pos[-1], self.NN_OUT, self.nn_prob):
            d.text((x + 46, y - 14), name, font=p.f_key, fill=WHITE)
            d.text((x + 50, y + 22), f"{pr:.0%}", font=p.f_small, fill=YELLOW)
        n = sum(a * b for a, b in zip(self.NN_SIZES, self.NN_SIZES[1:]))
        d.text((w - 20, 504), f"{n} poids (les traits)", font=p.f_small, fill=GREY, anchor="rm")
        hl, hj = focus
        xin, wcol = vals[hl - 1], weights[hl - 1][:, hj]
        terms = " + ".join(f"{fr(a)} × ({f'{b:+.1f}'.replace('.', ',')})" for a, b in zip(xin, wcol))
        z = float(xin @ wcol)
        last = hl == len(self.NN_SIZES) - 1
        end = f" = {fr(z)}" if last else f" = {fr(z)}  →  {'on garde' if z > 0 else 'négatif : 0'}"
        y = 556
        d.text((60, y), "Un neurone (en jaune) : chaque entrée × son poids, puis on additionne" +
               ("." if last else " ; s'il est négatif, il vaut 0."), font=p.f_small, fill=WHITE)
        d.text((60, y + 40), terms + end, font=p.f_small, fill=YELLOW)

    def _fc_view(self, w, h):
        """Chaque neurone relié à chaque case de l'image : un écheveau de fils (calculé une fois)."""
        if self.fc is not None:
            return self.fc
        big = (self.still * 0.35).astype(np.uint8)
        c = self.CELL
        gh, gw = (h - 72) // c, w // c
        neurons = [(w - 70, int(y)) for y in np.linspace(250, h - 130, 5)]
        # Les fils des autres neurones en gris, ceux du premier en jaune par-dessus.
        for alpha, group, col in [(0.3, neurons[1:], (200, 200, 200)), (0.8, neurons[:1], (90, 210, 255))]:
            lines = np.zeros_like(big)
            for nx, ny in group:
                for gy in range(gh):
                    for gx in range(gw - 3):
                        cv2.line(lines, (gx * c + c // 2, gy * c + c // 2), (nx, ny), col, 1, cv2.LINE_AA)
            big = cv2.add(big, (lines * alpha).astype(np.uint8))
        for gy in range(gh):
            for gx in range(gw - 3):
                cv2.circle(big, (gx * c + c // 2, gy * c + c // 2), 3, (255, 255, 255), -1, cv2.LINE_AA)
        for k, (nx, ny) in enumerate(neurons):
            cv2.circle(big, (nx, ny), 22, (42, 120, 214), -1, cv2.LINE_AA)
            cv2.circle(big, (nx, ny), 22, (90, 210, 255) if k == 0 else (255, 255, 255), 3, cv2.LINE_AA)
        self.fc = big
        return big

    def _fc_panel(self, d, w, h):
        p = self.p
        n = h * w * 3
        fr = lambda v: f"{v:,}".replace(",", " ")
        x0, y0 = 30, 76
        d.rounded_rectangle((x0 - 14, y0 - 8, x0 + 700, y0 + 196), 10, fill=(20, 20, 20))
        for font, col, text in [(p.f_key, YELLOW, "Un réseau « complètement connecté »"),
                                (p.f_small, WHITE, f"Chaque neurone est relié à chacun des {fr(n)} nombres :"),
                                (p.f_small, WHITE, f"{fr(n)} poids à régler, pour UN seul neurone."),
                                (p.f_small, WHITE, f"1 000 neurones : {f"{n * 1000 / 1e9:.1f}".replace(".", ",")} milliards de poids, pour une seule image."),
                                (p.f_small, WHITE, "Et un bras en haut à gauche ou en bas à droite :"),
                                (p.f_small, WHITE, "pour lui, deux choses sans rapport, à apprendre deux fois.")]:
            d.text((x0, y0), text, font=font, fill=col)
            y0 += 32

    # -- mise en page des écrans « filtre » : image à gauche, encadré fixe à droite -------------- #
    PANEL_W = 420

    def _layout(self, big, w, h):
        """L'image réduite dans la partie gauche ; la colonne de droite reste libre pour l'encadré."""
        iw = w - self.PANEL_W - 20
        ih = min(h - 72 - 66 - 10, iw * big.shape[0] // big.shape[1])
        canvas = np.full((h, w, 3), BG[::-1], np.uint8)
        canvas[66:66 + ih, 10:10 + iw] = cv2.resize(big, (iw, ih), interpolation=cv2.INTER_AREA)
        return canvas, w - self.PANEL_W + 10

    def _table(self, d, x, y, vals, cs=46, weights=False, fmt="{:+.0f}"):
        """Un tableau 3 × 3 : nombres de l'image (gris) ou poids du filtre (bleu +, rouge -)."""
        p = self.p
        for r in range(3):
            for q in range(3):
                v = float(vals[r, q])
                box = (x + q * cs, y + r * cs, x + (q + 1) * cs - 3, y + (r + 1) * cs - 3)
                if weights:
                    a = min(1.0, abs(v) / 2)
                    col = tuple(int(70 + (c - 70) * a) for c in ((42, 120, 214) if v > 0 else (214, 80, 60)))
                    d.rectangle(box, fill=col)
                    text = "0" if abs(v) < 0.05 else fmt.format(v)
                    d.text((box[0] + cs // 2 - 1, box[1] + cs // 2 - 1), text, font=p.f_small, fill=WHITE, anchor="mm")
                else:
                    g = int(v)
                    d.rectangle(box, fill=(g, g, g))
                    d.text((box[0] + cs // 2 - 1, box[1] + cs // 2 - 1), str(g), font=p.f_small,
                           fill=(0, 0, 0) if g > 128 else WHITE, anchor="mm")

    # -- écran « filtre qui glisse » ---------------------------------------------------------- #
    def _start_filter(self):
        """Calcule une fois le résultat du filtre sur l'image figée ; le balayage ne fait que le dévoiler."""
        self.t_filter = self.clock
        gray = cv2.cvtColor(self.still, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        c = self.CELL
        self.grid = cv2.resize(gray, (w // c, h // c), interpolation=cv2.INTER_AREA).astype(np.float32)
        self.filtered = self._apply(gray, HAND_FILTERS[self.filter_idx][1])

    @staticmethod
    def _apply(gray, k, scale=None):
        """Le filtre sur toute l'image (calculé sur des cases de 4 points pour être lisible) -> image BGR."""
        h, w = gray.shape
        small = cv2.resize(gray, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
        r = np.abs(cv2.filter2D(small, -1, k))
        r = np.clip(r / (scale or np.percentile(r, 99) + 1e-6), 0, 1)
        return cv2.cvtColor(cv2.resize((r * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR),
                            cv2.COLOR_GRAY2BGR)

    def _filter_view(self):
        """L'image figée ; derrière le cadre jaune qui glisse, le résultat du filtre apparaît."""
        big = self.still.copy()
        gh, gw = self.grid.shape
        n = (gh - 2) * (gw - 2)                      # positions du centre du filtre (3 × 3 cases)
        i = min(n - 1, int((self.clock - self.t_filter) / self.SWEEP_S * n))
        cy, cx = 1 + i // (gw - 2), 1 + i % (gw - 2)
        c = self.CELL
        if self.clock - self.t_filter > self.SWEEP_S:
            big[:] = self.filtered
        else:
            big[:cy * c] = self.filtered[:cy * c]
            big[cy * c:(cy + 1) * c, :(cx + 1) * c] = self.filtered[cy * c:(cy + 1) * c, :(cx + 1) * c]
            cv2.rectangle(big, ((cx - 1) * c, (cy - 1) * c), ((cx + 2) * c, (cy + 2) * c), (90, 210, 255), 6)
        return big, self.grid[cy - 1:cy + 2, cx - 1:cx + 2]

    def _filter_panel(self, d, x0, patch):
        """Colonne fixe : les 9 nombres sous le cadre jaune, × les 9 poids, = le résultat."""
        p = self.p
        name, k = HAND_FILTERS[self.filter_idx]
        y = 76
        d.text((x0, y), f"Filtre « {name} »", font=p.f_key, fill=YELLOW); y += 44
        d.text((x0, y), "Sous le cadre jaune :", font=p.f_small, fill=WHITE); y += 32
        self._table(d, x0 + 20, y, patch); y += 3 * 46 + 10
        d.text((x0, y), "× les 9 poids du filtre :", font=p.f_small, fill=WHITE); y += 32
        self._table(d, x0 + 20, y, k, weights=True); y += 3 * 46 + 14
        d.text((x0, y), "= ", font=p.f_med, fill=WHITE)
        d.text((x0 + 40, y), f"{abs(float(np.sum(patch * k))):.0f}", font=p.f_med, fill=YELLOW)
        d.text((x0 + 120, y + 8), "(clair si grand)", font=p.f_small, fill=GREY)

    # -- écran « le CNN apprend ses filtres » --------------------------------------------------- #
    TRAIN_S = 14.0                                   # durée de l'animation de l'apprentissage

    def _start_train(self):
        """Une vraie descente de gradient sur les 9 poids, à partir de poids au hasard.
        Exemple montré au filtre : où sont les bords verticaux (réponse du filtre fait à la main).
        Calculée d'avance (9 poids : instantané), puis rejouée lentement."""
        self.t_train = self.clock
        gray = cv2.cvtColor(self.still, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        small = cv2.resize(gray, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        target_k = HAND_FILTERS[0][1]
        target = cv2.filter2D(small, -1, target_k)
        H, W = small.shape
        X = np.stack([small[r:H - 2 + r, q:W - 2 + q].ravel() for r in range(3) for q in range(3)], 1)
        y = target[1:-1, 1:-1].ravel()
        C, b = X.T @ X / len(y), X.T @ y / len(y)
        # Pas d'apprentissage adapté à chaque direction (comme Adam, en plus simple) : converge en quelques centaines de pas.
        lam, V = np.linalg.eigh(C)
        precond = V @ np.diag(1 / np.sqrt(lam + 1e-4)) @ V.T
        lam = np.maximum(lam, 0)                     # image toute unie (caméra masquée) : rien à apprendre, mais pas de plantage
        lr = 0.8 / np.sqrt(lam.max() + 1e-8)         # stable : les valeurs propres de precond @ C sont les sqrt(lam)
        k = np.random.default_rng().normal(0, 1, 9)
        traj, losses = [], []
        for _ in range(3000):
            traj.append(k.copy())
            losses.append(float(k @ C @ k - 2 * b @ k + y @ y / len(y)))
            k = k - lr * precond @ (C @ k - b)
        # Le filtre finit par retrouver exactement la cible : l'erreur tend vers 0, et les arrondis de la formule
        # développée peuvent la rendre très légèrement négative (log impossible). On la borne au-dessus de 0.
        losses = np.nan_to_num(np.array(losses), nan=0.0, posinf=0.0)
        self.traj, self.losses = np.array(traj), np.maximum(losses, losses[0] * 1e-6 + 1e-12)
        self.train_gray = gray
        self.train_scale = float(np.percentile(np.abs(target), 99) * 255 + 1e-6)

    def _train_step(self):
        n = len(self.traj)
        u = min(1.0, (self.clock - self.t_train) / self.TRAIN_S)
        return min(n - 1, int(n * (u ** 3)))         # au début lentement : on voit les premiers pas

    def _train_view(self):
        i = self._train_step()
        k = self.traj[i].reshape(3, 3).astype(np.float32)
        return self._apply(self.train_gray, k, scale=self.train_scale), k, i

    def _train_panel(self, d, x0, k, i):
        p = self.p
        y = 76
        d.text((x0, y), "Le CNN apprend ses filtres", font=p.f_key, fill=YELLOW); y += 44
        d.text((x0, y), f"Essai n° {i + 1} : les 9 poids", font=p.f_small, fill=WHITE); y += 32
        self._table(d, x0 + 20, y, k, weights=True, fmt="{:+.1f}"); y += 3 * 46 + 16
        d.text((x0, y), "Ses erreurs :", font=p.f_small, fill=WHITE); y += 34
        logs = np.log(self.losses + 1e-6)
        lo, hi = logs.min(), logs.max()
        pts = [(x0 + int(j * 360 / (len(logs) - 1)), y + 90 - int(90 * (logs[j] - lo) / (hi - lo + 1e-6))) for j in range(i + 1)]
        d.rectangle((x0, y, x0 + 360, y + 90), outline=(90, 90, 90))
        if len(pts) > 1:
            d.line(pts, fill=(214, 80, 60), width=3)
        y += 104
        for t in ["Au départ, 9 poids au hasard.", "On lui montre où sont les bords.",
                  "À chaque essai, on corrige un peu", "les poids pour moins se tromper,", "comme ceux du réseau connecté."]:
            d.text((x0, y), t, font=p.f_small, fill=WHITE); y += 28

    def render(self, frame, w, h, now):
        frame = cv2.resize(frame, (w, h))
        if not self.paused:
            self.clock += now - (self.t_last or now)
        self.t_last = now
        tw, th = w // self.THUMBS, h // self.THUMBS
        self.buf.append((now, cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)))
        while self.buf[0][0] < now - self.SECONDS:
            self.buf.popleft()
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        moved = cv2.absdiff(gray, self.prev if self.prev is not None else gray) > 25   # > 25 : au-dessus du bruit du capteur
        self.prev = gray
        side = None                                  # (fonction qui dessine l'encadré de droite, x de la colonne)
        if self.mode == self.MOTION:                 # le seul écran où l'on compte vraiment ce qui change
            big = (frame * 0.25).astype(np.uint8)
            big[moved] = (90, 235, 255)
            self.changed = 0.8 * getattr(self, "changed", 0.0) + 0.2 * float(moved.mean())
        elif self.mode in (self.LIVE, self.VIDEO) or self.still is None:   # direct : l'image figée suit
            self.still = frame
            big = frame.copy()
        else:
            big = self.still.copy()
            if self.mode == self.NUM:
                self.p.pixels(big, self.CELL, numbers_only=False)
            elif self.mode == self.NN:
                big, pos, focus = self._nn_draw(w, h)
                side = (lambda d: self._nn_panel(d, w, pos, focus))
            elif self.mode == self.FC:
                big = self._fc_view(w, h).copy()
            elif self.mode == self.FILTER:
                if self.filtered is None:
                    self._start_filter()
                img, patch = self._filter_view()
                big, x = self._layout(img, w, h)
                side = (lambda d: self._filter_panel(d, x, patch))
            elif self.mode == self.TRAIN:
                if self.traj is None:
                    self._start_train()
                img, k, i = self._train_view()
                big, x = self._layout(img, w, h)
                side = (lambda d: self._train_panel(d, x, k, i))
        items = list(self.buf)
        y0 = h - th - 72
        if self.mode in (self.VIDEO, self.STILL):    # la bande des images des 3 dernières secondes
            for i in range(self.THUMBS):
                big[y0:y0 + th, i * tw:(i + 1) * tw] = items[int(i * (len(items) - 1) / (self.THUMBS - 1))][1]
        im = _pil(big)
        d = ImageDraw.Draw(im)
        p = self.p
        pause = "P : reprendre" if self.paused else "P : pause"
        hint = {self.FILTER: f"ESPACE : suite   F : autre filtre   {pause}   M : menu",
                self.TRAIN: f"ESPACE : suite   R : recommencer   {pause}   M : menu",
                self.NN: f"ESPACE : suite   {pause}   M : menu"}.get(self.mode, "ESPACE : suite     M : menu")
        _title(d, p, w, "1. Image et apprentissage profond", hint)
        if side is not None:
            side(d)
        elif self.mode == self.FC:
            self._fc_panel(d, w, h)
        d.rectangle((0, h - 72, w, h), fill=(20, 20, 20))
        n = len(items)
        millions = n * frame.shape[0] * frame.shape[1] * 3 / 1e6
        H, W = frame.shape[:2]
        text = {self.LIVE: f"Une image = {W} × {H} points × 3 couleurs = {W * H * 3:,} nombres.".replace(",", " "),
                self.VIDEO: f"{self.SECONDS:.0f} secondes = {n} images de {frame.shape[1]} × {frame.shape[0]} points × 3 couleurs = {millions:.0f} millions de nombres, immobile ou non.",
                self.STILL: "Une seule image : que fait cette personne ? Va-t-elle lever le bras, ou le baisser ?",
                self.NUM: "Pour l'ordinateur, il n'y a que ces nombres. Reconnaître ce qu'il y a dans l'image : passer d'eux à un mot.",
                self.NN: "Chaque trait est un poids. Apprendre, c'est régler les poids sur des milliers de jours passés pour que la bonne sortie gagne.",
                self.FC: "Plus le réseau est relié à tout, plus il a de poids à apprendre, et plus il lui faut d'exemples.",
                self.FILTER: "Un CNN : un petit filtre de 9 poids, le même partout. À chaque place : multiplier, additionner.",
                self.TRAIN: "Un vrai CNN apprend des dizaines de filtres à la fois, réglés pour que sa réponse finale soit juste.",
                self.MOTION: f"Caméra fixe : en jaune, ce qui change d'une image à la suivante ({getattr(self, 'changed', 0.0):.0%} des points). Le mouvement, c'est ça."}[self.mode]
        d.text((w // 2, h - 36), text, font=p.f_small, fill=WHITE, anchor="mm")
        return _bgr(im)

    def handle_key(self, key):
        if key == 32:
            self.mode = self.ORDER[(self.ORDER.index(self.mode) + 1) % len(self.ORDER)]
            self.filtered, self.traj, self.paused = None, None, False   # chaque écran repart du début
        elif key == ord("f") and self.mode == self.FILTER:
            self.filter_idx = (self.filter_idx + 1) % len(HAND_FILTERS)
            self.filtered = None
        elif key == ord("r") and self.mode == self.TRAIN:
            self.traj = None
        elif key == ord("p") and self.mode in (self.NN, self.FILTER, self.TRAIN):
            self.paused = not self.paused
        return key not in (27, ord("q"), ord("m"))


# --------------------------------------------------------------------------- #
# Étape 2 : un vrai CNN vidéo (R3D-18 entraîné sur Kinetics-400) + Grad-CAM
# --------------------------------------------------------------------------- #
class VideoCNN:
    _model, _cats = None, None
    n_weights = 33_371_472                           # R3D-18 (recompté au chargement)
    ms = None                                        # temps pour un extrait de 16 images, mesuré par benchmark()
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
            cls.benchmark()
        except Exception as e:
            print("CNN vidéo (étape 2) indisponible :", e)

    @classmethod
    def benchmark(cls):
        """Nombre de poids et temps d'un extrait : pour la comparaison avec les réseaux du squelette."""
        import torch
        model = cls.load()
        cls.n_weights = sum(x.numel() for x in model.parameters())
        x = torch.zeros(1, 3, 16, 112, 112)
        with torch.no_grad():
            model(x)
            t0 = time.perf_counter()
            for _ in range(2):
                model(x)
        cls.ms = (time.perf_counter() - t0) / 2 * 1000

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
                      "Ses filtres glissent dans l'image ET dans le temps.", "", "Faites une action, puis on regarde sa réponse.",
                      "Essayez : un squat, une fente avant, jongler.", "",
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
def draw_movement(img, p, lm, now, unseen=None):
    """Panneau : lignes = coordonnées des 33 points, colonnes = temps, cadre = filtre du CNN.
    unseen : (T, 33) booléens, articulations non vues par la caméra : valeur mise à 0, case noire."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = int(w * 0.5), 100, w - 30, int(h * 0.72)
    img[y0 - 40:y1 + 128, x0 - 20:x1 + 20] = (img[y0 - 40:y1 + 128, x0 - 20:x1 + 20] * 0.25 + 12).astype(np.uint8)
    if lm is None or len(lm) < 5:
        pi = _pil(img); d = ImageDraw.Draw(pi)
        d.text((x0, y0), "Placez-vous devant la caméra, corps entier visible", font=p.f_small, fill=WHITE)
        img[:] = _bgr(pi)
        return
    torso = np.linalg.norm(lm[:, 11] - lm[:, 23], axis=-1).mean() + 1e-6
    m = (lm - lm[:, [23, 24]].mean(1, keepdims=True)) / torso
    off = np.zeros((len(m), 33), bool) if unseen is None or len(unseen) != len(m) else unseen
    m[off] = 0                                                   # non vue : valeur nulle
    m = m.reshape(len(m), -1).T                                  # (99, T)
    u = np.clip((m + 2) / 4, 0, 1)
    cell = cv2.resize((u * 255).astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    color = cv2.applyColorMap(cell, cv2.COLORMAP_VIRIDIS)
    hole = cv2.resize(np.repeat(off, 3, axis=1).T.astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    color[hole > 0] = 0                                          # et dessinée en noir, pour qu'on la voie
    img[y0:y1, x0:x1] = color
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
    d.text((x0, y1 + 92), "En noir : articulation non vue, sa valeur est nulle (0).", font=p.f_small, fill=GREY)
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
    x0, y0, x1, y1 = 20, 70, 270, h - 430          # petit, au-dessus du bandeau du résultat et de la liste
    roi = img[y0:y1 + 130, x0:x1]
    roi[:] = (roi * 0.15 + 12).astype(np.uint8)
    lm, att = a["lm"], a["att"]
    T = len(lm)
    f = int(now * TARGET_FPS * 0.75) % T
    xy = lm[:, :, :2]
    lo, hi = xy.reshape(-1, 2).min(0), xy.reshape(-1, 2).max(0)
    s = min((x1 - x0) / (hi[0] - lo[0] + 1e-6), (y1 - y0 - 70) / (hi[1] - lo[1] + 1e-6)) * 0.9
    c = (lo + hi) / 2
    pts = [(int((x0 + x1) / 2 + (q[0] - c[0]) * s), int((y0 + y1 + 70) / 2 - (q[1] - c[1]) * s)) for q in xy[f]]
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
    d.text((x0 + 10, y0 + 6), "Ce qu'il regarde", font=p.f_key, fill=YELLOW)
    d.text((x0 + 10, y0 + 34), a["label"], font=p.f_small, fill=GREY)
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
            said = model.heads[k] if probs[k] >= 0.5 else NEUTRAL
            self.good += said == label
            self.last = ("OK" if said == label else f"raté : le modèle a dit {PROMPTS[said]}")
            np.savez(os.path.join(self.folder, f"{self.i:02d}_{label}.npz"), world_landmarks=lm, fps=TARGET_FPS,
                     label=label, probs=probs, model=model.path)
            print(f"{self.i + 1:2d} {label:10s} -> {said:10s} " + " ".join(f"{v:.2f}" for v in probs))
        self.i += 1
        self.phase, self.t_end = "pause", now + self.PAUSE_S
        return self.last, None


# --------------------------------------------------------------------------- #
# Fiches d'explication (touche E) pour les étapes 4 et 5
# --------------------------------------------------------------------------- #
CARDS = {
    4: [
        {"title": "Plus une vidéo : une image du mouvement",
         "lines": ["À droite, chaque ligne est une coordonnée d'une articulation : 33 points × (x, y, z) = 99 lignes.",
                   "Chaque colonne est un instant : 4 secondes à 18 images par seconde = 72 colonnes.",
                   "La couleur donne la valeur : jaune = grand, violet = petit.",
                   "4 secondes de geste tiennent dans une seule image."]},
        {"title": "Combien de nombres ?",
         "lines": ["Vidéo, 4 s : 72 images × 1280 × 720 pixels × 3 couleurs ≈ 200 millions de nombres.",
                   "Squelette, 4 s : 72 instants × 33 points × 3 = 7 128 nombres.",
                   "Environ 28 000 fois moins !",
                   "On a gardé le mouvement et jeté le décor : les habits, la salle, la lumière."]},
        {"title": "Qui trouve le squelette ? MediaPipe",
         "lines": ["Un logiciel de Google, déjà entraîné : on l'utilise tel quel, sans le modifier.",
                   "À l'intérieur, deux CNN, comme à l'étape 3 :",
                   "• réseau 1 : trouve la personne dans l'image (3,0 millions de poids) ;",
                   "• réseau 2 : place les 33 points, en 3D (3,2 millions de poids).",
                   "Au total ≈ 6 millions de poids, environ 25 ms par image sur ce PC.",
                   "Le réseau 1 ne sert que quand il perd la personne : ensuite, il la suit."]},
        {"title": "Qui fait le gros du travail ?",
         "lines": ["MediaPipe « voit » le corps. Notre réseau n'a plus qu'à lire le mouvement :",
                   "il peut être 20 à 50 fois plus petit."],
         "bars": [("CNN vidéo (étape 2)", 33_371_472), ("MediaPipe (le squelette)", 6_134_573),
                  ("Notre CNN 1D (étape 5)", 324_995), ("Notre MLP (étape 5)", 118_659)]},
    ],
    5: [
        {"title": "Ce qui se passe",
         "lines": ["1. MediaPipe trouve vos 33 points, 18 fois par seconde.",
                   "2. On garde les 4 dernières secondes : l'image du mouvement de l'étape 4.",
                   "3. Le classifieur répond par 3 pourcentages : coup droit, revers, service / smash.",
                   "Si aucun ne dépasse 50 % : « neutre / ne sais pas »."]},
        {"title": "Quand répond-il ?",
         "lines": ["Tout seul : vos poignets accélèrent puis s'arrêtent, le geste est fini, il le juge.",
                   "ESPACE : compte à rebours 3, 2, 1, puis 3 secondes pour faire le geste.",
                   "C : en continu, il juge 5 fois par seconde, et les barres bougent en direct."]},
        {"title": "Les modèles 1 à 4 (en bas de l'écran)",
         "lines": ["Même tâche, mais une expérience différente :",
                   "1 : CNN 1D appris sur 1 joueur : 63 % de bonnes réponses sur des inconnus",
                   "2 : le même, appris sur 5 joueurs : 72 %",
                   "3 : le même, appris sur 45 joueurs : 95 %",
                   "4 : MLP, 45 joueurs : 90 %, avec 3 fois moins de poids",
                   "Plus d'exemples variés, meilleur sur des inconnus.",
                   "Jambes hors champ : une version « haut du corps » prend le relais toute seule."]},
        {"title": "CNN 1D ou MLP ?",
         "lines": ["CNN 1D (325 000 poids) : un filtre glisse dans le temps, il voit l'ordre des mouvements.",
                   "MLP (119 000 poids) : il résume le geste (moyenne, écart, min, max de chaque point "
                   "et de sa vitesse), puis décide.",
                   "Plus léger, mais presque aveugle à l'ordre : sur un geste joué à l'envers, il garde "
                   "sa réponse 84 % du temps, le CNN 65 %."]},
        {"title": "Les points rouges",
         "lines": ["Après un geste, à gauche : votre geste rejoué.",
                   "Plus un point est gros et rouge, plus il a compté dans la réponse.",
                   "En dessous : à quel moment du geste il a regardé.",
                   "Souvent : le bras de la raquette, au moment de la frappe."]},
        {"title": "Lui apprendre un geste : le fine-tuning",
         "lines": ["Il a appris sur 45 joueurs filmés ailleurs, et ne connaît que 3 gestes.",
                   "Apprenons-lui un geste inventé, « victoire » : par exemple, bras tendu à l'horizontale, poing serré.",
                   "Attention : MediaPipe ne voit que 3 points par main. Poing serré ou main ouverte : presque pareil pour lui !",
                   "R puis 4 : 5 exemples de victoire.  R puis 5 : 3 exemples neutres.",
                   "T : il garde tout ce qu'il sait, on ajoute 1 neurone de sortie (+129 poids). Environ 5 s.",
                   "0 : le nouveau modèle.   D D : tout effacer."]},
    ],
}


def _wrap(d, text, font, width):
    out, line = [], ""
    for word in text.split(" "):
        test = (line + " " + word).strip()
        if line and d.textlength(test, font=font) > width:
            out.append(line); line = word
        else:
            line = test
    return out + [line]


def draw_card(img, p, step, i):
    """Fiche n° i de l'étape, dans un cadre à gauche de l'écran."""
    cards = CARDS[step]
    card = cards[i]
    h, w = img.shape[:2]
    x0, y0, x1 = 20, 70, w // 2 - 30                 # moitié gauche : l'image du mouvement (étape 4) reste visible
    pi = _pil(img); d = ImageDraw.Draw(pi)
    rows = [l for line in card["lines"] for l in _wrap(d, line, p.f_small, x1 - x0 - 40) + [None]]
    n_text = sum(r is not None for r in rows)
    y1 = min(h - 20, y0 + 70 + 28 * n_text + 6 * (len(rows) - n_text) + 60 * len(card.get("bars", [])) + 50)
    d.rounded_rectangle((x0, y0, x1, y1), 14, fill=(18, 18, 24), outline=YELLOW, width=2)
    d.text((x0 + 20, y0 + 16), card["title"], font=p.f_med, fill=YELLOW)
    y = y0 + 70
    for l in rows:
        if l is None:
            y += 6
        else:
            d.text((x0 + 20, y), l, font=p.f_small, fill=WHITE); y += 28
    if card.get("bars"):
        top = max(v for _, v in card["bars"])
        for name, v in card["bars"]:
            d.text((x0 + 20, y), name, font=p.f_small, fill=WHITE)
            d.text((x1 - 20, y), f"{v:,}".replace(",", " "), font=p.f_small, fill=WHITE, anchor="ra")
            bw = max(3, int((x1 - x0 - 40) * v / top))
            d.rectangle((x0 + 20, y + 30, x0 + 20 + bw, y + 44), fill=YELLOW)
            y += 60
    d.text((x1 - 20, y1 - 34), f"E : {'suite' if i + 1 < len(cards) else 'fermer'}   ({i + 1}/{len(cards)})",
           font=p.f_small, fill=GREY, anchor="ra")
    img[:] = _bgr(pi)
