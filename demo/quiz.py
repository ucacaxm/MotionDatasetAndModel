"""Jeu « Soyez le classifieur » : la salle devine le geste à partir du squelette seul.

Un clip d'un joueur que le modèle n'a jamais vu est rejoué en squelette, éventuellement
avec une partie du corps cachée. La salle vote, puis on révèle la réponse et celle de l'IA
(qui reçoit le même cache : la partie cachée est gelée, elle n'en voit plus le mouvement).

Touches : ENTRÉE révéler   N clip suivant   K changer de cache   V / ÉCHAP quitter
"""
import numpy as np
from PIL import Image, ImageDraw

import train
from gtas_core import CACHES, HEADS, HEADS_FR, LEFT_IDX, POSE_CONNECTIONS, RIGHT_IDX, TARGET_FPS, apply_cache

BG = (24, 24, 28)
LEFT_RGB, RIGHT_RGB, TRUNK_RGB = (42, 120, 214), (235, 104, 52), (230, 230, 230)
PAUSE_S = 0.6            # pause entre deux lectures du clip


class Quiz:
    def __init__(self, painter, gesture_rgb, neutral_fr, min_conf):
        self.painter, self.gesture_rgb = painter, gesture_rgb
        self.neutral_fr, self.min_conf = neutral_fr, min_conf
        clips, Y, players = train.load_dataset(train.default_data_dir())
        _, test_p = train.split_players(players)
        # Seulement des gestes (pas de neutres) de joueurs jamais vus à l'entraînement.
        self.items = [(clips[i], int(Y[i].argmax())) for i in range(len(clips))
                      if players[i] in set(test_p) and Y[i].sum() > 0]
        self.rng = np.random.default_rng()
        self.cache_idx = 0
        self.score = [0, 0]                      # bonnes réponses de l'IA / clips révélés
        self.next_clip()

    # -- état --------------------------------------------------------------- #
    def next_clip(self):
        k = self.rng.integers(len(HEADS))        # geste tiré au hasard, puis un clip de ce geste
        choices = [i for i, (_, y) in enumerate(self.items) if y == k]
        self.clip, self.label = self.items[self.rng.choice(choices)]
        self.revealed, self.probs, self.t0 = False, None, None

    def reveal(self, model):
        if self.revealed:
            return
        self.probs = model(apply_cache(self.clip, CACHES[self.cache_idx][1]))
        k = int(np.argmax(self.probs))
        guess = k if self.probs[k] >= self.min_conf else None
        self.score[0] += guess == self.label
        self.score[1] += 1
        self.revealed = True

    def handle_key(self, key, model):
        """Renvoie False quand on quitte le jeu."""
        if key in (27, ord("v")):
            return False
        if key in (13, 10):                      # ENTRÉE
            self.reveal(model)
        elif key == ord("n"):
            self.next_clip()
        elif key == ord("k"):
            self.cache_idx = (self.cache_idx + 1) % len(CACHES)
            self.revealed, self.probs = False, None     # même clip, nouveau cache : on revote
        return True

    # -- rendu -------------------------------------------------------------- #
    def render(self, w, h, now, model_desc):
        if self.t0 is None:
            self.t0 = now
        n = len(self.clip)
        period = n / TARGET_FPS + PAUSE_S
        f = min(int(((now - self.t0) % period) * TARGET_FPS), n - 1)

        im = Image.new("RGB", (w, h), BG)
        d = ImageDraw.Draw(im)
        self._skeleton(d, self.clip, f, (w * 0.04, 90, w * 0.54, h - 30))

        p, x0 = self.painter, int(w * 0.57)
        cache_name, hidden = CACHES[self.cache_idx]
        d.text((20, 12), "SOYEZ LE CLASSIFIEUR", font=p.f_med, fill=(255, 210, 90))
        d.text((w - 20, 18), model_desc, font=p.f_small, fill=(170, 170, 170), anchor="ra")
        d.text((20, 52), "Un joueur que l'IA n'a jamais vu. Quel geste ?" +
               (f"   Caché : {cache_name}" if hidden else ""), font=p.f_small, fill=(230, 230, 230))

        y = 120
        for k, head in enumerate(HEADS):
            hit = self.revealed and k == self.label
            d.rounded_rectangle((x0, y, w - 30, y + 54), 10, fill=self.gesture_rgb[head] if hit else (48, 48, 56))
            d.text((x0 + 18, y + 27), f"{k + 1}   {HEADS_FR[head]}", font=p.f_med, fill=(255, 255, 255), anchor="lm")
            if self.revealed:
                d.text((w - 46, y + 27), f"IA {self.probs[k]:.0%}", font=p.f_small, fill=(255, 255, 255), anchor="rm")
            y += 70

        y += 20
        if not self.revealed:
            d.text((x0, y), "Votez à main levée !", font=p.f_med, fill=(255, 255, 255))
            d.text((x0, y + 45), "ENTRÉE : réponse", font=p.f_small, fill=(255, 210, 90))
        else:
            k = int(np.argmax(self.probs))
            ia = HEADS_FR[HEADS[k]] if self.probs[k] >= self.min_conf else self.neutral_fr
            ok = self.probs[k] >= self.min_conf and k == self.label
            d.text((x0, y), f"Réponse : {HEADS_FR[HEADS[self.label]]}", font=p.f_med, fill=(255, 255, 255))
            d.text((x0, y + 45), f"L'IA : {ia}", font=p.f_med, fill=(120, 220, 140) if ok else (240, 120, 120))
            d.text((x0, y + 95), f"Score de l'IA : {self.score[0]} / {self.score[1]}", font=p.f_small,
                   fill=(200, 200, 200))
        for i, txt in enumerate(["N : autre joueur", "K : cacher une partie du corps", "V : quitter le jeu"]):
            d.text((x0, h - 100 + 30 * i), txt, font=p.f_small, fill=(170, 170, 170))
        return np.asarray(im)[:, :, ::-1].copy()            # RGB -> BGR pour OpenCV

    def _skeleton(self, d, clip, f, box):
        """Squelette vu de face (x horizontal, y vertical), même échelle pour tout le clip."""
        hidden = set(CACHES[self.cache_idx][1])
        x0, y0, x1, y1 = box
        xy = clip[:, :, :2]
        lo, hi = xy.reshape(-1, 2).min(0), xy.reshape(-1, 2).max(0)
        scale = min((x1 - x0) / (hi[0] - lo[0] + 1e-6), (y1 - y0) / (hi[1] - lo[1] + 1e-6)) * 0.9
        cx, cy = (lo + hi) / 2
        pt = lambda j: ((x0 + x1) / 2 + (clip[f, j, 0] - cx) * scale, (y0 + y1) / 2 - (clip[f, j, 1] - cy) * scale)
        side = lambda j: LEFT_RGB if j in LEFT_IDX else RIGHT_RGB if j in RIGHT_IDX else TRUNK_RGB
        for a, b in POSE_CONNECTIONS:
            if a in hidden or b in hidden:
                continue
            col = side(a) if side(a) == side(b) else TRUNK_RGB
            d.line([pt(a), pt(b)], fill=col, width=6)
        for j in range(33):
            if j not in hidden:
                x, y = pt(j)
                d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(255, 255, 255), outline=side(j), width=3)
