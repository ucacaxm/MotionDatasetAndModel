"""« Comment l'ordinateur trouve le squelette » : explication pas à pas sur une photo (touche P).

MediaPipe ne montre pas ses cartes internes : on utilise un CNN équivalent et ouvert,
Keypoint R-CNN (torchvision, ResNet-50 entraîné sur les photos COCO), dont on regarde :
  1. l'image en nombres            (ce que reçoit le réseau)
  2. les premiers filtres          (bords, contrastes, couleurs)
  3. des neurones profonds         (spécialisés tout seuls sur la tête, l'épaule, la main)
  4. une carte par articulation    (la sortie du réseau)
  5. les maxima reliés             (le squelette)

Touches : ENTRÉE / ESPACE étape suivante   RETOUR étape précédente   R autre photo   P / ÉCHAP quitter
Les poids (~230 Mo) sont téléchargés au premier usage.
"""
import os
import threading

import cv2
import numpy as np
from PIL import Image, ImageDraw

# Articulations COCO (17) et liaisons pour dessiner le squelette.
COCO_EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
              (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
PART_JOINTS = {"la tête": [0, 1, 2, 3, 4], "l'épaule": [5, 6], "la main": [9, 10]}
HEAT_JOINTS = [0, 5, 6, 9, 10]           # nez, épaules, poignets
# Exemples choisis à la main sur la planche des 64 filtres de conv1, un par type (poids fixes).
FILTERS = [(36, "bords verticaux"), (38, "bords horizontaux"), (17, "bords en diagonale"), (35, "couleur : rouge-rose")]
# Une articulation hors de la photo reçoit quand même une position, ramenée sur le bord de l'image.
# Mesuré sur des photos entières et en buste : visibles presque toujours >= 5, cachées <= 3.
KP_MIN_SCORE = 4.0
KP_EDGE = 0.01                           # à moins de 1 % du bord : considérée hors de la photo
MIN_SCORE = 0.8                          # confiance minimale pour dire « il y a quelqu'un »
MIN_SIZE, MAX_SIZE = 600, 1333           # redimensionnement interne du réseau

STEPS = [
    ("1. Ce que reçoit le réseau : des nombres",
     "Pour l'ordinateur, une image n'est qu'un tableau de nombres (ici la luminosité de chaque case)."),
    ("2. Les premiers filtres",
     "Chaque filtre glisse sur toute la photo. Plus c'est clair, plus il y retrouve son motif (petit carré en haut à gauche)."),
    ("3. Des neurones plus profonds",
     "En combinant les filtres, certains neurones se sont spécialisés tout seuls sur des parties du corps."),
    ("4. Une carte par articulation",
     "La sortie du réseau : une carte de chaleur pour chaque articulation (17 au total, ici celles qu'il voit le mieux)."),
    ("5. Le squelette",
     "Le point le plus chaud de chaque carte, s'il est assez sûr de lui. On relie : voilà le squelette !"),
]


class Explainer:
    _model = None                        # chargé une seule fois (lourd)

    def __init__(self, painter, photo_bgr):
        self.painter = painter
        self.photo = photo_bgr.copy()
        self.step, self.images, self.error = 0, None, None
        threading.Thread(target=self._analyze, daemon=True).start()

    # -- calcul (en arrière-plan) -------------------------------------------- #
    @classmethod
    def preload(cls):
        """Charge le réseau en arrière-plan (sans erreur bloquante si torchvision manque)."""
        try:
            cls._load()
        except Exception as e:
            print("Explication (touche P) indisponible :", e)

    @classmethod
    def _load(cls):
        if cls._model is None:
            import torch
            from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn
            torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
            m = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT).eval()
            m.transform.min_size = (MIN_SIZE,)       # image un peu réduite : ~2x plus rapide
            cls._model = m
        return cls._model

    def _analyze(self):
        try:
            import torch
            model = self._load()
            feats = {}
            hooks = [model.backbone.body.conv1.register_forward_hook(lambda m, i, o: feats.update(conv1=o)),
                     model.backbone.body.layer3.register_forward_hook(lambda m, i, o: feats.update(layer3=o)),
                     model.roi_heads.keypoint_predictor.register_forward_hook(lambda m, i, o: feats.update(heat=o))]
            rgb = cv2.cvtColor(self.photo, cv2.COLOR_BGR2RGB)
            with torch.no_grad():
                out = model([torch.from_numpy(rgb).permute(2, 0, 1).float() / 255])[0]
            for h in hooks:
                h.remove()
            sure = [i for i, s in enumerate(out["scores"]) if s >= MIN_SCORE]
            if not sure:
                self.error = "Aucune personne trouvée sur la photo : réessayez (R), bien en face de la caméra."
                return
            # La personne la plus grande, donc la plus proche : pas quelqu'un au fond de la salle.
            area = lambda i: float((out["boxes"][i][2] - out["boxes"][i][0]) * (out["boxes"][i][3] - out["boxes"][i][1]))
            who = max(sure, key=area)
            self.images = self._render_steps(
                kp=out["keypoints"][who].numpy(), kp_scores=out["keypoints_scores"][who].numpy(), box=out["boxes"][who].numpy(), heat=feats["heat"][who].numpy(),
                conv1=feats["conv1"][0].numpy(), layer3=feats["layer3"][0].numpy(),
                kernels=model.backbone.body.conv1.weight.detach().numpy())
        except Exception as e:                       # affiché à l'écran, la démo continue
            self.error = f"Erreur : {e}"

    # -- images des étapes --------------------------------------------------- #
    def _valid(self, m, stride):
        """Retire la bordure ajoutée par le réseau (image complétée à un multiple de 32)."""
        H, W = self.photo.shape[:2]
        s = min(MIN_SIZE / min(H, W), MAX_SIZE / max(H, W))
        return m[:int(np.ceil(H * s / stride)), :int(np.ceil(W * s / stride))]

    def _up(self, m, stride):
        """Carte d'activation -> taille de la photo, normalisée entre 0 et 1."""
        H, W = self.photo.shape[:2]
        m = cv2.resize(np.maximum(self._valid(m, stride), 0).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        return (m - m.min()) / (m.max() - m.min() + 1e-6)

    def _heat_on_photo(self, m, cmap=cv2.COLORMAP_INFERNO, alpha=0.65):
        c = cv2.applyColorMap((m * 255).astype(np.uint8), cmap)
        return cv2.addWeighted(self.photo, 1 - alpha, c, alpha, 0)

    def _render_steps(self, kp, kp_scores, box, heat, conv1, layer3, kernels):
        H, W = self.photo.shape[:2]
        mx, my = W * KP_EDGE, H * KP_EDGE
        seen = (kp_scores >= KP_MIN_SCORE) & (kp[:, 0] > mx) & (kp[:, 0] < W - mx) & (kp[:, 1] > my) & (kp[:, 1] < H - my)
        imgs = []

        # 1. nombres
        im = self.photo.copy()
        self.painter.pixels(im, 40, numbers_only=False)
        imgs.append(im)

        # 2. premiers filtres
        imgs.append(self._filters_page(conv1, kernels))

        # 3. neurones profonds : pour chaque partie, le neurone qui s'y allume le plus (parmi 1024)
        # Comparaison sur les petites cartes du réseau (pas en pleine résolution : 1024 cartes !).
        l3 = np.maximum(np.stack([self._valid(c, 16) for c in layer3]), 0)
        gh, gw = l3.shape[1:]
        yy, xx = np.mgrid[0:gh, 0:gw]
        x0, y0, x1, y1 = box.astype(int)
        cx0, cy0 = max(0, x0 - (x1 - x0) // 3), max(0, y0 - 20)
        cx1, cy1 = min(W, x1 + (x1 - x0) // 3), min(H, y1 + 20)
        tiles = []
        parts = {part: joints for part, joints in PART_JOINTS.items() if seen[joints].any()} or PART_JOINTS
        for part, joints in parts.items():
            joints = [j for j in joints if seen[j]] or joints
            near = np.zeros((gh, gw), bool)
            for j in joints:
                near |= (xx - kp[j, 0] * gw / W) ** 2 + (yy - kp[j, 1] * gh / H) ** 2 <= 1.5 ** 2
            score = l3[:, near].mean(1) / (l3.mean((1, 2)) + 1e-3)   # s'allume ici bien plus qu'ailleurs
            ch = int(np.argmax(score))
            t = cv2.resize(self._heat_on_photo(self._up(layer3[ch], 16), alpha=0.7)[cy0:cy1, cx0:cx1], (W // len(parts), H))
            tiles.append(self._caption(t, f"neurone n°{ch} : {part}"))
        imgs.append(cv2.resize(np.hstack(tiles), (W, H)))

        # 4. cartes de chaleur des articulations (sortie 56x56 dans la boîte de la personne)
        acc = np.zeros((H, W), np.float32)
        for j in [j for j in HEAT_JOINTS if seen[j]] or HEAT_JOINTS:
            e = np.exp(heat[j] - heat[j].max())
            m = np.zeros((H, W), np.float32)
            m[y0:y1, x0:x1] = cv2.resize(e / e.max(), (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
            acc = np.maximum(acc, m)
        imgs.append(self._heat_on_photo(np.clip(acc, 0, 1), cv2.COLORMAP_JET, 0.5))

        # 5. maxima reliés = squelette
        im = (self.photo * 0.6).astype(np.uint8)
        for a, b in COCO_EDGES:
            if not (seen[a] and seen[b]):
                continue
            cv2.line(im, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), (60, 200, 255), 4, cv2.LINE_AA)
        for p in kp[seen]:
            cv2.circle(im, tuple(p[:2].astype(int)), 7, (255, 255, 255), -1, cv2.LINE_AA)
        imgs.append(im)
        return imgs

    @staticmethod
    def _kernel_bgr(kernel, size):
        k = kernel.transpose(1, 2, 0)
        k = ((k - k.min()) / (k.max() - k.min() + 1e-6) * 255).astype(np.uint8)[:, :, ::-1]
        return cv2.resize(k, (size, size), interpolation=cv2.INTER_NEAREST)

    def _filters_page(self, conv1, kernels):
        """À gauche les 64 filtres de la 1re couche, à droite la réaction de 4 d'entre eux sur la photo."""
        H, W = self.photo.shape[:2]
        page = np.full((H, W, 3), 24, np.uint8)
        y0, cell, gap = 72, H * 42 // 720, H * 3 // 720
        chosen = [ch for ch, _ in FILTERS]
        for i, kernel in enumerate(kernels):
            x, y = 20 + (i % 8) * (cell + gap), y0 + (i // 8) * (cell + gap)
            page[y:y + cell, x:x + cell] = self._kernel_bgr(kernel, cell)
            if i in chosen:
                cv2.rectangle(page, (x - 2, y - 2), (x + cell + 1, y + cell + 1), (90, 210, 255), 2)
        x_tiles = 20 + 8 * (cell + gap) + 20
        tw = (W - x_tiles - 30) // 2
        th = tw * H // W
        vign = th // 3
        for n, (ch, _) in enumerate(FILTERS):
            x, y = x_tiles + (n % 2) * (tw + 10), y0 + (n // 2) * (th + 42)
            # Échelle par centile, pas par maximum : un seul point très fort rendrait tout le reste noir.
            m = np.maximum(self._valid(conv1[ch], 2), 0)
            m = np.sqrt(np.clip(m / (np.percentile(m, 99.5) + 1e-6), 0, 1))
            t = cv2.resize(cv2.cvtColor((m * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), (tw, th), interpolation=cv2.INTER_AREA)
            t[6:6 + vign, 6:6 + vign] = self._kernel_bgr(kernels[ch], vign)
            cv2.rectangle(t, (6, 6), (6 + vign, 6 + vign), (90, 210, 255), 2)
            page[y:y + th, x:x + tw] = t
        im = Image.fromarray(page[:, :, ::-1].copy())
        d = ImageDraw.Draw(im)
        f = self.painter.f_small
        for n, (ch, name) in enumerate(FILTERS):
            d.text((x_tiles + (n % 2) * (tw + 10), y0 + (n // 2) * (th + 42) + th + 4), f"n°{ch} : {name}", font=f, fill=(255, 255, 255))
        y = y0 + 8 * (cell + gap) + 8
        for line in ["Les 64 filtres de la 1re couche.", "Personne ne les a dessinés : ils",
                     "ont été appris sur des photos.", "Encadrés : 4 exemples choisis à", "la main, un de chaque type."]:
            d.text((20, y), line, font=f, fill=(230, 230, 230))
            y += 27
        return np.asarray(im)[:, :, ::-1].copy()

    def _caption(self, img, text):
        im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 60, im.width, 96), fill=(20, 20, 20))   # sous le bandeau de titre (56 px)
        d.text((10, 66), text, font=self.painter.f_small, fill=(255, 255, 255))
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)

    # -- interaction / affichage -------------------------------------------- #
    def handle_key(self, key):
        """Renvoie False quand on quitte l'explication."""
        if key in (27, ord("p")):
            return False
        if self.images:
            if key in (13, 10, 32):
                self.step = min(self.step + 1, len(STEPS) - 1)
            elif key == 8:
                self.step = max(self.step - 1, 0)
        return True

    def render(self, w, h):
        p = self.painter
        if self.images is None:
            base = cv2.resize(self.photo, (w, h))
            title, text = "Comment l'ordinateur trouve le squelette", self.error or "Analyse de la photo en cours..."
        else:
            base = cv2.resize(self.images[self.step], (w, h))
            title, text = STEPS[self.step]
        im = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, w, 56), fill=(20, 20, 20))
        d.text((20, 10), title, font=p.f_med, fill=(255, 210, 90))
        if self.images:
            d.text((w - 20, 16), f"{self.step + 1}/{len(STEPS)}   ENTRÉE : suivant   RETOUR : précédent   R : autre photo   P : quitter",
                   font=p.f_small, fill=(190, 190, 190), anchor="ra")
        d.rectangle((0, h - 60, w, h), fill=(20, 20, 20))
        d.text((w // 2, h - 30), text, font=p.f_small, fill=(255, 255, 255), anchor="mm")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
