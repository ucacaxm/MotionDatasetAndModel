"""Analyse du banc d'essai (touche E du menu) : chaque modèle rejoué sur les gestes enregistrés.

  python essai_rapport.py            # la dernière session
  python essai_rapport.py <dossier>
Rejoue aussi les gestes retournés gauche/droite : si le miroir fait mieux, c'est un problème de latéralité.
"""
import glob
import os
import sys

import numpy as np

from demo import mirror
from gtas_core import HEADS, Predictor

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = HEADS + ["neutre"]


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(HERE, "data", "essai", "*")))[-1]
    items = [np.load(f) for f in sorted(glob.glob(os.path.join(folder, "*.npz")))]
    truth = np.array([NAMES.index(str(d["label"])) for d in items])
    print(f"{folder} : {len(items)} gestes")
    for path in sorted(glob.glob(os.path.join(HERE, "models", "*.pt"))):
        m = Predictor(path)
        for tag, fn in (("", lambda x: x), (" (miroir)", mirror)):
            conf = np.zeros((4, 4), int)
            for d, t in zip(items, truth):
                p = m(fn(d["world_landmarks"].astype(np.float32)))[:len(HEADS)]   # victoire (perso) : hors tennis
                conf[t, int(p.argmax()) if p.max() >= 0.5 else 3] += 1
            print(f"\n{os.path.basename(path)}{tag} : {np.trace(conf) / max(conf.sum(), 1):.0%}")
            print("  " + "vrai\\dit".ljust(10) + "".join(n[:8].rjust(10) for n in NAMES))
            for i, n in enumerate(NAMES):
                print("  " + n.ljust(10) + "".join(str(v).rjust(10) for v in conf[i]))


if __name__ == "__main__":
    main()
