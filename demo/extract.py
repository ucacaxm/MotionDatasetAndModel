"""Ré-extrait les squelettes du dataset à partir des vidéos, avec le MediaPipe de la démo.

Pourquoi : un classifieur marche mieux quand ses données d'entraînement sont produites
par le même MediaPipe que celui utilisé en direct (ici "full", assez rapide sur CPU).

  python extract.py --videos <dossier des vidéos THETIS> --pose full
  python train.py --data data/thetis_full

Sortie : data/thetis_<pose>/<geste>/<nom>_skeletons.npz (world_landmarks, fps) + labels.csv
"""
import argparse
import glob
import multiprocessing as mproc
import os
import shutil

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def extract_one(job):
    video, out, pose = job
    if os.path.exists(out):
        return out
    import cv2
    import mediapipe as mp
    import demo
    landmarker = demo.make_landmarker(pose)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 18.0
    world, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / fps))
        if res.pose_world_landmarks:
            world.append([[p.x, p.y, p.z] for p in res.pose_world_landmarks[0]])
        else:
            world.append(np.full((33, 3), np.nan))     # même convention que le dataset d'origine
        i += 1
    cap.release(); landmarker.close()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, world_landmarks=np.array(world, np.float32), fps=np.float32(fps))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, help="dossier contenant <geste>/*.mp4 (archive THETIS)")
    ap.add_argument("--pose", default="full", choices=["lite", "full", "heavy"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()

    out_dir = os.path.join(HERE, "data", f"thetis_{args.pose}")
    import demo
    demo.pose_model_path(args.pose)                     # téléchargé une fois, avant les workers
    jobs = []
    for video in sorted(glob.glob(os.path.join(args.videos, "*", "*.mp4"))):
        gesture = os.path.basename(os.path.dirname(video))
        name = os.path.splitext(os.path.basename(video))[0] + "_skeletons.npz"
        jobs.append((video, os.path.join(out_dir, gesture, name), args.pose))
    print(f"{len(jobs)} vidéos -> {out_dir}  ({args.workers} processus)")

    with mproc.Pool(args.workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(extract_one, jobs), 1):
            if k % 100 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}", flush=True)
    shutil.copy(os.path.join(HERE, "data", "thetis", "labels.csv"), os.path.join(out_dir, "labels.csv"))
    print("Terminé. Entraîner avec : python train.py --data", os.path.relpath(out_dir, HERE))


if __name__ == "__main__":
    main()
