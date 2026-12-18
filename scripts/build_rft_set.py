"""Stage 3 pilot: the original training set plus self-collected episodes (eval_small.py --record) as one training set.

Writes OUT_FEATS (state, action, episode/task/frame index, text embeddings, a link to img_feats.npy that train.load
opens but does not read) and OUT_FRAMES (data/frames128.npy plus the new episodes' frames). Episodes shorter than
--min-len steps are dropped. The new rows are the last ones: train_e2e.py --extra-from N treats rows >= N as new.

    python scripts/build_rft_set.py --pilot data/rft_pilot --out-feats data/feats_rft --out-frames data/frames128_rft.npy
"""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--feats", default="data/feats")
ap.add_argument("--frames", default="data/frames128.npy")
ap.add_argument("--pilot", nargs="+", required=True)
ap.add_argument("--out-feats", required=True)
ap.add_argument("--out-frames", required=True)
ap.add_argument("--min-len", type=int, default=40)
ap.add_argument("--extra-only", action="store_true", help="--out-frames holds only the NEW rows (train_e2e.py --frames-extra); the original frames are not copied")
ap.add_argument("--delete-after", action="store_true", help="remove each .npz once its frames are written (disk)")
a = ap.parse_args()

tasks = json.load(open(f"{a.feats}/tasks.json"))
files = sorted(f for d in a.pilot for f in glob.glob(f"{d}/*.npz"))
eps = []
for f in files:
    z = np.load(f)
    if len(z["action"]) >= a.min_len:
        eps.append((f, tasks.index(str(z["task"]))))
print(len(eps), "of", len(files), "episodes kept")

old = {k: np.load(f"{a.feats}/{k}.npy") for k in ("state", "action", "episode_index", "task_index", "frame_index")}
n_old = len(old["state"])
new = {k: [] for k in old}
e0 = int(old["episode_index"].max()) + 1
for j, (f, ti) in enumerate(eps):
    z = np.load(f)
    T = len(z["action"])
    new["state"].append(z["state"].astype(old["state"].dtype))
    new["action"].append(z["action"].astype(old["action"].dtype))
    new["episode_index"].append(np.full(T, e0 + j, old["episode_index"].dtype))
    new["task_index"].append(np.full(T, ti, old["task_index"].dtype))
    new["frame_index"].append(np.arange(T, dtype=old["frame_index"].dtype))
os.makedirs(a.out_feats, exist_ok=True)
for k in old:
    np.save(f"{a.out_feats}/{k}.npy", np.concatenate([old[k]] + new[k]))
for fn in ("text_emb.npy", "tasks.json", "meta.json"):
    if os.path.exists(f"{a.feats}/{fn}"):
        os.system(f"cp {a.feats}/{fn} {a.out_feats}/{fn}")
link = f"{a.out_feats}/img_feats.npy"
if not os.path.exists(link):
    os.symlink(os.path.abspath(f"{a.feats}/img_feats.npy"), link)

fr = np.load(a.frames, mmap_mode="r")
assert len(fr) == n_old
n_new = sum(len(x) for x in new["action"])
rows_out = n_new if a.extra_only else n_old + n_new
out = np.lib.format.open_memmap(a.out_frames, mode="w+", dtype=np.uint8, shape=(rows_out,) + fr.shape[1:])
i = 0
if not a.extra_only:
    for i in range(0, n_old, 20000):
        j = min(i + 20000, n_old)
        out[i:j] = fr[i:j]
    i = n_old
for f, _ in eps:
    x = np.load(f)["img"]
    out[i:i + len(x)] = x
    i += len(x)
    if a.delete_after:
        os.remove(f)
out.flush()
print(f"rows: {n_old} original + {n_new} new = {n_old + n_new}; --extra-from {n_old}")
