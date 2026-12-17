"""Stage 2d: the LeRobot LIBERO videos decoded once to 128 px uint8 frames, for end-to-end training (train_e2e.py).

data/frames128.npy: uint8 (frames, 2, 128, 128, 3) (agentview, wrist), in dataset row order like scripts/cache_feats.py
(~27 GB). 256 -> 128 px with antialiased bilinear resampling, on the GPU if there is one.

    python scripts/prep_frames.py --out data/frames128.npy
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.cache_feats import CAMS, decode          # noqa: E402

RES = 128      # overridden by --res


def shrink(frames, dev, bs=512, RES=RES):
    out = []
    for i in range(0, len(frames), bs):
        x = torch.from_numpy(frames[i:i + bs]).to(dev).permute(0, 3, 1, 2).float() / 255.0
        x = Fn.interpolate(x, size=(RES, RES), mode="bilinear", antialias=True, align_corners=False)
        out.append((x * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/frames128.npy")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--cam", type=int, default=None, help="only this camera (0 agentview, 1 wrist): output (N, res, res, 3)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    root = snapshot_download("lerobot/libero", repo_type="dataset")
    ep = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/meta/episodes/*/*.parquet"))])
    ep = ep.sort_values("episode_index").reset_index(drop=True)
    N = int(ep["dataset_to_index"].max())
    shape = (N, 2, a.res, a.res, 3) if a.cam is None else (N, a.res, a.res, 3)
    out = np.lib.format.open_memmap(a.out, mode="w+", dtype=np.uint8, shape=shape)
    t0, done = time.time(), 0
    for ci, cam in enumerate(CAMS):
        if a.cam is not None and ci != a.cam:
            continue
        key = f"videos/{cam}"
        for (chunk, fi), grp in ep.groupby([f"{key}/chunk_index", f"{key}/file_index"]):
            frames = shrink(decode(f"{root}/videos/{cam}/chunk-{int(chunk):03d}/file-{int(fi):03d}.mp4"), a.device, RES=a.res)
            for _, e in grp.iterrows():
                i0, n = int(round(e[f"{key}/from_timestamp"] * 10)), int(e["length"])
                assert i0 + n <= len(frames), (cam, chunk, fi, i0, n, len(frames))
                rows = slice(int(e["dataset_from_index"]), int(e["dataset_to_index"]))
                if a.cam is None:
                    out[rows, ci] = frames[i0:i0 + n]
                else:
                    out[rows] = frames[i0:i0 + n]
            done += len(frames)
            print(f"{cam} file {int(chunk)}/{int(fi)}: {len(frames)} frames, {done / (time.time() - t0):.0f} frames/s, "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    out.flush()
    print("done", N, "rows")


if __name__ == "__main__":
    main()
