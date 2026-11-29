"""Stage 2a: frozen features for the LeRobot LIBERO dataset, computed once.

Images: ImageNet ResNet-18 trunk at res x res px (default 128) -> a g x g x 512 grid per camera, g = res / 32
(agentview "image", wrist "image2"), fp16, in a memmap of shape (frames, 2, 512, g, g) (~9 GB at 128 px, ~27 GB
at 224). With --crops K, K more memmaps img_feats_c{k}.npy of random crops (side `crop_frac`, a new position per
frame and crop set): augmentation that survives caching. meta.json records res, grid and crops. Instructions: the 40 task strings
through all-MiniLM-L6-v2 (mean-pooled, 384-d). Also saved: state, action, episode, frame and task indices,
in dataset row order.

    env -u PYTHONPATH .venv/bin/python scripts/cache_feats.py --out data/feats
    env -u PYTHONPATH .venv/bin/python scripts/cache_feats.py --out data/feats224 --res 224
"""
import argparse
import glob
import json
import os
import shutil
import time

import av
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
import torchvision
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

CAMS = ("observation.images.image", "observation.images.image2")
RES = 128
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def image_encoder():
    r18 = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
    return torch.nn.Sequential(*list(r18.children())[:-2])


def crop(x, frac, rng=None):
    """Square crop of side frac (random position if rng, else centred) of a (n, 3, H, W) batch."""
    if frac >= 1.0:
        return x
    H, W = x.shape[-2:]
    h, w = int(round(H * frac)), int(round(W * frac))
    if rng is None:
        i, j = np.full(len(x), (H - h) // 2), np.full(len(x), (W - w) // 2)
    else:
        i, j = rng.integers(0, H - h + 1, len(x)), rng.integers(0, W - w + 1, len(x))
    return torch.stack([x[k, :, i[k]:i[k] + h, j[k]:j[k] + w] for k in range(len(x))])


def prep(x, res, frac=1.0, rng=None):
    """float (n, 3, H, W) in [0, 1] -> cropped, resized, ImageNet-normalised."""
    x = Fn.interpolate(crop(x, frac, rng), size=(res, res), mode="bilinear", antialias=True, align_corners=False)
    return (x - MEAN) / STD


def encode_images(enc, frames, res=RES, frac=1.0, rng=None, bs=256):
    """frames: uint8 (n, 256, 256, 3) -> fp16 (n, 512, res / 32, res / 32)."""
    out = []
    with torch.inference_mode():
        for i in range(0, len(frames), bs):
            x = torch.from_numpy(frames[i:i + bs]).permute(0, 3, 1, 2).float() / 255.0
            out.append(enc(prep(x, res, frac, rng)).half().numpy())
    return np.concatenate(out)


def decode(path):
    c = av.open(path)
    s = c.streams.video[0]
    s.thread_type = "AUTO"
    fr = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(s)])
    c.close()
    return fr


def encode_texts(texts):
    name = "sentence-transformers/all-MiniLM-L6-v2"
    tok, m = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()
    with torch.inference_mode():
        b = tok(texts, padding=True, return_tensors="pt")
        h = m(**b).last_hidden_state
        mask = b["attention_mask"].unsqueeze(-1).float()
        e = (h * mask).sum(1) / mask.sum(1)
    return Fn.normalize(e, dim=-1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/feats")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--res", type=int, default=RES)
    ap.add_argument("--crops", type=int, default=0, help="extra random-crop copies (augmentation)")
    ap.add_argument("--crop-frac", type=float, default=0.9)
    ap.add_argument("--crops-only", action="store_true", help="keep an existing img_feats.npy, add the crops")
    ap.add_argument("--min-free-gb", type=float, default=50.0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    root = snapshot_download("lerobot/libero", repo_type="dataset")
    ep = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/meta/episodes/*/*.parquet"))])
    ep = ep.sort_values("episode_index").reset_index(drop=True)
    data = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/*/*.parquet"))])
    data = data.sort_values("index").reset_index(drop=True)
    N = len(data)
    assert (data["index"].values == np.arange(N)).all()
    np.save(f"{a.out}/state.npy", np.stack(data["observation.state"].values).astype(np.float32))
    np.save(f"{a.out}/action.npy", np.stack(data["action"].values).astype(np.float32))
    for k in ("episode_index", "frame_index", "task_index"):
        np.save(f"{a.out}/{k}.npy", data[k].values.astype(np.int32))
    tasks = pd.read_parquet(f"{root}/meta/tasks.parquet").sort_values("task_index")
    texts = tasks.index.tolist()
    np.save(f"{a.out}/text_emb.npy", encode_texts(texts))
    json.dump(texts, open(f"{a.out}/tasks.json", "w"), indent=1)

    g = a.res // 32
    need = N * 2 * 512 * g * g * 2 * (a.crops + (not a.crops_only)) / 1e9
    free = shutil.disk_usage(a.out).free / 1e9
    print(f"needs {need:.1f} GB, {free:.0f} GB free", flush=True)
    assert free - need > a.min_free_gb, "not enough disk"
    if a.crops_only:
        old = json.load(open(f"{a.out}/meta.json"))
        assert old["res"] == a.res and os.path.exists(f"{a.out}/img_feats.npy"), old
    json.dump(dict(res=a.res, grid=g, crops=a.crops, crop_frac=a.crop_frac), open(f"{a.out}/meta.json", "w"))
    sets = [("img_feats", 1.0, None)] * (not a.crops_only) + [(f"img_feats_c{k}", a.crop_frac, np.random.default_rng(k))
                                         for k in range(a.crops)]
    feats = {name: np.lib.format.open_memmap(f"{a.out}/{name}.npy", mode="w+", dtype=np.float16,
                                             shape=(N, 2, 512, g, g)) for name, _, _ in sets}
    enc = image_encoder()
    t0, done = time.time(), 0
    for ci, cam in enumerate(CAMS):
        key = f"videos/{cam}"
        for (chunk, fi), grp in ep.groupby([f"{key}/chunk_index", f"{key}/file_index"]):
            frames = decode(f"{root}/videos/{cam}/chunk-{int(chunk):03d}/file-{int(fi):03d}.mp4")
            for name, frac, rng in sets:
                f = encode_images(enc, frames, a.res, frac, rng)
                for _, e in grp.iterrows():
                    i0 = int(round(e[f"{key}/from_timestamp"] * 10))
                    n = int(e["length"])
                    assert i0 + n <= len(f), (cam, chunk, fi, i0, n, len(f))
                    feats[name][int(e["dataset_from_index"]):int(e["dataset_to_index"]), ci] = f[i0:i0 + n]
            done += len(frames) * len(sets)
            print(f"{cam} file {int(chunk)}/{int(fi)}: {len(frames)} frames, {done / (time.time() - t0):.0f} img/s, "
                  f"{(time.time() - t0) / 60:.1f} min, {shutil.disk_usage(a.out).free / 1e9:.0f} GB free", flush=True)
    for f in feats.values():
        f.flush()
    print("done", N, "frames")


if __name__ == "__main__":
    main()
