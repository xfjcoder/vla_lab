"""Stage 2b: train the small VLA (vla_small.SmallVLA) on the cached LIBERO features (scripts/cache_feats.py).

    env -u PYTHONPATH .venv/bin/python train.py --steps 30000 --out runs/v1
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from vla_small import Norm, SmallVLA


def load(feats, aug=False):
    D = {k: np.load(f"{feats}/{k}.npy") for k in ("state", "action", "episode_index", "task_index", "text_emb")}
    meta = dict(res=128, grid=4, crops=0, crop_frac=1.0)
    if os.path.exists(f"{feats}/meta.json"):
        meta.update(json.load(open(f"{feats}/meta.json")))
    D["meta"] = meta
    # without aug: the full frames; with aug: the random-crop copies (evaluated on a centre crop)
    names = [f"img_feats_c{k}" for k in range(meta["crops"])] if aug else ["img_feats"]
    assert names, "no crop copies cached"
    D["imgs"] = [np.load(f"{feats}/{n}.npy", mmap_mode="r") for n in names]
    ep = D["episode_index"]
    # last row of each row's episode (chunks are padded with the episode's last action past it)
    last = np.zeros(len(ep), np.int64)
    ends = np.r_[np.nonzero(np.diff(ep))[0], len(ep) - 1]
    starts = np.r_[0, ends[:-1] + 1]
    for s, e in zip(starts, ends):
        last[s:e + 1] = e
    D["last"] = last
    return D


def gather(imgs, idx, rng):
    """Rows idx, each from one of the image arrays (picked at random)."""
    if len(imgs) == 1:
        return imgs[0][np.sort(idx)][np.argsort(np.argsort(idx))]
    which = rng.integers(0, len(imgs), len(idx))
    out = np.empty((len(idx),) + imgs[0].shape[1:], np.float16)
    for k, arr in enumerate(imgs):
        m = np.nonzero(which == k)[0]
        if len(m):
            o = np.argsort(idx[m])
            out[m[o]] = arr[idx[m][o]]
    return out


def batch(D, idx, H, norm, imgs, rng):
    rows = np.minimum(idx[:, None] + np.arange(H)[None], D["last"][idx][:, None])
    a = norm.action(D["action"][rows])
    return (torch.from_numpy(gather(imgs, idx, rng).astype(np.float32)), torch.from_numpy(norm.state(D["state"][idx])),
            torch.from_numpy(D["text_emb"][D["task_index"][idx]]), torch.from_numpy(a.astype(np.float32)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="data/feats")
    ap.add_argument("--out", default="runs/v1")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--H", type=int, default=10)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--enc-layers", type=int, default=2)
    ap.add_argument("--no-text", action="store_true", help="ablation: the instruction is blanked")
    ap.add_argument("--aug", action="store_true", help="train on the cached random crops")
    ap.add_argument("--ram-gb", type=float, default=12.0, help="load image features into RAM below this size")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    D = load(a.feats, a.aug)
    meta, imgs = D["meta"], D["imgs"]
    if sum(x.nbytes for x in imgs) / 1e9 < a.ram_gb:
        imgs = [np.ascontiguousarray(x) for x in imgs]       # into RAM; else read from the memmap (page cache)
    print(f"{meta}, {len(imgs)} image array(s), loaded in {time.time() - t0:.0f} s", flush=True)
    norm = Norm(D["state"], D["action"])
    eps = np.unique(D["episode_index"])
    val_eps = rng.choice(eps, size=max(1, len(eps) // 20), replace=False)
    is_val = np.isin(D["episode_index"], val_eps)
    tr, va = np.nonzero(~is_val)[0], np.nonzero(is_val)[0]
    cfg = dict(d=a.d, layers=a.layers, enc_layers=a.enc_layers, H=a.H, use_text=not a.no_text, n_tok=meta["grid"] ** 2)
    feat = dict(res=meta["res"], crop_frac=meta["crop_frac"] if a.aug else 1.0)
    dev = torch.device(a.device)
    model = SmallVLA(**cfg).to(dev)
    to = lambda xs: [x.to(dev, non_blocking=True) for x in xs]
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, train {len(tr)} val {len(va)} rows", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 1000) * 0.5 * (1 + np.cos(np.pi * min(s, a.steps) / a.steps)))
    va_fix = rng.choice(va, size=2048, replace=False)
    log = []
    t0 = time.time()
    for step in range(1, a.steps + 1):
        model.train()
        loss = model.loss(*to(batch(D, rng.choice(tr, a.bs), a.H, norm, imgs, rng)))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                torch.manual_seed(1)
                vl = np.mean([model.loss(*to(batch(D, va_fix[i:i + 256], a.H, norm, imgs, np.random.default_rng(1)))).item()
                              for i in range(0, len(va_fix), 256)])
            log.append(dict(step=step, loss=round(loss.item(), 4), val=round(float(vl), 4),
                            min=round((time.time() - t0) / 60, 1)))
            print(log[-1], flush=True)
            torch.save(dict(model={k: v.cpu() for k, v in model.state_dict().items()}, cfg=cfg, feat=feat, norm=norm.state_dict(), step=step), f"{a.out}/model.pt")
            json.dump(dict(args=vars(a), log=log), open(f"{a.out}/log.json", "w"))


if __name__ == "__main__":
    main()
