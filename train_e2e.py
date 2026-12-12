"""Stage 2d: the small VLA trained end to end: the ResNet-18 image encoder is fine-tuned with the action head,
on 128 px frames (scripts/prep_frames.py) with a new random crop for every image at every step.

Everything else is as train.py (same model, flow-matching loss, schedule, tabular data from data/feats). The
checkpoint also holds the encoder weights ("encoder"); eval_small.py and studio.py use them, with e2e.prep_sim.

    python train_e2e.py --device cuda --out runs/e2e_128
"""
import argparse
import json
import os
import queue
import threading
import time

import numpy as np
import torch

import e2e
from train import load
from vla_small import Norm, SmallVLA


def rows(D, idx, H, norm):
    r = np.minimum(idx[:, None] + np.arange(H)[None], D["last"][idx][:, None])
    return (torch.from_numpy(norm.state(D["state"][idx])), torch.from_numpy(D["text_emb"][D["task_index"][idx]]),
            torch.from_numpy(norm.action(D["action"][r]).astype(np.float32)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="data/feats", help="for state / action / indices / text embeddings only")
    ap.add_argument("--frames", default="data/frames128.npy")
    ap.add_argument("--out", default="runs/e2e_128")
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--enc-lr", type=float, default=0.3, help="encoder learning rate, as a fraction of --lr (0: frozen)")
    ap.add_argument("--crop-frac", type=float, default=0.9, help="random crop side as a fraction of the frame (1: none)")
    ap.add_argument("--photo-aug", action="store_true",
                    help="per image: brightness gain log-uniform in [0.4, 2.5], pixel noise std uniform in [0, 0.1]")
    ap.add_argument("--H", type=int, default=10)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--enc-layers", type=int, default=2)
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=500)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    D = load(a.feats)
    frames = np.load(a.frames, mmap_mode="r")
    assert len(frames) == len(D["state"]), (frames.shape, D["state"].shape)
    norm = Norm(D["state"], D["action"])
    eps = np.unique(D["episode_index"])
    val_eps = rng.choice(eps, size=max(1, len(eps) // 20), replace=False)    # the same split as train.py (same seed)
    is_val = np.isin(D["episode_index"], val_eps)
    tr, va = np.nonzero(~is_val)[0], np.nonzero(is_val)[0]
    cfg = dict(d=a.d, layers=a.layers, enc_layers=a.enc_layers, H=a.H, use_text=not a.no_text, n_tok=16)
    model, enc = SmallVLA(**cfg).to(dev), e2e.make_encoder().to(dev)
    groups = [dict(params=model.parameters(), lr=a.lr)]
    if a.enc_lr > 0:
        groups.append(dict(params=enc.parameters(), lr=a.lr * a.enc_lr))
    else:
        enc.requires_grad_(False)
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 1000) * 0.5 * (1 + np.cos(np.pi * min(s, a.steps) / a.steps)))
    print(f"model {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, encoder "
          f"{sum(p.numel() for p in enc.parameters()) / 1e6:.1f}M (lr x{a.enc_lr}), train {len(tr)} val {len(va)} rows", flush=True)

    def get(idx):
        """A batch on the CPU: uint8 frames (B, 2, 128, 128, 3) and the tabular rows."""
        o = np.argsort(idx)
        idx = idx[o]                                                    # sorted reads from the memmap
        return (torch.from_numpy(np.ascontiguousarray(frames[idx])).pin_memory(),) + tuple(
            t.pin_memory() for t in rows(D, idx, a.H, norm))

    q = queue.Queue(maxsize=6)

    def producer():
        r = np.random.default_rng(a.seed + 1)
        while True:
            q.put(get(r.choice(tr, a.bs)))

    for _ in range(2):
        threading.Thread(target=producer, daemon=True).start()

    def features(fr, train):
        B = fr.shape[0]
        x = fr.to(dev, non_blocking=True).permute(0, 1, 4, 2, 3).float().div(255).flatten(0, 1)   # (B * 2, 3, 128, 128)
        x = e2e.crop_resize(x, a.crop_frac, rng if train else None)
        if train and a.photo_aug:                                       # towards the light / noise probes (probes.py)
            n = len(x)
            gain = torch.exp(torch.empty(n, 1, 1, 1, device=dev).uniform_(np.log(0.4), np.log(2.5)))
            sd = torch.empty(n, 1, 1, 1, device=dev).uniform_(0, 0.1)
            x = (x * gain + sd * torch.randn_like(x)).clamp(0, 1)
        x = e2e.normalise(x)
        return enc(x).view(B, 2, 512, 4, 4)

    va_fix = np.sort(rng.choice(va, size=2048, replace=False))
    log, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        model.train()
        enc.train()
        e2e.freeze_bn(enc)
        fr, s, t, ac = q.get()
        loss = model.loss(features(fr, True), s.to(dev), t.to(dev), ac.to(dev))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(enc.parameters()), 1.0)
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            enc.eval()
            with torch.no_grad():
                torch.manual_seed(1)
                vl = []
                for i in range(0, len(va_fix), 256):
                    j = va_fix[i:i + 256]
                    fr, s, t, ac = (torch.from_numpy(np.ascontiguousarray(frames[j])), *rows(D, j, a.H, norm))
                    vl.append(model.loss(features(fr, False), s.to(dev), t.to(dev), ac.to(dev)).item())
            log.append(dict(step=step, loss=round(loss.item(), 4), val=round(float(np.mean(vl)), 4),
                            min=round((time.time() - t0) / 60, 1)))
            print(log[-1], flush=True)
            cpu = lambda m: {k: v.cpu() for k, v in m.state_dict().items()}
            torch.save(dict(model=cpu(model), encoder=cpu(enc), cfg=cfg, norm=norm.state_dict(), step=step,
                            feat=dict(res=e2e.RES, crop_frac=a.crop_frac, e2e=True)), f"{a.out}/model.pt")
            json.dump(dict(args=vars(a), log=log), open(f"{a.out}/log.json", "w"))


if __name__ == "__main__":
    main()
