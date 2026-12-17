"""Evaluate the small VLA (train.py) in LIBERO through LeRobot's own env wrapper and observation processing
(the same images, rotated 180 degrees, and 8-d state as the dataset and as lerobot-eval).

Each episode: observations -> frozen ResNet-18 grids (as scripts/cache_feats.py) + MiniLM instruction ->
an H-action chunk; the first n_exec actions are applied, then it replans.

    env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python eval_small.py --run runs/v1 --suite libero_object --n 5
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as Fn

import e2e
from scripts.cache_feats import encode_texts, image_encoder, prep as prep_img
import probes
from vla_small import Norm, SmallVLA


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def save_video(path, frames, fps=20):
    import os

    import av
    os.makedirs(os.path.dirname(path), exist_ok=True)
    c = av.open(path, "w")
    st = c.add_stream("libx264", rate=fps)
    st.height, st.width, st.pix_fmt = frames[0].shape[0], frames[0].shape[1], "yuv420p"
    for f in frames:
        c.mux(st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")))
    c.mux(st.encode())
    c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/v1")
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--tasks", type=int, nargs="*", help="task ids (default: all 10)")
    ap.add_argument("--n", type=int, default=5, help="episodes per task (run in parallel)")
    ap.add_argument("--n-exec", type=int, default=5)
    ap.add_argument("--steps", type=int, default=10, help="flow integration steps")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--layout-block", type=int, default=0,
                    help="LeRobot ties env i to LIBERO initial state (object layout) i, and each reset moves it on "
                         "by n; the seed does not change it. Block b uses layouts b*n .. b*n + n - 1.")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out")
    ap.add_argument("--probe", default="none",
                    choices=["none", "camera", "light", "objects", "noise", "paraphrase"], help="see probes.py")
    ap.add_argument("--level", type=float, default=0.0)
    ap.add_argument("--video", help="directory: save every episode (agentview | wrist) as mp4")
    ap.add_argument("--record", help="directory: save each SUCCESSFUL episode as an .npz (128 px frames as the policy sees "
                                     "them, state, executed actions) for training (Stage 3 pilot, scripts/e2e_runs/)")
    ap.add_argument("--instruction", help="replace each task's instruction with this text (success is still "
                                          "judged on the original task)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env
    from lerobot.envs.utils import prepare_canonical_observation, preprocess_observation

    ck = torch.load(f"{a.run}/model.pt", weights_only=False)
    model = SmallVLA(**ck["cfg"])
    model.load_state_dict(ck["model"])
    model.eval()
    norm = Norm.from_dict(ck["norm"])
    enc = image_encoder()
    feat = ck.get("feat", dict(res=128, crop_frac=1.0))
    if "encoder" in ck:                                                # trained end to end (train_e2e.py)
        enc = e2e.make_encoder(False, feat.get("arch", "resnet18"))
        enc.load_state_dict(ck["encoder"])
        enc.eval()
    H = ck["cfg"]["H"]               # crop-trained models see a centre crop
    task_ids = a.tasks if a.tasks else list(range(10))
    env_cfg = LiberoEnvConfig(task=a.suite, task_ids=task_ids)
    pre, _ = env_cfg.get_env_processors()
    physical = a.probe in probes.PHYSICAL                              # needs the simulators in this process
    envs = make_env(env_cfg, n_envs=a.n, use_async_envs=a.n > 1 and not physical)[a.suite]
    rng = np.random.default_rng(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    results, t_all = [], time.time()
    for tid in task_ids:
        env = envs[tid]
        t0 = time.time()
        prep = prepare_canonical_observation if env.metadata.get("canonical_observations", False) else preprocess_observation
        for _ in range(a.layout_block):
            env.reset(seed=[a.seed + tid * 100 + i for i in range(a.n)])
        obs, _ = env.reset(seed=[a.seed + tid * 100 + i for i in range(a.n)])
        if physical:
            obs = probes.apply_physical(env, a.probe, a.level, rng)
        text = list(env.call("task_description"))[0]
        used = a.instruction if a.instruction is not None else probes.instruction(text, a.probe)
        txt = torch.from_numpy(encode_texts([used])).repeat(a.n, 1)
        max_steps = env.call("_max_episode_steps")[0]
        done = np.zeros(a.n, bool)
        succ = np.zeros(a.n, bool)
        queue, step, n_inf = [], 0, 0
        frames = [[] for _ in range(a.n)]
        rec = [dict(img=[], state=[], action=[]) for _ in range(a.n)]
        while not done.all() and step < max_steps:
            if not queue:
                o = pre(prep(obs))
                with torch.inference_mode():
                    g = []
                    for cam in ("observation.images.image", "observation.images.image2"):
                        x = o[cam].float()
                        x = x / 255.0 if x.max() > 1.5 else x
                        if a.probe == "noise":
                            x = probes.noisy(x, a.level, gen)
                        res = feat["agent_res"] if feat.get("agent_res") and cam.endswith("image") else e2e.RES   # agentview may be higher-res
                        g.append(enc(e2e.prep_sim(x, feat["crop_frac"], res) if "encoder" in ck else prep_img(x, feat["res"], feat["crop_frac"])).half().float())
                    img = g if feat.get("agent_res") else torch.stack(g, 1)       # separate grids per camera
                    s = torch.from_numpy(norm.state(o["observation.state"].numpy()).astype(np.float32))
                    chunk = model.sample(img, s, txt, steps=a.steps, generator=gen).numpy()
                chunk = norm.unaction(chunk)
                queue = [chunk[:, i] for i in range(min(a.n_exec, H))]
                n_inf += 1
            if a.video:
                for i in np.nonzero(~done)[0]:
                    frames[i].append(np.concatenate([np.asarray(obs[f"observation.images.{c}"][i])
                                                     for c in ("image", "image2")], 1))
            act = np.clip(queue.pop(0), -1.0, 1.0).astype(np.float32)
            if a.record:
                o_r = pre(prep(obs))
                im = []
                for cam in ("observation.images.image", "observation.images.image2"):
                    x = o_r[cam].float()
                    x = x / 255.0 if x.max() > 1.5 else x
                    x = Fn.interpolate(x, size=(e2e.RES, e2e.RES), mode="bilinear", antialias=True, align_corners=False)
                    im.append((x * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy())
                im = np.stack(im, 1)
                st = o_r["observation.state"].numpy()
                for i in np.nonzero(~done)[0]:
                    rec[i]["img"].append(im[i]); rec[i]["state"].append(st[i]); rec[i]["action"].append(act[i])
            obs, rew, term, trunc, info = env.step(act)
            ok = None
            if "final_info" in info and isinstance(info["final_info"], dict):
                ok = np.asarray(info["final_info"].get("is_success", np.zeros(a.n, bool)))
            elif "is_success" in info:
                ok = np.asarray(info["is_success"])
            if ok is not None:
                succ |= ok.astype(bool) & ~done
            done |= np.asarray(term) | np.asarray(trunc)
            step += 1
        k = int(succ.sum())
        if a.record:
            os.makedirs(a.record, exist_ok=True)
            for i in np.nonzero(succ)[0]:
                np.savez(f"{a.record}/{a.suite}_t{tid}_b{a.layout_block}_l{i}_s{a.seed}.npz", img=np.stack(rec[i]["img"]),
                         state=np.stack(rec[i]["state"]), action=np.stack(rec[i]["action"]), task=text, task_id=tid)
        if a.video:
            for i in range(a.n):
                lay = a.layout_block * a.n + i
                save_video(f"{a.video}/{a.suite}_t{tid}_l{lay}_{'ok' if succ[i] else 'fail'}.mp4", frames[i])
        results.append(dict(task_id=tid, task=text, used=used, success=k, n=a.n, steps=step, inferences=n_inf,
                            s=round(time.time() - t0, 1)))
        print(results[-1], flush=True)
        env.close()
    K, N = sum(r["success"] for r in results), sum(r["n"] for r in results)
    lo, hi = wilson(K, N)
    summary = dict(run=a.run, suite=a.suite, success=K, n=N, pc=round(100 * K / N, 1),
                   ci95=[round(100 * lo, 1), round(100 * hi, 1)], n_exec=a.n_exec, layout_block=a.layout_block,
                   probe=a.probe, level=a.level, min=round((time.time() - t_all) / 60, 1))
    print(summary, flush=True)
    if a.out:
        json.dump(dict(summary=summary, tasks=results), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
