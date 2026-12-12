"""Figures for docs/small_vla.md.

    env -u PYTHONPATH .venv/bin/python scripts/make_figs.py curves     # media/train_curves.png
    env -u PYTHONPATH .venv/bin/python scripts/make_figs.py flow       # media_full/flow.gif (+ media/ copy)
    env -u PYTHONPATH .venv/bin/python scripts/make_figs.py rollouts   # media_full/rollouts/*.mp4 -> media/*.gif
    env -u PYTHONPATH .venv/bin/python scripts/make_figs.py e2e        # media_full/rollouts/e2e12k -> media/e2e_*.gif
"""
import glob
import json
import os
import sys

import av
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vla_small import Norm, SmallVLA  # noqa: E402


def curves():
    runs = [("v1", "128 px", "Object 30-32%"), ("v2_224", "224 px", "Object 53%"),
            ("v3_224aug", "224 px + crops", "Object 61%, Goal 66%"),
            ("v3_224aug_notext", "224 px + crops, no instruction", "Object 30%, Goal 10%")]
    fig, ax = plt.subplots(figsize=(7, 4))
    for r, lab, res in runs:
        log = json.load(open(f"runs/{r}/log.json"))["log"]
        ax.plot([e["step"] for e in log], [e["val"] for e in log], label=f"{lab} (LIBERO {res})")
    ax.set_xlim(0, 15000)
    ax.set_ylim(0.3, 0.8)
    ax.set_xlabel("training step (batch 128)")
    ax.set_ylabel("validation flow-matching loss")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Validation loss (5% of episodes held out)")
    fig.tight_layout()
    fig.savefig("media/train_curves.png", dpi=110)


def dataset_frame(ep_index):
    """Agentview frame 0 of an episode, as the model sees it (dataset orientation)."""
    root = snapshot_download("lerobot/libero", repo_type="dataset")
    ep = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/meta/episodes/*/*.parquet"))])
    e = ep[ep["episode_index"] == ep_index].iloc[0]
    key = "videos/observation.images.image"
    c = av.open(f"{root}/videos/observation.images.image/chunk-{int(e[key + '/chunk_index']):03d}/"
                f"file-{int(e[key + '/file_index']):03d}.mp4")
    i0 = int(round(e[key + "/from_timestamp"] * 10))
    for k, f in enumerate(c.decode(video=0)):
        if k == i0:
            img = f.to_ndarray(format="rgb24")
            break
    c.close()
    return img


def flow(run="runs/v2_224", feats="data/feats224", task=19, others=(16, 11), K=24, sub=4):
    """Sampling an action chunk by flow matching, for one LIBERO-Goal scene under three instructions."""
    ck = torch.load(f"{run}/model.pt", weights_only=False)
    model = SmallVLA(**ck["cfg"])
    model.load_state_dict(ck["model"])
    model.eval()
    norm = Norm.from_dict(ck["norm"])
    tasks = json.load(open(f"{feats}/tasks.json"))
    ti = np.load(f"{feats}/task_index.npy")
    epi = np.load(f"{feats}/episode_index.npy")
    fi = np.load(f"{feats}/frame_index.npy")
    row = int(np.nonzero((ti == task) & (fi == 0))[0][0])
    img = torch.from_numpy(np.load(f"{feats}/img_feats.npy", mmap_mode="r")[row:row + 1].astype(np.float32))
    st = torch.from_numpy(norm.state(np.load(f"{feats}/state.npy")[row:row + 1]).astype(np.float32))
    txt_all = np.load(f"{feats}/text_emb.npy")
    gt = np.load(f"{feats}/action.npy")[row:row + model.H]
    ids = [task, *others]
    paths = {}                                                          # instruction -> (steps+1, K, H, 7)
    with torch.no_grad():
        for t in ids:
            g = torch.Generator().manual_seed(0)
            obs = model.obs_tokens(img.repeat(K, 1, 1, 1, 1), st.repeat(K, 1),
                                   torch.from_numpy(txt_all[t:t + 1]).repeat(K, 1))
            x = torch.randn(K, model.H, model.a_dim, generator=g)
            xs = [x.clone()]
            for i in range(10):
                tau = torch.full((K,), i / 10)
                x = x + model.velocity(obs, x, tau) / 10
                xs.append(x.clone())
            paths[t] = norm.unaction(torch.stack(xs).numpy())
    scene = dataset_frame(int(epi[row]))
    cols = ["tab:blue", "tab:orange", "tab:green"]
    frames = []
    n_fr = 10 * sub + 1
    for f in range(n_fr + 8):
        s = min(f, n_fr - 1) / sub                                      # Euler step, fractional
        k0, w = int(np.floor(s)), s - np.floor(s)
        k1 = min(k0 + 1, 10)
        fig = plt.figure(figsize=(9.6, 3.6))
        a0 = fig.add_axes([0.0, 0.05, 0.27, 0.85])
        a0.imshow(scene)
        a0.axis("off")
        a0.set_title("scene (agentview, frame 0)", fontsize=9)
        a1 = fig.add_axes([0.33, 0.14, 0.3, 0.72])
        a2 = fig.add_axes([0.69, 0.14, 0.3, 0.72])
        for c, t in zip(cols, ids):
            x = (1 - w) * paths[t][k0] + w * paths[t][k1]               # (K, H, 7)
            cum = np.cumsum(np.concatenate([np.zeros((K, 1, 7)), x], 1), 1)
            for k in range(K):
                a1.plot(cum[k, :, 0], cum[k, :, 1], color=c, alpha=0.35, lw=1)
                a2.plot(np.arange(model.H), x[k, :, 6], color=c, alpha=0.35, lw=1)
            a1.plot([], [], color=c, label=tasks[t])
        gcum = np.cumsum(np.r_[np.zeros((1, 7)), gt], 0)
        a1.plot(gcum[:, 0], gcum[:, 1], "k--", lw=1.5, label="demonstration (blue's task)")
        a1.set_xlim(-6, 6)
        a1.set_ylim(-6, 6)
        a1.set_xlabel("sum of dx actions")
        a1.set_ylabel("sum of dy actions")
        a1.set_title("10-step chunk, end-effector path (x-y)", fontsize=9)
        a1.legend(fontsize=6.5, loc="lower left")
        a2.set_ylim(-3, 3)
        a2.set_xlabel("step in chunk")
        a2.set_title("gripper action (-1 open, +1 close)", fontsize=9)
        fig.suptitle(f"flow matching, the same {K} noise samples under 3 instructions: noise (tau = 0) -> action chunk "
                     f"(tau = 1);  tau = {s / 10:.2f}", fontsize=10)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    os.makedirs("media_full", exist_ok=True)
    frames[0].save("media_full/flow.gif", save_all=True, append_images=frames[1:], duration=120, loop=0)
    small = [f.resize((f.width * 2 // 3, f.height * 2 // 3), Image.LANCZOS) for f in frames]
    small[0].save("media/flow.gif", save_all=True, append_images=small[1:], duration=120, loop=0)
    frames[-1].save("media_full/flow_last.png")
    frames[0].save("media_full/flow_first.png")


def read_video(src):
    c = av.open(src)
    fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    c.close()
    return fr


def to_gif(srcs, labels, dst, stride=2, scale=0.5, fps=10, colors=128, agent_only=False, method=Image.Quantize.MEDIANCUT):
    """One or more clips (agentview | wrist, or agentview only) stacked vertically, each with a caption bar;
    shorter clips hold their last frame."""
    from PIL import ImageDraw
    clips = [read_video(s) for s in srcs]
    n = max(len(c) for c in clips)
    idx = list(range(0, n, stride)) + [n - 1] * 8                       # hold the end
    ims = []
    for i in idx:
        rows = []
        for c, lab in zip(clips, labels):
            f = c[min(i, len(c) - 1)]
            im = Image.fromarray(f[:, :f.shape[1] // 2] if agent_only else f)
            im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
            bar = Image.new("RGB", (im.width, 16), (0, 0, 0))
            ImageDraw.Draw(bar).text((4, 2), lab, fill=(255, 255, 255))
            rows.append(np.concatenate([np.asarray(bar), np.asarray(im)], 0))
        ims.append(Image.fromarray(np.concatenate(rows, 0)).quantize(colors=colors, method=method))
    ims[0].save(dst, save_all=True, append_images=ims[1:], duration=1000 // fps, loop=0)


ROLL = "media_full/rollouts"
PICKS = {
    "roll_spatial": ([f"{ROLL}/v3/libero_spatial_t6_l0_ok.mp4"],
                     ["Spatial: bowl next to the cookie box -> plate (ok)"], 2),
    "roll_object": ([f"{ROLL}/v3/libero_object_t9_l1_ok.mp4"],
                    ["Object: orange juice -> basket (ok)"], 2),
    "roll_long": ([f"{ROLL}/v3/libero_10_t2_l0_ok.mp4"],
                  ["Long: turn on stove, moka pot on it (ok)"], 3),
    "roll_language": ([f"{ROLL}/v3/libero_goal_t1_l0_ok.mp4", f"{ROLL}/notext/libero_goal_t1_l0_fail.mp4"],
                      ["'put the bowl on the stove' (ok)",
                       "instruction blanked: wine bottle -> rack"], 4),
    "roll_fail_object": ([f"{ROLL}/v3/libero_object_t1_l0_fail.mp4"],
                         ["Object: cream cheese -> basket (fails)"], 4),
    "roll_fail_long": ([f"{ROLL}/v3/libero_10_t7_l0_fail.mp4"],
                       ["Long: soup + cream cheese -> basket (fails)"], 6),
}


E2E = "media_full/rollouts/e2e12k"                                      # eval_small.py --video, runs/e2e_enclr1_12k
E2E_PICKS = {
    "e2e_spatial": ([f"{E2E}/spatial/libero_spatial_t6_l0_ok.mp4"],
                    ["Spatial: bowl next to the cookie box -> plate (ok)"], 2),
    "e2e_object": ([f"{E2E}/object/libero_object_t9_l1_ok.mp4"],
                   ["Object: orange juice -> basket (ok)"], 2),
    "e2e_long": ([f"{E2E}/10/libero_10_t2_l0_ok.mp4"],
                 ["Long: turn on stove, moka pot on it (ok)"], 3),
    "e2e_probe_objects": ([f"{E2E}/goal/libero_goal_t6_l0_ok.mp4", f"{E2E}/probe_objects/libero_goal_t6_l0_fail.mp4"],
                          ["Goal: cream cheese -> bowl (ok)", "same task and layout, objects moved up to 6 cm (fails)"], 4),
    "e2e_probe_camera": ([f"{E2E}/spatial/libero_spatial_t5_l0_ok.mp4", f"{E2E}/probe_camera/libero_spatial_t5_l0_fail.mp4"],
                         ["Spatial: bowl on the ramekin -> plate (ok)", "same task and layout, camera moved 20 cm (bowl set on the plate's rim)"], 4),
    "e2e_instruction": ([f"{E2E}/goal/libero_goal_t1_l0_ok.mp4", f"{E2E}/instr_stove/libero_goal_t1_l0_fail.mp4"],
                        ["scene task, instruction: 'put the bowl on the stove' (ok)",
                         "same scene, typed instruction: 'turn on the stove'"], 4),
    "e2e_fail_long": ([f"{E2E}/10/libero_10_t3_l2_fail.mp4"],
                      ["Long: bowl in drawer, close it (bowl in, drawer left open)"], 6),
}


def e2e():
    """Clips of the end-to-end model (runs/e2e_enclr1_12k), see docs/end_to_end.md."""
    for name, (srcs, labels, stride) in E2E_PICKS.items():
        to_gif(srcs, labels, f"media/{name}.gif", stride=stride)
        print(name, os.path.getsize(f"media/{name}.gif") // 1024, "KB")


def studio():
    """The same scene and typed instruction for both models, recorded with studio.py."""
    to_gif([f"media_full/studio/140504_libero_goal_t1_l0_fail.mp4", f"media_full/studio/140631_libero_goal_t1_l0_fail.mp4"],
           ["small VLA (6.2M): 'turn on the stove'", "SmolVLA (450M): 'turn on the stove'"],
           "media/studio_compare.gif", stride=8, scale=1.0, agent_only=True,
           colors=256, method=Image.Quantize.FASTOCTREE)              # keeps the small red burner rings


def rollouts():
    for name, (srcs, labels, stride) in PICKS.items():
        to_gif(srcs, labels, f"media/{name}.gif", stride=stride)
        print(name, os.path.getsize(f"media/{name}.gif") // 1024, "KB")


if __name__ == "__main__":
    {"curves": curves, "flow": flow, "rollouts": rollouts, "studio": studio, "e2e": e2e}[sys.argv[1]]()
