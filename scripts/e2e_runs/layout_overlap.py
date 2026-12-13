"""Do the evaluation layouts 0-24 coincide with the start states of the training demos?
For each task: first frames of its demos (data from the desktop, first_frames.npy) against simulator renders of layouts
0-24 (layout_render.py), compared on the 128 px agentview image. Reference: each demo's nearest *other* demo."""
import json, sys, numpy as np, torch, torch.nn.functional as F
S = sys.argv[1]
tasks = json.load(open("data/feats/tasks.json")); ft = np.load(f"{S}/first_task.npy"); ff = np.load(f"{S}/first_frames.npy")[:, 0].astype(np.float32)
def small(x):
    t = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255
    return (F.interpolate(t, size=(128, 128), mode="bilinear", antialias=True) * 255).permute(0, 2, 3, 1).numpy()
d = lambda a, b: np.abs(a[:, None] - b[None]).mean((2, 3, 4))
rows, ref = [], []
for suite in ["libero_object", "libero_goal", "libero_spatial", "libero_10"]:
    sim = np.load(f"{S}/sim_{suite}.npy", allow_pickle=True).item()
    for tid, v in sim.items():
        demo = ff[ft == tasks.index(v["text"])]; im = small(v["imgs"])
        dd = d(demo, demo); np.fill_diagonal(dd, 1e9); ref += list(dd.min(1))
        best = None
        for name, x in (("asis", im), ("rot", im[:, ::-1, ::-1])):
            m = d(x, demo).min(1)
            if best is None or m.mean() < best[1].mean(): best = (name, m)
        rows.append((suite, tid, best[0], best[1]))
ref = np.array(ref)
print(f"demo -> nearest other demo: median {np.median(ref):.2f}  p10 {np.percentile(ref,10):.2f}")
for lo, hi, nm in ((0, 5, "layouts 0-4"), (5, 25, "layouts 5-24")):
    m = np.concatenate([r[3][lo:hi] for r in rows])
    print(f"{nm}: nearest demo distance median {np.median(m):.2f}  min {m.min():.2f}  share below demo-demo p10: {(m < np.percentile(ref,10)).mean():.2f}")
print("orientation used:", {r[2] for r in rows})
