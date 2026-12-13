import sys, numpy as np
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env
S, suite = sys.argv[1], sys.argv[2]
cfg = LiberoEnvConfig(task=suite, task_ids=list(range(10)))
envs = make_env(cfg, n_envs=5, use_async_envs=False)[suite]
out = {}
for tid in range(10):
    env = envs[tid]; ims = []
    for b in range(5):
        obs, _ = env.reset(seed=[1000 + tid * 100 + i for i in range(5)])
        text = list(env.call("task_description"))[0]
        ims.append(np.asarray(obs["observation.images.image"] if "observation.images.image" in obs else obs["pixels"]["image"]))
    out[tid] = dict(text=text, imgs=np.concatenate(ims))
    np.save(f"{S}/sim_{suite}.npy", out, allow_pickle=True)
    print(suite, tid, text, flush=True)
