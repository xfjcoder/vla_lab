"""Studio: a local web page to pick a LIBERO scene, a model (a small VLA from runs/ or SmolVLA) and an
instruction (any of the 40 training instructions, a paraphrase, or your own text), and watch the policy carry
it out, streamed live from the simulator.

    env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python studio.py          # then open http://127.0.0.1:7860

The episode loop is eval_small.py's, with one environment in this process (so object layouts can be chosen
directly and the physical probes work). Every run is saved to media_full/studio/.
"""
import argparse
import glob
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image, ImageDraw

import probes
from eval_small import save_video
import e2e
from scripts.cache_feats import encode_texts, image_encoder, prep as prep_img
from vla_small import Norm, SmallVLA

SUITES = ["libero_goal", "libero_spatial", "libero_object", "libero_10"]
CAMS = ("observation.images.image", "observation.images.image2")
HERE = os.path.dirname(os.path.abspath(__file__))
MAX_LEVEL = dict(none=1e9, camera=0.5, light=5.0, objects=0.2, noise=0.5)      # accepted perturbation levels


SMOLVLA = "lerobot/smolvla_libero"
SMOL_RENAME = {"observation.images.image": "observation.images.camera1",
               "observation.images.image2": "observation.images.camera2"}


def prepare(env, obs):
    from lerobot.envs.utils import prepare_canonical_observation, preprocess_observation
    f = prepare_canonical_observation if env.metadata.get("canonical_observations", False) else preprocess_observation
    return f(obs)


def add_noise(o, probe, level, gen):
    if probe == "noise":
        for cam in CAMS:
            x = o[cam].float()
            o[cam] = probes.noisy(x / 255.0 if x.max() > 1.5 else x, level, gen)
    return o


class Policy:
    """The small VLA (train.py): one action chunk per decision, the first n_exec actions executed."""

    def __init__(self, run, enc, env_cfg, n_exec=5):
        ck = torch.load(f"{run}/model.pt", weights_only=False)
        self.model = SmallVLA(**ck["cfg"])
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.norm = Norm.from_dict(ck["norm"])
        self.H, self.n_exec = ck["cfg"]["H"], n_exec
        self.feat = ck.get("feat", dict(res=128, crop_frac=1.0))
        self.e2e = "encoder" in ck
        self.enc = enc
        if self.e2e:                                                     # trained end to end: its own encoder
            self.enc = image_encoder()
            self.enc.load_state_dict(ck["encoder"])
        self.pre, _ = env_cfg.get_env_processors()

    def start(self, instruction, gen, probe, level):
        self.txt = torch.from_numpy(encode_texts([instruction]))
        self.gen, self.probe, self.level, self.queue = gen, probe, level, []

    def act(self, env, obs):
        if not self.queue:
            o = add_noise(self.pre(prepare(env, obs)), self.probe, self.level, self.gen)
            with torch.inference_mode():
                g = []
                for cam in CAMS:
                    x = o[cam].float()
                    x = x / 255.0 if x.max() > 1.5 else x
                    g.append(self.enc(e2e.prep_sim(x, self.feat["crop_frac"]) if self.e2e else prep_img(x, self.feat["res"], self.feat["crop_frac"])).half().float())
                s = torch.from_numpy(self.norm.state(o["observation.state"].numpy()).astype(np.float32))
                c = self.norm.unaction(self.model.sample(torch.stack(g, 1), s, self.txt, generator=self.gen).numpy())[0]
            self.queue = [c[i] for i in range(min(self.n_exec, self.H))]
        return np.clip(self.queue.pop(0), -1.0, 1.0).astype(np.float32)[None]


class SmolVLAPolicy:
    """Pretrained SmolVLA (lerobot/smolvla_libero), run exactly as lerobot-eval does: env and policy
    processors, the policy's own action queue, the instruction passed as the observation's "task"."""

    def __init__(self, env_cfg):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.envs import make_env_pre_post_processors
        from lerobot.policies import make_policy, make_pre_post_processors
        cfg = PreTrainedConfig.from_pretrained(SMOLVLA)
        cfg.pretrained_path, cfg.device = SMOLVLA, "cpu"
        self.policy = make_policy(cfg=cfg, env_cfg=env_cfg, rename_map=SMOL_RENAME)
        self.policy.eval()
        self.env_pre, self.env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=SMOLVLA,
            preprocessor_overrides={"device_processor": {"device": "cpu"},
                                    "rename_observations_processor": {"rename_map": SMOL_RENAME}})

    def start(self, instruction, gen, probe, level):
        from lerobot.processor import bind_relative_anchor
        self.instruction, self.gen, self.probe, self.level = instruction, gen, probe, level
        self.policy.reset()
        self.pre.reset()
        self.post.reset()
        bind_relative_anchor(self.policy, self.pre)

    def act(self, env, obs):
        from lerobot.processor import policy_output_to_transition, transition_to_policy_action
        o = add_noise(prepare(env, obs), self.probe, self.level, self.gen)
        o["task"] = [self.instruction]
        o = self.pre(self.env_pre(o))
        with torch.inference_mode():
            a = transition_to_policy_action(policy_output_to_transition(self.policy.select_action(o)))
        a = self.env_post({"action": self.post(a)})["action"]
        return a.to("cpu").numpy().astype(np.float32)


class Studio:
    def __init__(self, threads, runs=None, smolvla=True, keep_videos=0):
        torch.set_num_threads(threads)
        from libero.libero import benchmark
        b = benchmark.get_benchmark_dict()
        self.tasks = {s: [b[s]().get_task(i).language for i in range(10)] for s in SUITES}
        self.runs = sorted(os.path.dirname(p)[len(HERE) + 1:] for p in glob.glob(f"{HERE}/runs/*/model.pt"))
        if runs:                                                         # e.g. a public deployment
            self.runs = [r for r in self.runs if r[len("runs/"):] in runs]
        if smolvla:
            self.runs.append(SMOLVLA)
        self.keep_videos = keep_videos                                   # 0 keeps every video
        self.enc = image_encoder()
        self.policies, self.env, self.env_key = {}, None, None
        self.cond = threading.Condition()
        self.jpeg, self.frame_id = self.card(["Pick a scene and an instruction, then Preview or Run."]), 0
        self.status = dict(state="idle", step=0, max_steps=0, done=None, msg="", video=None)
        self.history, self.stop, self.worker = [], False, None

    # frames -----------------------------------------------------------------------------------------------
    @staticmethod
    def card(lines, w=720, h=400):
        im = Image.new("RGB", (w, h), (24, 26, 30))
        d = ImageDraw.Draw(im)
        for i, t in enumerate(lines):
            d.text((20, 20 + 18 * i), t, fill=(230, 230, 230))
        return Studio.to_jpeg(im)

    @staticmethod
    def to_jpeg(im):
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    def frame(self, obs):
        return np.concatenate([np.asarray(obs[f"observation.images.{c}"][0]) for c in ("image", "image2")], 1)

    def publish(self, img=None, jpeg=None, **status):
        with self.cond:
            if img is not None:
                im = Image.fromarray(img).resize((img.shape[1] * 3 // 2, img.shape[0] * 3 // 2), Image.LANCZOS)
                jpeg = self.to_jpeg(im)
            if jpeg is not None:
                self.jpeg, self.frame_id = jpeg, self.frame_id + 1
            self.status.update(status)
            self.cond.notify_all()

    # simulation -------------------------------------------------------------------------------------------
    def get_env(self, suite, tid):
        if self.env_key != (suite, tid):
            from lerobot.envs.configs import LiberoEnvConfig
            from lerobot.envs.factory import make_env
            if self.env is not None:
                self.env.close()
            self.env_cfg = LiberoEnvConfig(task=suite, task_ids=[tid])
            self.env = make_env(self.env_cfg, n_envs=1, use_async_envs=False)[suite][tid]
            self.env_key = (suite, tid)
        return self.env

    def policy(self, run):
        if run not in self.policies:
            self.publish(jpeg=self.card([f"Loading {run} ..."]))
            self.policies[run] = (SmolVLAPolicy(self.env_cfg) if run == SMOLVLA
                                  else Policy(f"{HERE}/{run}", self.enc, self.env_cfg))
        return self.policies[run]

    def episode(self, req, act):
        suite, tid, layout = req["suite"], int(req["task"]), int(req["layout"])
        probe, level, seed = req.get("probe", "none"), float(req.get("level", 0)), int(req.get("seed", 0))
        instr = req["instruction"]
        scene_task = self.tasks[suite][tid]
        self.publish(jpeg=self.card([f"Loading {suite} scene {tid}, layout {layout} ..."]),
                     state="loading", step=0, done=None, msg="", video=None)
        env = self.get_env(suite, tid)
        env._envs[0].init_state_id = layout                             # object layout, 0-49
        obs, _ = env.reset(seed=[seed])
        rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
        if probe in probes.PHYSICAL:
            obs = probes.apply_physical(env, probe, level, rng)
        max_steps = env.call("_max_episode_steps")[0]
        self.publish(self.frame(obs), state="preview" if not act else "running", max_steps=max_steps)
        if not act:
            return
        pol = self.policy(req["run"])
        pol.start(instr, gen, probe, level)
        self.publish(self.frame(obs))
        frames, ok, step, t_next = [self.frame(obs)], False, 0, time.time()
        while step < max_steps and not self.stop:
            obs, rew, term, trunc, info = env.step(pol.act(env, obs))
            step += 1
            if "final_info" in info and isinstance(info["final_info"], dict):
                ok |= bool(np.asarray(info["final_info"].get("is_success", [False]))[0])
            elif "is_success" in info:
                ok |= bool(np.asarray(info["is_success"])[0])
            frames.append(self.frame(obs))
            if req.get("realtime"):                                      # LIBERO controls at 20 Hz
                t_next += 0.05
                time.sleep(max(0.0, t_next - time.time()))
            self.publish(frames[-1], step=step)
            if bool(np.asarray(term)[0]) or bool(np.asarray(trunc)[0]):
                break
        os.makedirs(f"{HERE}/media_full/studio", exist_ok=True)
        name = f"{time.strftime('%H%M%S')}_{suite}_t{tid}_l{layout}_{'ok' if ok else 'fail'}.mp4"
        save_video(f"{HERE}/media_full/studio/{name}", frames)
        res = "stopped" if self.stop else ("scene task done" if ok else "scene task not done")
        self.history.insert(0, dict(time=time.strftime("%H:%M:%S"), suite=suite, task=tid, layout=layout,
                                    scene_task=scene_task, instruction=instr, run=req["run"], probe=probe,
                                    level=level, steps=step, done=ok, result=res, video=name))
        if self.keep_videos:
            for h in self.history[self.keep_videos:]:
                if h["video"] and os.path.exists(p := f"{HERE}/media_full/studio/{h['video']}"):
                    os.remove(p)
                h["video"] = None
            self.history = self.history[:30]
        self.publish(state="finished", done=ok, msg=res, video=name)

    def check(self, req):
        """Only accept requests the page can make (the studio may be public)."""
        try:
            req["task"], req["layout"], req["seed"] = int(req["task"]), int(req["layout"]), int(req.get("seed", 0))
            req["level"], req["probe"] = float(req.get("level", 0)), req.get("probe", "none")
            ok = (req["suite"] in self.tasks and 0 <= req["task"] < 10 and 0 <= req["layout"] < 50
                  and 0 <= req["level"] <= MAX_LEVEL[req["probe"]]
                  and isinstance(req["instruction"], str) and len(req["instruction"]) <= 300
                  and req.get("run") in self.runs)
        except (KeyError, TypeError, ValueError, AttributeError):
            ok = False
        return ok

    def start(self, req, act):
        if self.worker is not None and self.worker.is_alive():
            return False

        def work():
            try:
                self.episode(req, act)
            except Exception as e:                                       # shown on the page
                self.publish(jpeg=self.card(["Error:", repr(e)[:110]]), state="error", msg=repr(e))
        self.stop = False
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()
        return True


def handler(st):
    def page():
        with open(f"{HERE}/studio.html", "rb") as f:
            return f.read()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype="application/json", code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send(page(), "text/html; charset=utf-8")
            elif self.path == "/config":
                self.send(json.dumps(dict(tasks=st.tasks, runs=st.runs,
                                          paraphrases=probes.PARAPHRASE)).encode())
            elif self.path == "/status":
                self.send(json.dumps(dict(status=st.status, history=st.history[:30])).encode())
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = -1
                try:
                    while True:
                        with st.cond:
                            st.cond.wait_for(lambda: st.frame_id != last, timeout=2)
                            jpeg, last = st.jpeg, st.frame_id
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            elif self.path.startswith("/video/"):
                p = f"{HERE}/media_full/studio/{os.path.basename(self.path)}"
                if os.path.exists(p):
                    self.send(open(p, "rb").read(), "video/mp4")
                else:
                    self.send(b"not found", "text/plain", 404)
            else:
                self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                req = json.loads(self.rfile.read(n) if 0 < n < 10000 else b"{}")
            except ValueError:
                req = {}
            if self.path in ("/run", "/preview"):
                if not isinstance(req, dict) or not st.check(req):
                    self.send(b'{"ok": false, "msg": "invalid request"}')
                    return
                ok = st.start(req, act=self.path == "/run")
                self.send(json.dumps(dict(ok=ok, msg="" if ok else "an episode is still running")).encode())
            elif self.path == "/stop":
                st.stop = True
                self.send(b'{"ok": true}')
            else:
                self.send(b"not found", "text/plain", 404)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve other machines (e.g. a container)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--runs", nargs="*", help="offer only these runs/ models, e.g. v3_224aug (default: all)")
    ap.add_argument("--no-smolvla", action="store_true", help="don't offer SmolVLA (too slow on small hosts)")
    ap.add_argument("--keep-videos", type=int, default=0, help="keep only the last N videos (0: all)")
    a = ap.parse_args()
    st = Studio(a.threads, a.runs, not a.no_smolvla, a.keep_videos)
    srv = ThreadingHTTPServer((a.host, a.port), handler(st))
    srv.daemon_threads = True
    print(f"studio: open http://127.0.0.1:{a.port}  (Ctrl+C to quit)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
