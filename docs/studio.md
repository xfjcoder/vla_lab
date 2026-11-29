# VLA Studio

A local web page for trying the VLAs in this repo interactively:
1. Pick a LIBERO scene and a model, either the small VLA built from scratch here or SmolVLA.
2. Give an instruction: one of the 40 training instructions, a paraphrase, or any text you type.
3. Watch the robot carry it out, streamed live from the MuJoCo simulator.

Code: `studio.py` (server) and `studio.html` (page).

![the studio during a run](../media/studio.png)

*The "put the bowl on the stove" scene with the typed instruction "turn on the stove", at step 142.
The burner is already on. The table lists earlier runs with their results and videos.*

![small VLA and SmolVLA, same typed instruction](../media/studio_compare.gif)

*The same scene, layout and typed instruction for both models: the small VLA (6.2M parameters, top) and
SmolVLA (450M, bottom). Both turn the stove on. LIBERO counts both runs as failures, because the scene's own
task is the bowl.*

## Run it

```bash
cd vla_lab
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python studio.py
xdg-open http://127.0.0.1:7860
```

Ctrl+C in the terminal quits. The setup is that of [try_it.md](try_it.md):
- The venv with `lerobot[smolvla,libero]`.
- A small-VLA checkpoint in `runs/` for the small models. Checkpoints are not in git; train one as in
  try_it.md section 5.
- SmolVLA needs no checkpoint of ours: it is downloaded from the Hugging Face Hub on first use.

## What you can do

| control | effect |
|---|---|
| Model | any `runs/*` small VLA (the best, `v3_224aug`, by default), or `lerobot/smolvla_libero` |
| Suite, Scene | the 4 LIBERO suites and their 10 scenes; each scene has its own task |
| Object layout | LIBERO's fixed initial states 0-49 |
| Sampling seed | the policy's sampling noise; it does not change the layout |
| Instruction | pick from the list (40 training instructions, plus paraphrases), or edit the text freely; blank is allowed |
| Perturbation | camera shift, light scale, object shift or pixel noise, with a level (the stage 1c probes, `probes.py`) |
| Real time | paces the episode at LIBERO's 20 Hz control rate where the CPU allows |
| Preview scene / Run / Stop | show the initial state / run an episode / end it |

**Runs table and videos.**
- Every run is added to the table, and its video (agentview | wrist) is saved to `media_full/studio/`.
- "Scene task done" is LIBERO's success check for the scene's own task. With a typed instruction, watch the
  video instead.

**Good things to try:**
- **LIBERO-Goal with another task's instruction.** All 10 Goal tasks share one kitchen, so the instruction
  alone decides what happens.
- **Paraphrases and unseen instructions.**
- **The same run with the small VLA and with SmolVLA.**
- **The no-instruction model** (`v3_224aug_notext`): it ignores whatever you type.

## How it works

- **Server.** `studio.py` uses only the Python standard library for the web part (`http.server`).
- **Environment.** It keeps one LIBERO environment in its own process (LeRobot's wrapper,
  `use_async_envs=False`). That way the object layout can be set directly, and the physical perturbations
  can edit the MuJoCo model after reset.
- **Episode loop.** It is the one in `eval_small.py`. Each simulator step's camera images are JPEG-encoded
  and pushed to the page as an MJPEG stream (`/stream`). The page polls `/status` for progress and the runs
  table.
- **Models.** Both share one interface: `start(instruction)`, then `act(observation)` returns one action.
  - The small VLA samples a 10-action chunk by flow matching and executes 5 of them, then re-plans.
  - SmolVLA runs exactly as `lerobot-eval` runs it: LeRobot's environment and policy processors, the
    camera rename map, the policy's own action queue. The typed text replaces the observation's `task`.
- **Speed on the Ryzen 7 7730U CPU:**

| | episode | first load |
|---|---|---|
| small VLA | 10-20 s | few seconds |
| SmolVLA | 30-90 s (3-4 steps per second) | about 30 s |

- **Access.** The page serves only 127.0.0.1 unless started with `--host 0.0.0.0`. It runs one episode at a
  time.

## Can it run on GitHub?

**Not on GitHub itself.** GitHub Pages serves only static files. The studio needs a running Python process
with MuJoCo, PyTorch and the models. The options, none of which has been tried yet:

| where | how | catch |
|---|---|---|
| GitHub Codespaces | a cloud VM opened from the repo; run `studio.py` there, and Codespaces forwards port 7860 to your browser | about 5 GB of dependencies and model downloads; 2-4 CPU cores, so slower than this laptop; free monthly hours are limited; needs a checkpoint (not in git); off-screen rendering may need `MUJOCO_GL=osmesa` |
| Hugging Face Spaces (Docker, free CPU tier) | a public URL anyone can open; start with `--host 0.0.0.0` | 2 vCPUs, so slow; one episode at a time for all visitors; the checkpoint has to be published |
| GitHub Pages, replay only | a static page that plays pre-recorded runs (the videos in `media_full/studio/`) for each scene and instruction | no live simulation and no free-text instructions; only what was recorded |
