# Try it yourself

How to run the models in this repo by hand, watch what the robot does, and poke at it. All commands run
from the repo root (`~/robo/vla_lab`) on the CPU. No GPU is needed.

## 0. Setup

On this machine everything is already installed in `.venv`. For a fresh clone:

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install "lerobot[smolvla,libero]"        # this repo used lerobot 0.7.0
```

The trained small-VLA checkpoints (`runs/`, 24 MB each) and the cached features (`data/`) are not in git.
On this machine they are already there. Elsewhere you have to train a model first (section 5).

**Two habits for every command:**
- `env -u PYTHONPATH`: clears a ROS `PYTHONPATH` that otherwise leaks wrong packages into the venv.
- `MUJOCO_GL=egl`: renders off-screen.

The first time LIBERO is imported, it may ask "Do you want to specify a custom path for the dataset
folder? (Y/N)". Answer `N`.

To list the task ids of every suite:

```bash
env -u PYTHONPATH .venv/bin/python -c "
from libero.libero import benchmark
b = benchmark.get_benchmark_dict()
for s in ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']:
    print(s); [print(f'  {i}: {n}') for i, n in enumerate(b[s]().get_task_names())]"
```

Good first picks, which the best model usually solves:
- LIBERO-Goal 7, "turn on the stove".
- LIBERO-Goal 4, "put the bowl on top of the cabinet".
- LIBERO-Object 9, "orange juice into the basket".

## Studio: pick and watch in the browser

The easiest way in is a local web page:

```bash
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python studio.py
xdg-open http://127.0.0.1:7860          # in a second terminal; Ctrl+C in the first one quits
```

- **Choose:** a model, suite, scene and object layout (0-49).
  - The model can be any `runs/*` small VLA, or `lerobot/smolvla_libero`.
  - SmolVLA is run as `lerobot-eval` runs it. It takes about 30 s to load the first time, then runs at
    about 3-4 steps per second, so an episode takes 30-90 s.
- **Instruction:** pick one of the 40 training instructions or a paraphrase from the list, or type any text.
- **Perturbation:** optional, with a level (section 3).
- **Buttons:**
  - **Preview scene** shows the starting state.
  - **Run** streams both cameras live while the robot works.
  - **Stop** ends the episode.
- **Runs table:** every run is listed with its result and an mp4, saved in `media_full/studio/`.
- **Result:** "Scene task done" is judged on the scene's own task, not on typed text.

The page only listens on 127.0.0.1, and it runs one episode at a time.

The command-line equivalents follow.

## 1. Watch the small VLA do one task (about 15 s)

```bash
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python eval_small.py --run runs/v3_224aug \
    --suite libero_goal --tasks 7 --n 1 --video media_full/try
xdg-open media_full/try/libero_goal_t7_l0_ok.mp4
```

- **Output.** One line per task (`success`, `steps`, `inferences`), then a summary with a 95% interval.
- **Video.** Each episode is saved as `<suite>_t<task>_l<layout>_<ok|fail>.mp4`:
  - Left: the agentview camera. Right: the wrist camera.
  - The images are as the policy sees them, upside down compared with the LIBERO renders. This is LeRobot's
    convention.
- **Main options:**

| option | meaning |
|---|---|
| `--run` | the model: `runs/v3_224aug` (best), `runs/v2_224` (no crop augmentation), `runs/v3_224aug_notext` (trained without instructions), `runs/v1_s9500` (128 px) |
| `--suite` | `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` (Long) |
| `--tasks` | task ids, e.g. `--tasks 1 4 7`; all 10 if left out |
| `--n` | episodes per task, run in parallel; each uses a different object layout |
| `--layout-block b` | use layouts 5b to 5b+4 instead of 0 to 4 (with `--n 5`); the seed does **not** change the layout |
| `--seed` | changes only the sampling noise of the policy |
| `--video DIR` | save every episode as mp4 |
| `--out FILE.json` | save the results |

A full suite (10 tasks x 5 episodes) takes 5-10 minutes:

```bash
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python eval_small.py --run runs/v3_224aug \
    --suite libero_object --n 5 --out logs/my_object.json
```

## 2. Give it your own instruction

`--instruction` replaces the task's instruction with any text you type. The simulator still judges success
on the original task, so read the video, not the success flag.

LIBERO-Goal is the place for this: all 10 tasks share one kitchen scene, so the instruction alone decides
what to do. For example, in the "put the bowl on the stove" scene:

```bash
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python eval_small.py --run runs/v3_224aug \
    --suite libero_goal --tasks 1 --n 1 --instruction "turn on the stove" --video media_full/try_own
```

In our test the robot turned the stove on (the burner glows red) and ignored the bowl. It is reported as
`success: 0`, because the original task was the bowl.

Things to try:
- **Another Goal task's instruction** in any Goal scene, e.g. "open the middle drawer of the cabinet".
- **A paraphrase**, e.g. "switch the stove on". Stage 1c measured 66% to 52% over all Goal paraphrases.
- **Something it never saw**, e.g. "close the drawer" or "pick up the plate". The instruction encoder maps
  any text to the nearest thing it knows, so expect one of the 10 trained behaviours, or dithering.
- **An empty string** `--instruction ""`, then compare with `runs/v3_224aug_notext` (section 6 of
  [small_vla.md](small_vla.md)).

## 3. Perturb the scene (the stage 1c probes)

`--probe` and `--level` apply one change after each reset (`probes.py`):

| probe | level | what changes |
|---|---|---|
| `camera` | metres, e.g. `0.1` | the agentview camera moves sideways |
| `light` | factor, e.g. `0.3` or `1.8` | the scene lights get dimmer or brighter |
| `objects` | metres, e.g. `0.06` | every movable object shifts by up to +-level in x and y |
| `noise` | std, e.g. `0.05` | Gaussian noise on the images the policy sees (pixel values 0-1) |
| `paraphrase` | unused | the built-in paraphrase of the instruction |

```bash
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python eval_small.py --run runs/v3_224aug \
    --suite libero_goal --tasks 7 --n 1 --probe camera --level 0.2 --video media_full/try_cam
```

- With `camera`, `light` and `objects`, the episodes of one task run one after another in a single process,
  which is slower than parallel processes.
- Compare against the same command without `--probe`.
- The full probe sweep, which skips any configuration that already has a result in `logs/probes/`, is
  `scripts/run_probes.py`:
  - It runs 5 processes at a time; `--procs 3` uses less memory.

```bash
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python scripts/run_probes.py --run runs/v3_224aug --procs 3
```

## 4. Run SmolVLA (stage 1b)

LeRobot's own evaluator, with the pretrained `lerobot/smolvla_libero` (downloaded on first use). On this
CPU it takes about 2 minutes per episode; the small VLA takes about 10 s. Two episodes of one task:

```bash
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/lerobot-eval --policy.path=lerobot/smolvla_libero \
    --policy.device=cpu --env.type=libero --env.task=libero_object --env.task_ids='[0]' \
    --eval.batch_size=1 --eval.n_episodes=2 --env.max_parallel_tasks=1 --seed=1000 \
    --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
    --output_dir=outputs/try_smolvla
```

- **Videos:** `outputs/try_smolvla/videos/`.
- **Success rate:** `outputs/try_smolvla/eval_info.json`.
- **The 1b run:**
  - Used `--env.task=libero_spatial,libero_object,libero_goal,libero_10`, `--eval.batch_size=3`,
    `--eval.n_episodes=3` and `--eval.use_async_envs=true`.
  - 120 episodes in all, 4 hours.
- The `--rename_map` is required: the checkpoint names its cameras `camera1`/`camera2`.

## 5. Train a small VLA from scratch

Two steps, as described in [small_vla.md](small_vla.md) section 4. Check free disk space first (`df -h /`).

**Step 1: cache the frozen features.**
- 224 px: 27 GB on disk, about 2.5 h.
- Each crop copy: another 27 GB, about 3 h.
- The script stops itself if free space drops below `--min-free-gb` (default 50).

```bash
env -u PYTHONPATH .venv/bin/python scripts/cache_feats.py --res 224 --out data/feats224
env -u PYTHONPATH .venv/bin/python scripts/cache_feats.py --res 224 --out data/feats224 --crops 2 --crops-only  # optional
```

**Step 2: train.**
- 7000 steps take about 4.5 h.
- Progress and the validation loss go to `runs/<name>/log.json`.
- `--no-text` trains the no-instruction ablation.

```bash
env -u PYTHONPATH .venv/bin/python train.py --feats data/feats224 --out runs/my_model --steps 7000 --aug
```

Then evaluate `runs/my_model` as in section 1. `data/feats224` is no longer on this machine (only the 128 px
`data/feats` is), so step 1 has to be rerun first.

**Better, with a GPU: train the image encoder too** ([end_to_end.md](end_to_end.md)). It needs no feature
cache, only 26.9 GB of 128 px frames, and took 83.5-91.5% average success against 56% above:

```bash
python scripts/prep_frames.py --out data/frames128.npy      # once, about 8 min on a GTX 1070
python train_e2e.py --enc-lr 1.0 --steps 12000 --out runs/my_e2e_model     # about 68 min on a GTX 1070
```

Copy `runs/my_e2e_model` to the machine with LeRobot and LIBERO and evaluate it as in section 1; `studio.py`
lists it too.

## 6. Turn videos into GIFs

```bash
env -u PYTHONPATH .venv/bin/python -c "
import sys; sys.path.insert(0, 'scripts')
from make_figs import to_gif
to_gif(['media_full/try/libero_goal_t7_l0_ok.mp4'], ['turn on the stove'], 'media_full/try.gif')"
```

`to_gif` takes several clips, which it stacks vertically, one caption per clip; `stride` skips frames.

## Reading the results honestly

- **5 episodes per task is very few.** The same layouts with different sampling noise moved one task from
  5/5 to 2/5.
- Judge a change only at the suite level (50-100 episodes), and only by differences of about 10 points or
  more.
- Do not rely on `--seed` to get new situations: it never changes the object layout. Use `--layout-block`.
