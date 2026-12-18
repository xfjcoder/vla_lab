# vla_lab

Vision-language-action models (VLAs) on a laptop: a Ryzen 7 7730U with 16 threads and 37 GB of RAM, no CUDA.
From Stage 2d on, a desktop with a GTX 1070 (8 GB), reached over SSH, does the GPU work; RunPod credit is for
anything larger. The research done before starting is in [docs/research.md](docs/research.md),
and which GPUs would help (GTX 1070 to H100) is in [docs/gpu.md](docs/gpu.md).
How the small VLA of Stage 2 is built and trained (theory, structure, GIFs): [docs/small_vla.md](docs/small_vla.md).
Training its image encoder end to end on the GTX 1070 (56% to 83.5-91.5% average success, with videos and
probes): [docs/end_to_end.md](docs/end_to_end.md).
To run the models yourself (watch episodes, type your own instructions, perturb the scene, train):
[docs/try_it.md](docs/try_it.md).

**VLA Studio** ([docs/studio.md](docs/studio.md)):
- A local web page: pick a scene, a model (the small VLA built here or SmolVLA) and any instruction, and watch
  the robot carry it out live.
- `env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python studio.py`, then open http://127.0.0.1:7860.

![VLA Studio](media/studio.png)

## Plan

Each stage has a gate written down before it starts. An experiment that would take more than about 4 h on this
CPU changes its method or moves to RunPod.

### Stage 1: an existing VLA on the CPU (SmolVLA on LIBERO)

SmolVLA (0.45B, Hugging Face LeRobot) is the open VLA small enough for CPU inference, and LIBERO (robosuite /
MuJoCo, four suites of 10 tasks) is the benchmark it reports on.

- **1a, feasibility gate.**
  - Set up LeRobot and LIBERO in a separate environment.
  - Run one LIBERO episode with a LIBERO-tuned SmolVLA checkpoint on the CPU.
  - Measure milliseconds per action chunk and wall time per episode.
  - Gate: one full suite (10 tasks x 10 episodes) fits in about 1 h, and the episode succeeds as often as
    expected.
- **1b, reproduce.**
  - Success rate per suite with confidence intervals, against the paper (87.3% average) and third-party
    re-runs (60-83%).
  - Gate: within the CIs of a published figure, or a documented reason why not.
- **1c, robustness probes.**
  - Changes in the style of LIBERO-Plus / LIBERO-PRO: camera pose, lighting, object start positions,
    paraphrased instructions.
  - Measure how much each costs.

**1a result: works on the CPU, too slow for full evaluations here.** LeRobot 0.7.0 with CPU PyTorch 2.15,
`lerobot/smolvla_libero`, LIBERO-Object task 0. The checkpoint names its cameras `camera1`/`camera2`, so
evaluation needs `--rename_map`. LIBERO's first import asks an interactive question; answering N once writes
its config.

- 1 episode at a time: 2/2 succeeded, 94 s per episode.
- 5 at once (`--eval.batch_size=5 --eval.use_async_envs=true`): 4/5, 61.5 s per episode, 6.5 cores busy.
- Where the time goes (cProfile): inference, 10.6 s per 50-action chunk, ~3.8 s of it per camera image at
  512 x 512. Fixed costs: ~20 s of imports and ~8 s per environment build. An episode takes 3 chunks if it
  succeeds early and up to 6 (LIBERO-Object, 280 steps) or 11 (LIBERO-Long, 520 steps) if it fails.
- Estimated cost: one suite of 100 episodes ~1.7 h, the full 400 ~6-7 h, and a robustness probe the same again
  per change. Over the gate.
- Intel's OpenVINO exports of this policy (`OpenVINO/smolvla-libero-{w8a16,fp16}-ov`) do not load. They were
  exported with OpenVINO 2026.1. They fail to compile with 2026.4 (what their `physicalai` package requires),
  and also with 2026.1 itself. Dropped.

So the laptop is for development and small checks, and the full evaluations go to a GPU (RunPod).

**1b result (reduced): 77/120 = 64.2% [55.3, 72.2], well below the paper's 87.3%.** 3 episodes per task, all
40 tasks, seed 1000, batch 3, 4.0 h on the CPU (`logs/s1b_n3.txt`, `outputs/s1b_n3/eval_info.json`).

| suite | here | 95% CI | paper |
|---|---|---|---|
| Spatial | 17/30 = 56.7% | 39.2-72.6 | 90 |
| Object | 22/30 = 73.3% | 55.6-85.8 | 96 |
| Goal | 24/30 = 80.0% | 62.7-90.5 | 92 |
| Long (LIBERO-10) | 14/30 = 46.7% | 30.2-63.9 | 71 |

- Every suite is below its paper figure, three of four outside the CI. The overall rate sits at the low end of
  the third-party re-runs (60-83%), which also use this Hub checkpoint.
- The failures are spread out: only 3 of 40 tasks failed all 3 episodes (Spatial 5, Long 6 and 7). In Spatial
  5 ("...on the ramekin...") the bowl ends back on the ramekin and the arm drifts.
- Why it falls short is not established. Candidates: the Hub checkpoint is not the paper's, evaluation
  settings differ (actions executed per chunk, seeds), CPU numerics. Settling it needs 50-episode runs on a GPU.
  Gate 1b passes only on its "documented reason" branch, and the reason is incomplete.

**1c result: for the small VLA of Stage 2, lighting and paraphrases have no measurable cost; object positions,
large camera shifts and pixel noise do.**
- **Why the small model and not SmolVLA:** a probe on SmolVLA costs hours on this CPU, against ~5 min for
  the small model (v3_224aug).
- **Probes:** `probes.py`, run by `scripts/run_probes.py`.
  - Physical probes change the simulator after every reset (LIBERO rebuilds it on reset), in-process.
  - A control runs the same path with no change.
- **Setup:**
  - LIBERO-Goal and LIBERO-Spatial, 10 tasks x 5 episodes each, layouts 0-4.
  - Results and per-task counts: `logs/probes/`.
  - Levels: `media_full/probe_levels.png` (not in the repo).
- **p** is a two-proportion test of both suites together (100 episodes) against the control.

| probe | level | Goal | Spatial | both | p vs control |
|---|---|---|---|---|---|
| none (Stage 2c run) | | 33/50 = 66% | 32/50 = 64% | 65% | 0.19 |
| **control** (physical path, no change) | | 30/50 = 60% | 26/50 = 52% | **56%** | |
| camera moved sideways | 5 cm | 32/50 = 64% | 35/50 = 70% | 67% | 0.11 |
| | 10 cm | 24/50 = 48% | 23/50 = 46% | 47% | 0.20 |
| | 20 cm | 17/50 = 34% | 13/50 = 26% | **30%** | 0.0002 |
| light, diffuse intensity | x0.3 | 29/50 = 58% | 29/50 = 58% | 58% | 0.78 |
| | x1.8 | 30/50 = 60% | 21/50 = 42% | 51% | 0.48 |
| objects moved, uniform in x and y | +-3 cm | 24/50 = 48% | 18/50 = 36% | **42%** | 0.048 |
| | +-6 cm | 14/50 = 28% | 11/50 = 22% | **25%** | <0.0001 |
| pixel noise (std, images in [0, 1]) | 0.05 | 21/50 = 42% | 25/50 = 50% | 46% | 0.16 |
| | 0.1 | 14/50 = 28% | 16/50 = 32% | **30%** | 0.0002 |
| paraphrased instruction | | 26/50 = 52% | 26/50 = 52% | 52% | 0.57 |

- **The control is 9 points below the Stage 2c run** on the same layouts (p = 0.19). The only differences
  are one no-op step after reset and other sampling noise. So differences of ~10 points between single rows
  are noise.
- **Object positions: the largest cost, in both suites.** Up to 6 cm halves success (56% to 25%), and even
  3 cm costs 14 points.
  - The policy imitates the demonstrations' fixed layouts rather than reaching for wherever the object is.
  - That matches LIBERO-PRO's finding for large VLAs.
- **Camera: graded.** No cost at 5 cm, 47% at 10 cm, 30% at 20 cm.
- **Pixel noise: costly for its size.** Noise of 0.1 costs as much as a 20 cm camera shift. The features
  were never trained with noise, and cached crops do not cover it.
- **Lighting: no measurable cost.** Spatial at x1.8 drops to 42%, but that is within noise (p = 0.32 against
  its own control).
- **Paraphrase: no measurable cost against the control** (52% vs 56%). Against the 2c run it is 13 points
  (p = 0.06).
  - The MiniLM embedding of a paraphrase is close to the original.
  - The Spatial paraphrases keep the landmark nouns ("cookie box", "ramekin").
- **Per task, the averages hide large differences.** In Goal:
  - Task 7 ("turn on the stove") and task 4 ("put the bowl on top of the cabinet") hold 3-5/5 under every
    probe. Both are coarse targets.
  - Task 3 ("open the top drawer and put the bowl inside") and task 6 ("put the cream cheese in the bowl") are
    near 0 already in the control.

### Stage 2: a small VLA built here, on the CPU

- A frozen small VLM (SmolVLM class) computes image and instruction features once; they are cached.
- A small flow-matching action head, which outputs action chunks, trains on the cached features using the
  LIBERO demonstrations.
- Compared with SmolVLA on the same suites and probes, and with a no-language baseline.

**Design, set by what this CPU can do.**
- Only the action head trains. Encoders are frozen and their features computed once, over 273k frames x 2
  cameras = 546k images.
- Encoder throughput here (images/s, batch 32, 4 threads, with a SmolVLA evaluation running alongside):
  ResNet-18 at 128 px 90, DINOv2-small at 224 px 8. ResNet-18 is the only one that encodes the dataset in
  hours, not days.
- The result is a VLA in structure (vision encoder, language encoder, action expert generating chunks by flow
  matching, as SmolVLA and π0), but with frozen, non-VLM encoders. The gap to a real VLA is part of what is
  measured.

**Targets.** Small policies trained from scratch on LIBERO reach ~72-76% (Diffusion Policy 72.4%, fine-tuned
Octo 75.1%, MDT 76.1%, from the OpenVLA paper). SmolVLA is 60-87% depending on the re-run.

**Gates.**
- 2a: features cached in under 2 h.
- 2b: the head trains in under 2 h, and LIBERO-Object reaches >= 50% over 50 episodes before scaling to all
  four suites.
- 2c: all four suites, 10 episodes per task; a no-language ablation (instruction blanked) should fail on
  LIBERO-Goal, where the scene is the same and only the instruction says what to do.

**2a result: passed.** `scripts/cache_feats.py` cached all 546k images in 61 min (149 images/s), 9 GB fp16.
Videos are decoded with PyAV (LeRobot's torchcodec here is a CUDA build that does not load).

**2b result: passed at 224 px (54%), failed at 128 px (32%).** Code: `vla_small.py` (6.2M parameters: a 2-layer
encoder over the observation tokens, a 4-layer decoder over 10 action tokens), `train.py`, `eval_small.py`
(LeRobot's own LIBERO wrapper and observation processing; `--video` saves clips).

All results are LIBERO-Object, 10 tasks x 5 episodes:

| run | features | steps | val loss | success | 95% CI |
|---|---|---|---|---|---|
| v1, step 9.5k | 128 px, 4 x 4 grid | 9.5k of 20k | 0.380 | 15/50 = 30% | 19-44 |
| v1, step 15k | 128 px, 4 x 4 grid | 15k of 20k | 0.393 | 16/50 = 32% | 21-46 |
| v2_224 | 224 px, 7 x 7 grid | 7k | 0.356 | 27/50 = 54% | 40-67 |

- **128 px.** Validation loss was flat from step 5k while training loss kept falling. In failures the arm
  goes down into the clutter, often never grasps the named object, and carries an empty gripper to the basket
  (`media/v1_s9500_sheet.png`). It learned the motion and the goal, not where the object is. One grid cell
  covers about a quarter of the table, and the objects are a few pixels across at 128 px.
- **224 px (7 x 7 grid), otherwise identical.** Per task, out of 5: 4 4 3 2 4 2 2 4 2 0; orange juice still
  never succeeds. The difference from 32% is significant (two-proportion z = 2.2, p = 0.03).
  - Cost: cache 141 min (27 GB), training 2.1 s per step, 4.4 h for 7k steps on an idle CPU. Both are over
    the 2 h gates; on the CPU this is the price of the resolution.
- **Random crops (option 2), run v3_224aug.**
  - Two cached copies of every image, each a random crop of 90% of the side (a new position per frame and
    copy), at 224 px: 55 GB, 6.1 h to cache. Disk allowed only 2 copies, a weak stand-in for fresh crops at
    every step.
  - Training picks one copy per sample, then runs the same 7k steps (2.35 s per step from disk, 4.6 h).
  - Evaluation uses a centre crop. Validation loss 0.352.
  - **Evaluation caveat, found here.** LeRobot ties sub-environment i to LIBERO's fixed initial state i (the
    object layout), and the seed does not change it: the first image is identical across seeds. Every
    evaluation above, and SmolVLA's in 1b, used layouts 0-4 of each task (0-2 for SmolVLA). A rerun with
    another seed repeats the same layouts with different sampling noise.
    - `eval_small.py --layout-block b` uses layouts 5b to 5b+4: each reset moves every sub-environment on by
      n layouts.
  - Both 224 px models on two layout blocks (100 distinct layouts):

| run | layouts 0-4 | same layouts, seed 2000 | layouts 5-9 | distinct layouts total | 95% CI |
|---|---|---|---|---|---|
| v2_224 (no crops) | 27/50 | 26/50 | 26/50 | 53/100 = 53% | 43-63 |
| v3_224aug (crops) | 33/50 | 33/50 | 28/50 | 61/100 = 61% | 51-70 |

  - **Crops: no significant gain** (z = 1.1, p = 0.25). The first block favoured them, and the second
    nearly erased the gap.
  - The per-task changes are consistent across blocks and cancel out. Orange juice went from 1/15 to 15/15
    episodes; cream cheese from 11/15 to 3/15.
  - On LIBERO-Object, 61% is well below the OpenVLA paper's baselines: Diffusion Policy 92.5% and fine-tuned
    Octo 85.7%. (Their four-suite averages, 72-75%, are lower because Object is the easiest suite.) It is
    near SmolVLA's reduced re-run here, 22/30 = 73% on Object, on layouts 0-2.
  - Two cached crop copies are a weak form of augmentation. Fresh crops at every step, with a trainable
    encoder, are what Diffusion Policy uses, and they need a GPU (see [docs/gpu.md](docs/gpu.md)).

**2c: all four suites, v3_224aug.** 10 tasks x 5 episodes each (layouts 0-4); Object over layouts 0-9.

| suite | small VLA, 6M | 95% CI | SmolVLA, reduced run here | Diffusion Policy (OpenVLA paper) |
|---|---|---|---|---|
| Spatial | 32/50 = 64% | 50-76 | 17/30 = 57% | 78.3 |
| Object | 61/100 = 61% | 51-70 | 22/30 = 73% | 92.5 |
| Goal | 33/50 = 66% | 52-78 | 24/30 = 80% | 68.3 |
| Long | 17/50 = 34% | 22-48 | 14/30 = 47% | 50.5 |
| average | 56% | | 64.2% | 72.4 |

- **Per task:**
  - Spatial: 1 3 4 4 1 2 5 5 3 4.
  - Goal: 3 5 5 2 4 4 2 5 1 2.
  - Long: 1 3 5 2 1 3 2 0 0 0. Its last three tasks never succeed.
- **Comparison:** a 6M-parameter head on frozen ImageNet features, trained on a laptop CPU, comes within ~8
  points of SmolVLA (0.45B, VLM backbone) on this CPU. Per suite, every CI overlaps SmolVLA's.
- **Gap to the paper:** it trails Diffusion Policy most on Object and Long.

**No-language ablation (v3_224aug_notext): the model uses the instruction.** Same features and crops, the
instruction embedding blanked during training and evaluation. Layouts 0-4.

| suite | with instruction | without | 95% CI without |
|---|---|---|---|
| Goal | 33/50 = 66% | 5/50 = 10% | 4-21 |
| Object | 33/50 = 66% | 15/50 = 30% | 19-44 |

- **Goal:** the scene is shared and only the instruction names the task. Without it, success falls to about
  what one fixed behaviour gets on 1 of 10 tasks; per task 1 1 1 0 1 1 0 0 0 0.
- **Object:** the layout partly identifies the task, so it keeps more: 2 0 0 1 3 0 0 2 5 2.
- **Validation loss barely changed** (0.359 vs 0.352). On this data, loss is a poor proxy for success; the
  instruction matters on a minority of frames, but they decide the episode.

**Stage 2 summary.**
- A 6.2M-parameter flow-matching action head on frozen ResNet-18 features and a MiniLM instruction
  embedding reaches 56% average over the four LIBERO suites. SmolVLA reaches 64% under the same CPU
  evaluation.
- Resolution mattered: 128 to 224 px took LIBERO-Object from 32% to 53%, the one change shown to work.
- Cached-crop augmentation did not show a significant gain.
- The model uses language: blanking the instruction drops Goal from 66% to 10%.
- Next steps need a trainable encoder, so a GPU: done in Stage 2d, below.

### Stage 2d: the image encoder trained end to end, on a GTX 1070

Details, all runs, videos and caveats: [docs/end_to_end.md](docs/end_to_end.md).

The Stage 2 model trained only the action head on frozen ResNet-18 features. Here the ResNet-18 is fine-tuned
together with the head, on 128 px frames with a fresh random crop (90% of the side) for every image at every
step (`scripts/prep_frames.py`, `train_e2e.py`, `e2e.py`). The model, loss and schedule are otherwise the
same. On the GTX 1070 (fp32) a 7k-step run takes about 40 min (the cached 224 px feature run took 4.4 h on
the laptop's CPU; head-only training on the same 128 px features was about 16x faster on the 1070).

![results](media/e2e_results.png)

**Result: 56% to 83.5-91.5% average over the four suites, and the encoder is the cause.**
- **Best config** (12k steps, encoder learning rate equal to the head's): 183/200 = 91.5% [87, 95] for the best
  of three seeds; the others scored 89.5% and 89.0%. Object 98%,
  Goal 98%, Spatial 90%, Long 80%. SmolVLA reaches 64% under the same CPU evaluation (reduced run) and 87.3%
  in its paper.
- **The encoder is what matters.** Same pipeline with the encoder frozen: Object 40%, against 78-98% in every run
  with it trained.
- **Run-to-run spread is about 2.5 points** (86.0% and 83.5% for two seeds of one 7k config). Differences of
  about 5 points between single runs are not meaningful; longer runs (12k, 20k) are a few points better. Three
  seeds of the 12k config span 89.0-91.5%; a narrower crop (0.7) scored 85.5%. 20k steps (89.0%), ResNet-34
  (90.0%) and a 224 px agentview (91.5%) add nothing; an encoder with random initial weights scores 74.5%, so
  the ImageNet start matters.
- **New layouts, same result.** `e2e_20k` on 20 further layouts per task (800 episodes): 88.1% [86, 90],
  against 89.5% on layouts 0-4. Checked by image distance: those layouts are no closer to the training
  demonstrations' start frames than layouts 0-4 are.
- **Robustness.** Light and pixel noise (std 0.1) no longer matter (the earlier model fell from 56% to 30%
  at noise 0.1; this one 90% to 88%). A 20 cm camera shift costs about 20 points. **Moving objects by 6 cm
  is the weakness: 48%.** A 224 px agentview did not fix it (52% against 53% for the same run at 128 px), so
  the limit looks like the data (one layout distribution), not the resolution.
- **Self-collected episodes** (`docs/end_to_end.md`, section 10): 195 successful rollouts of the best model in scenes
  with objects moved +-6 cm, added to the training set, did not help the moved-object probe (50 against 53); 1,529 episodes
  gave 61 (12k steps) and 52 (20k), under the 65 bar, with the clean score unchanged (183/200).
- **Augmenting with light and noise did not help** (79.5% average), and validation loss did not predict
  success.

![probes](media/e2e_probes.png)

Clips of the 12k run (more in [docs/end_to_end.md](docs/end_to_end.md#7-videos)). Left to right: a Long task it
solves; a Goal task that it solves unperturbed (top) and not with objects moved 6 cm (bottom), where the arm
hovers over the bowl region and the cream cheese stays on the table; and a scene given a different typed
instruction, "turn on the stove", which it carries out.

![Long](media/e2e_long.gif) ![objects moved](media/e2e_probe_objects.gif) ![typed instruction](media/e2e_instruction.gif)

### Stage 3: GPU work on RunPod

Fine-tuning a real VLA (SmolVLA or π0.5) for one of the following:
- the Stage 1c failure modes, e.g. training with the same perturbations;
- a task of our own;
- RL fine-tuning in simulation (as SimpleVLA-RL).

The scope is decided after Stages 1-2. Stage 2d suggests the first target: object positions (48% at +-6 cm),
which light and noise augmentation did not touch.
