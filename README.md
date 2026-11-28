# vla_lab

Vision-language-action models (VLAs) on a laptop: a Ryzen 7 7730U with 16 threads and 37 GB of RAM, no CUDA,
plus RunPod credit for GPU work. The research done before starting is in [docs/research.md](docs/research.md),
and which GPUs would help (GTX 1070 to H100) is in [docs/gpu.md](docs/gpu.md).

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

**2b so far.** `vla_small.py` (6.2M parameters: a 2-layer encoder over 34 observation tokens, a 4-layer decoder
over 10 action tokens), `train.py`, `eval_small.py` (LeRobot's own LIBERO wrapper and observation processing).
- ~1 s per step at batch 128 while sharing the CPU with the 1b evaluation, so 20k steps take ~5 h. That is over
  the 2 h gate, which assumed an idle CPU.
- Validation loss 0.57 / 0.41 / 0.38 at steps 1k / 2k / 5k, then flat to 9.5k while training loss keeps falling.
- The step-5000 checkpoint already works in the simulator: LIBERO-Object tasks 0-2, 3 episodes each, 4/9
  (0, 2, 2), ~1 min per task.

### Stage 3: GPU work on RunPod

Fine-tuning a real VLA (SmolVLA or π0.5) for one of the following:
- the Stage 1c failure modes, e.g. training with the same perturbations;
- a task of our own;
- RL fine-tuning in simulation (as SimpleVLA-RL).

The scope is decided after Stages 1-2.
