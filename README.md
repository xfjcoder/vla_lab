# vla_lab

Vision-language-action models (VLAs) on a laptop: a Ryzen 7 7730U with 16 threads and 37 GB of RAM, no CUDA,
plus RunPod credit for GPU work. The research done before starting is in [docs/research.md](docs/research.md).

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

### Stage 2: a small VLA built here, on the CPU

- A frozen small VLM (SmolVLM class) computes image and instruction features once; they are cached.
- A small flow-matching action head, which outputs action chunks, trains on the cached features using the
  LIBERO demonstrations.
- Compared with SmolVLA on the same suites and probes, and with a no-language baseline.

### Stage 3: GPU work on RunPod

Fine-tuning a real VLA (SmolVLA or π0.5) for one of the following:
- the Stage 1c failure modes, e.g. training with the same perturbations;
- a task of our own;
- RL fine-tuning in simulation (as SimpleVLA-RL).

The scope is decided after Stages 1-2.
