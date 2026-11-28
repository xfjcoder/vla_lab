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
