# Vision-language-action models: what has been done (as of November 2026)

A literature scan done before starting this project. Figures are as reported by the papers or by third-party
re-runs, as noted, and are not checked here. Several come from secondary sources with inconsistent dates;
check the original paper before relying on a number.

## The idea

A vision-language-action model (VLA) takes a pretrained vision-language model (VLM) and adds an action
output. It maps camera images, a language instruction ("put the bowl in the drawer") and the robot's state
to motor commands, usually a short chunk of future actions. The name comes from Google's RT-2 (2023, 55B).
A newer branch, **world-action models** (WAMs), starts from a pretrained video-prediction model instead of a
VLM and predicts future frames together with actions ("dynamics-first" instead of "understanding-first").

## Main models

| model | year | size | open | action output | notes |
|---|---|---|---|---|---|
| RT-2 (Google) | 2023 | 55B | no | text tokens | coined "VLA" |
| Octo | 2024 | 27M / 93M | yes | diffusion head | not built on a VLM; 800k Open X-Embodiment demos |
| OpenVLA | 2024 | 7B | yes | discrete tokens | 970k Open X-Embodiment episodes |
| OpenVLA-OFT | 2025 | 7B | yes | continuous regression, chunks | fine-tuning recipe: LIBERO 76.5% -> 97.1% |
| π0 (Physical Intelligence) | 2024 | 3.3B | yes | flow matching | ~10k h of multi-robot data |
| π0.5 | 2025 | ~3B | yes | flow matching + subtask text | LIBERO ~96.9-97.5% depending on harness |
| π0.6\*, π0.7 | 2025-26 | | no | | RECAP: RL from autonomous rollouts and corrections; π0.7 adds subgoal images |
| GR00T N1 / N1.7 (NVIDIA) | 2025-26 | 2.2B / 3B | yes (NVIDIA Open Model License) | diffusion, dual system | humanoids; N1.7 uses ~20k h of egocentric human video |
| RDT-1B | 2024 | 1.2B | yes | diffusion | bimanual |
| TinyVLA | 2024 | 1B | yes | diffusion | no robot pretraining |
| SmolVLA (Hugging Face) | 2025 | 0.45B | yes | flow matching | 22.9k community episodes; runs on consumer hardware, CPU possible |
| VLA-Adapter | 2025 | 0.5B | yes | continuous | Qwen2.5-0.5B, no robot pretraining; LIBERO 97.3% (Pro: 98.5%); ~8 GPU-hours |
| X-VLA | 2025 | 0.9B | yes | flow matching | per-source soft prompts; LIBERO ~98% |
| LingBot-VLA (Ant Group) | 2026 | 4B | yes (Apache 2.0) | | |
| MolmoAct2 (AI2) | 2026 | | yes | | |
| DreamZero (NVIDIA) | 2026 | 14B | | video + actions (WAM) | 7 Hz closed loop |
| Cosmos Policy (NVIDIA) | 2026 | | | WAM | LIBERO 98.5%, RoboCasa 67.1% |
| Gemini Robotics 1.5, Figure Helix | 2025 | | no | | |

## Design patterns

- **Architecture.**
  - Monolithic: RT-2, OpenVLA, π0.
  - Dual-system: a slow VLM plus a fast action module (GR00T N1, CogACT).
  - Hierarchical: a planner plus a low-level controller (Hi Robot, HAMSTER).
- **Action output.** The trend runs from discrete tokens (RT-2, OpenVLA) to compressed tokens (FAST, DCT) to
  continuous heads: diffusion (Octo, RDT, GR00T) and, as the current default, **flow matching** (π0, π0.5,
  SmolVLA, X-VLA). Each call outputs a chunk of ~50 actions. Two outliers: VLA-0 writes actions as plain text,
  and LAPA, UniVLA and VLA-JEPA use latent actions.
- **Intermediate predictions.**
  - Text reasoning or subtasks: ECoT, π0.5, Gemini Robotics 1.5.
  - Future frames: GR-2, π0.7, all WAMs.
- **Execution.**
  - Action chunking.
  - Asynchronous inference: compute the next chunk while the current one runs (SmolVLA).
  - Real-time chunking (RTC, no retraining).
  - Server-robot splits that tolerate seconds of delay (AsyncVLA).

## Training

- **Pretraining data** has grown from ~10k h of teleoperation (π0) to community data (SmolVLA) to large-scale
  human egocentric video (GR00T N1.7), plus simulation and generated trajectories. One data-centric survey
  argues data engines, not architectures, are now the limit.
- **Post-training.** Fine-tuning recipes matter a lot: OpenVLA-OFT took the same model from 76.5% to 97.1% on
  LIBERO.
- **RL fine-tuning in simulation is growing.**
  - SimpleVLA-RL (ICLR 2026): online RL on OpenVLA-OFT, ~99% of the state of the art on LIBERO and +80%
    relative on RoboTwin. It reports policies finding new strategies not seen in the demos ("pushcut").
  - "What Can RL Bring to VLA Generalization?": PPO beats DPO and GRPO for VLAs, and RL improves semantic
    and execution robustness over supervised fine-tuning.

## Benchmarks and their limits

- **Suites:** LIBERO (4 suites of 10 tasks, robosuite / MuJoCo), SimplerEnv, CALVIN, Meta-World, RoboTwin
  2.0, RoboCasa, VLABench.
- **LIBERO is saturated:** OpenVLA-OFT 97.1%, π0.5 ~97%, X-VLA ~98%, SimVLA 98.6%, WeaveVLA 98.3% (Nov 2026).
  Some reach this without any robot pretraining.
- **Brittleness:** on LIBERO-PRO, OpenVLA and π0 drop to 0% when objects move slightly. On LIBERO-Plus,
  camera or initial-pose changes take models from ~95% to under 30% (OpenVLA-OFT 69.6%, π0.5 85.7% overall).
- **Comparisons are often confounded:** different data and schedules come with each architecture change.
- **SmolVLA on LIBERO varies by harness:**
  - paper: 87.3% (0.45B) and 88.75% (2.25B), Meta-World 57.3% and 68.2%;
  - third-party re-runs: 60.0% (GeoBridge-VLA: Spatial 68.8, Object 65.6, Goal 72.8, Long 32.8) and 82.75%
    (SmolVLA-MoE).

## Low-compute work

- **Small models:** SmolVLA (0.45B), VLA-Adapter (0.5B, ~8 GPU-hours on one consumer GPU, 24.7 GB VRAM at
  batch 8), Octo-Small (27M).
- **CPU inference:** SmolVLA runs on a CPU. One forum report on a laptop Ryzen (7735HS) says it works, with
  visible pauses while each chunk is computed. A profiling paper on a Ryzen 9 7940HS found matrix
  multiplications take 66% of the time. Arm has an ExecuTorch / XNNPACK export guide. I found no published
  ms-per-chunk CPU figure.
- **Edge:** Lite VLA does LoRA on SmolVLM, 4-bit quantisation, llama.cpp on a Raspberry Pi 4; a fully
  quantised variant took ~1.5 min per inference. LiteVLA-Edge runs at 6.6 Hz on a Jetson Orin.
- **LoRA plus quantisation** fine-tunes a 3.1B VLA on an 8 GB consumer GPU. QuantVLA is post-training
  quantisation: -70% memory, 1.22x speed.
- **No CPU-only fine-tuning pipeline was found;** the cheap recipes all assume one GPU.

## Open problems (from the late-2026 life-cycle survey)

- Robustness to small scene changes (above).
- Memory beyond a few minutes.
- World models inside VLAs.
- Data-mixture design.
- Learning from deployment.
- Whole-body humanoid data.
- Latency and edge deployment.
- Unifying manipulation and navigation.
- Simulation evaluation that predicts real-world results.
- Common reporting standards.

## What this means for this project (laptop: Ryzen 7 7730U, 16 threads, 37 GB RAM, no CUDA; RunPod credit)

- **Inference of a small VLA on the CPU and simulation evaluation:** feasible; the simulator can wait for the
  model.
- **Fine-tuning a 0.45-7B VLA:** needs a GPU. Use RunPod.
- **A small VLA built here:** feasible on the CPU. A frozen small VLM computes features once (cached), and a
  small flow-matching action head trains on them.
- **Plan:** see the README. Start by evaluating SmolVLA on LIBERO on the CPU (reproduce, then probe
  robustness), then build a small VLA on the same tasks, then GPU fine-tuning.

## Sources

- Surveys:
  - [Life-cycle VLA survey, arXiv 2611.18372](https://arxiv.org/html/2611.18372)
  - [Efficient VLA survey, arXiv 2510.24795](https://arxiv.org/html/2510.24795)
  - [awesome-vision-language-action](https://github.com/ai4s-research/awesome-vision-language-action)
- Overviews:
  - [Voxel51 comparison](https://voxel51.com/blog/vla-models-compared)
  - [open-weight VLA list](https://presenc.ai/research/best-open-weight-robotics-vla-models-2026)
  - [MarkTechPost](https://www.marktechpost.com/2026/04/28/top-10-physical-ai-models-powering-real-world-robots-in-2026/)
- SmolVLA:
  - [blog](https://huggingface.co/blog/smolvla)
  - [paper](https://arxiv.org/abs/2506.01844)
  - [Arm ExecuTorch guide](https://learn.arm.com/learning-paths/laptops-and-desktops/smolvla-executorch-conversion/1-context/)
  - [LearnOpenCV](https://learnopencv.com/smolvla-lerobot-vision-language-action-model/)
  - [LeRobot paper](https://arxiv.org/pdf/2602.22818)
- SmolVLA re-runs:
  - [GeoBridge-VLA](https://arxiv.org/pdf/2610.05026)
  - [SmolVLA-MoE](https://arxiv.org/pdf/2610.30732)
- Speed: [How Fast Can I Run My VLA?](https://arxiv.org/html/2602.18397)
- LIBERO saturation:
  - [Bifrost](https://www.bifrost.ai/blog/is-libero-saturated/)
  - [LIBERO vs LIBERO-Plus](https://agentspulse.github.io/tutorials/libero-benchmark-results/)
- Small models: [VLA-Adapter](https://arxiv.org/abs/2509.09372v2), [Octo](https://octo-models.github.io)
- RL fine-tuning:
  - [SimpleVLA-RL](https://iclr.cc/virtual/2026/poster/10009314)
  - [What Can RL Bring to VLA Generalization?](https://arxiv.org/html/2505.19789v4)
- Edge and low compute:
  - [Lite VLA](https://arxiv.org/html/2511.05642v1)
  - [LiteVLA-Edge](https://arxiv.org/html/2603.03380)
  - [LoRA on 8 GB GPUs](https://arxiv.org/html/2512.11921v1)
  - [QuantVLA](https://arxiv.org/abs/2602.20309v2)
- World-action models:
  - [DreamZero](https://arxiv.org/abs/2602.15922)
  - [NVIDIA blog](https://developer.nvidia.com/blog/pretrained-to-imagine-fine-tuned-to-act-the-rise-of-world-action-models/)
  - [robustness study](https://arxiv.org/html/2603.22078)
