# GPUs for this project

Written 2026-11-28 to decide on hardware for later stages. The laptop has a Ryzen 7 7730U (16 threads),
37 GB RAM and no CUDA. Card figures are approximate, from vendor specifications and the model repositories'
stated requirements. None were benchmarked here. Speed ratios are rough training-throughput estimates.

## What limits this project

- **GPU memory decides which models can be fine-tuned. Speed only decides how long it takes.**
  - Rough memory for fine-tuning every weight with AdamW in mixed precision: ~16 bytes per parameter, plus
    activations.
  - So: 0.45B SmolVLA ~7 GB, 3B π0 ~50-70 GB, 7B OpenVLA ~110 GB and up.
  - LoRA and frozen encoders cut this by a large factor.
- **LIBERO and standard MuJoCo simulate on the CPU.** Once inference is fast, evaluation speed is set by the
  CPU's core count. Isaac Lab and MJX / MuJoCo Playground simulate on the GPU instead.
- **Laptop timings to compare against:**
  - SmolVLA inference: 10.6 s per 50-action chunk.
  - Full LIBERO evaluation (400 episodes): ~6-7 h.
  - Feature cache with ResNet-18: ~1 h at 128 px, ~2.5 h at 224 px.
  - Small-VLA training: 1-5 s per step.

## Cards

| card | memory | speed (vs 4090) | notes |
|---|---|---|---|
| GTX 1070 | 8 GB | ~0.05-0.1 | 2016, Pascal. No tensor cores; reduced precision is slow. Current PyTorch builds are dropping Pascal, so an older build may be needed. No Isaac Sim (needs RTX). |
| RTX 4090 | 24 GB | 1 | Tensor cores, bf16/fp8. Same class as a rented A100 for most single-GPU work. |
| RTX 5090 | 32 GB | ~1.3-1.5 | Blackwell; needs CUDA 12.8+ builds. |
| RTX 6000 Ada | 48 GB | ~1 | Workstation: a 4090 with twice the memory. |
| RTX PRO 6000 Blackwell | 96 GB | ~1.3-1.5 | Workstation. |
| A100 / H100 | 80 GB | H100 ~3-5 for bf16 | Data centre; what the papers use. Rent. |
| H200 / B200 | 141 / 192 GB | more again | Data centre, usually multi-GPU. Rent. |
| DGX Spark | 128 GB unified | below 4090 | Big memory, low bandwidth, ARM CPU. Holds large models but trains them slowly. |

## What each tier makes possible here

**GTX 1070.**
- Stage 2:
  - Feature caching takes minutes instead of hours.
  - The small VLA trains 10-30x faster.
  - The image encoder can be trained end to end with fresh random crops every step, which the CPU can only
    approximate with cached crop copies.
- Fast SmolVLA inference, so full 1b/1c evaluations are bounded by the desktop's CPU.
- SmolVLA fine-tuning only with the vision encoder frozen and small batches. It would be ~30-50x slower than
  an A100.
- No 3B+ models.

**Measured on a GTX 1070** (Stage 2d, [end_to_end.md](end_to_end.md)):
- Head-only training on the cached 128 px features: 500 steps in 0.5 min on the 1070, against 7.9 min for the
  laptop CPU's first 500 steps of the same run (about 16x).
- With the ResNet-18 trained end to end (128 px frames, batch 128, fp32) it runs at about 3 steps per second: 7k
  steps in 40 min. The cached 224 px feature run of Stage 2 took 4.4 h on the laptop for the same number of
  steps, a different workload (frozen encoder, larger images).
- Pascal works with torch 2.14.1+cu126 although its arch list has no `sm_61`. A ResNet-18 forward over 32 images
  at 224 px takes 27 ms.
- Not tried: the feature-caching speed-up listed above (`scripts/cache_feats.py` has no GPU path), SmolVLA
  inference and fine-tuning on the card.
- The machine's CPU (i7-7700, 4 cores) is slower than the laptop's, so simulation stays on the laptop.
- An automatic driver update broke CUDA until a reboot (user-space 580.196 against kernel module 580.159).

**RTX 4090 (24 GB).**
- Everything above, much faster.
- SmolVLA, every weight fine-tuned: fits, about a day at paper scale.
- π0 / π0.5 LoRA fine-tuning: fits; openpi lists ~22.5 GB and names the 4090.
- OpenVLA 7B: inference fits; LoRA fine-tuning only with quantisation, and tight.
- Small-scale RL fine-tuning of SmolVLA in simulation.
- Isaac Lab: thousands of parallel environments for RL. Locomotion and dexterous-hand training that took
  hours on CPU MuJoCo takes minutes.

**RTX 5090 (32 GB) / 48 GB cards.**
- π0 LoRA with headroom.
- OpenVLA 7B LoRA without quantisation becomes realistic.
- Bigger batches, longer action chunks, more parallel Isaac Lab environments.

**96 GB workstation card.**
- Every weight of π0 / π0.5 fine-tuned (openpi: ~70 GB).
- GR00T at full settings.
- Several experiments at once.

**Data-centre GPUs (rent).**
- Every weight of 7B models fine-tuned.
- Paper-scale RL fine-tuning of VLAs (SimpleVLA-RL uses 8 GPUs).

## Recommendation

- **Desktop:**
  - A 4090 or 5090 is the best value for this project's work: Stage 2 end to end, full SmolVLA evaluation and
    fine-tuning, π0.5 LoRA, Isaac Lab RL.
  - Pair it with a CPU of 16+ cores and 64 GB+ RAM, since LIBERO and MuJoCo simulation run on the CPU.
- **RunPod:** H100s for the occasional job over 32 GB.
- **Above 32 GB:** a 96 GB card pays off only if fine-tuning every weight of 3B models becomes routine.
- **Several consumer GPUs in one box:** suit independent experiments in parallel. Splitting one model across
  them is awkward without NVLink.
- **Using any desktop:**
  - Needs SSH access, plus its CPU core count and RAM.
  - Then a separate environment set up the same way as on the laptop.
