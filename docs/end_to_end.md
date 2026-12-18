# The small VLA trained end to end (Stage 2d)

Stage 2 trained only the action head, on frozen ResNet-18 features, and reached 56% average success over the
four LIBERO suites. Its own summary said the next step needs a trainable encoder, so a GPU. This stage does that
on a GTX 1070, and the average goes to 83.5-91.5%.

![results](../media/e2e_results.png)

- [1. Hardware and setup](#1-hardware-and-setup)
- [2. Method](#2-method)
- [3. Runs](#3-runs)
- [4. What the runs show](#4-what-the-runs-show)
- [5. New layouts](#5-new-layouts)
- [6. Robustness probes](#6-robustness-probes)
- [7. Videos](#7-videos)
- [8. Caveats](#8-caveats)
- [9. Reproduce](#9-reproduce)

## 1. Hardware and setup

| | laptop (everything before) | desktop (this stage) |
|---|---|---|
| CPU | Ryzen 7 7730U, 8 cores / 16 threads | i7-7700, 4 cores / 8 threads |
| GPU | none | GTX 1070, 8 GB, Pascal (sm_61): no tensor cores, no useful fp16 or bf16, so everything runs in fp32 |
| RAM | 37 GB | 30 GB |
| used for | simulation and evaluation (LeRobot, LIBERO) | training |

- **Link.** The two machines are joined by one Ethernet cable (192.168.50.1 and .2, gigabit, 115 MB/s measured)
  and used over SSH with a key. The first copy of the 9 GB of features went over Wi-Fi at 2 MB/s and would have
  taken over an hour; over the cable it took 79 s.
- **PyTorch.** The desktop's environment has torch 2.14.1+cu126 on Python 3.14. Its `get_arch_list()` has no
  `sm_61`, only `sm_60`, which looked like a problem. Elementwise ops, softmax, layer norm, convolutions and a
  full ResNet-18 forward and backward all run correctly on the 1070, so it is fine for this model. A custom CUDA
  extension might not be. A ResNet-18 forward over 32 images at 224 px takes 27 ms (about 1,200 images/s).
- **Simulation stays on the laptop.** LeRobot, robosuite and LIBERO are installed there (Python 3.12). The
  desktop only trains; checkpoints are copied back and evaluated on the laptop. The desktop's 4 cores would
  probably also make a slower simulator (not measured).
- **An incident worth knowing about.** An automatic package update upgraded the NVIDIA user-space libraries
  (580.159 to 580.196) while the loaded kernel module stayed at 580.159. CUDA then failed with `Error 804:
  forward compatibility was attempted on non supported HW` and `nvidia-smi` with `Driver/library version
  mismatch`, in the middle of a queue of runs. A reboot fixed it. NVIDIA's 580 branch is the last that
  supports Pascal cards, so the driver should not be moved past it.

## 2. Method

The model is the one of [small_vla.md](small_vla.md): 6.2M parameters, a 2-layer encoder over 34 observation
tokens (2 cameras x 4 x 4 grid, state, instruction) and a 4-layer decoder over 10 noisy action tokens, trained by
flow matching. What changes is where the image tokens come from.

| | Stage 2 (`train.py`) | Stage 2d (`train_e2e.py`) |
|---|---|---|
| image encoder | ImageNet ResNet-18, frozen, features cached | the same ResNet-18, trained with the head (11.2M parameters) |
| input resolution | 128 or 224 px | 128 px |
| augmentation | two cached random-crop copies per image (at most) | a new random crop of every image at every step |
| data on disk | 9 GB (128 px) or 27 GB (224 px) of fp16 features per copy | 26.9 GB of uint8 frames (`data/frames128.npy`) |

**Frames.** `scripts/prep_frames.py` decodes the 74 LeRobot LIBERO videos once (256 px), shrinks them to 128 px
with antialiased bilinear resampling on the GPU, and writes `data/frames128.npy`: uint8, shape (273,465, 2, 128,
128, 3), in dataset row order. It took 7.7 min. 128 px rather than 224 px because 224 px frames would be 82 GB.

**Crops** (`e2e.py`). A square crop of side 0.9 x 128 px, at a random position for each image, is resampled
back to 128 px with `roi_align` (bilinear, on the GPU). Evaluation uses the centre crop. Simulator frames (256
px) are first reduced to 128 px in the same way as the stored frames (`e2e.prep_sim`), so training and evaluation
see the same resampling.

**Training** (`train_e2e.py`).
- AdamW, learning rate 3e-4 for the head, warm-up over 1,000 steps, cosine decay, batch 128, gradient clipping
  at 1.0, as `train.py`. The encoder's rate is a multiple of the head's: `--enc-lr 0.3` or `1.0` below, and `0`
  freezes it.
- BatchNorm layers keep their ImageNet statistics (`e2e.freeze_bn`): batches of consecutive robot frames make
  poor batch statistics. The affine parameters still train.
- Two background threads read random rows from the memmap and pin them, so the GPU is not waiting for the disk.
- The training / validation episode split is the same as `train.py`'s (same seed): 259,508 training rows and
  13,957 validation rows.

**Speed.** About 3 steps per second at batch 128, so 7,000 steps take about 40 min. For scale: the Stage 2
cached-feature run on 224 px features took 4.4 h for 7,000 steps on the laptop CPU. That is a different workload
(frozen encoder, larger images, CPU), so the ratio is not a like-for-like speed-up; head-only training on the same
128 px features, which is like-for-like, was about 16x faster on the 1070 (500 steps in 0.5 min against 7.9 min).

**Evaluation** is unchanged (`eval_small.py`, LeRobot's LIBERO environments, 10 tasks x 5 episodes per suite on
layouts 0-4) except that a checkpoint carrying an `encoder` entry loads those weights and uses `e2e.prep_sim`.
`studio.py` does the same.

## 3. Runs

All runs: 128 px frames, flow matching with the same head, one seed unless stated, evaluated on layouts 0-4 of each
suite (50 episodes per suite, 200 for the average). "lr" is the encoder's learning rate as a multiple of the head's.

| run | steps | lr | crop | other | train min | val loss | Object | Goal | Spatial | Long | average |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `e2e_128` | 7k | 0.3 | 0.9 | | 39.3 | 0.352 | 44 | 41 | | | |
| `e2e_s1` | 7k | 0.3 | 0.9 | seed 1 | 39.6 | 0.366 | 44 | 44 | | | |
| `e2e_frozen` | 7k | 0 | 0.9 | encoder frozen | 18.8 | 0.355 | 20 | 41 | | | |
| `e2e_nocrop` | 7k | 0.3 | none | | 57.4 | 0.369 | 39 | 45 | | | |
| `e2e_crop80` | 7k | 0.3 | 0.8 | | 39.7 | 0.349 | 42 | 42 | | | |
| `e2e_enclr1` | 7k | 1.0 | 0.9 | | 39.6 | 0.350 | 48 | 43 | 45 | 36 | 172/200 = 86.0% |
| `e2e_enclr1_s1` | 7k | 1.0 | 0.9 | seed 1 | 39.4 | 0.368 | 44 | 46 | 44 | 33 | 167/200 = 83.5% |
| `e2e_aug` | 7k | 1.0 | 0.9 | light + noise aug. | 39.1 | 0.350 | 45 | 38 | 44 | 32 | 159/200 = 79.5% |
| `e2e_20k` | 20k | 0.3 | 0.9 | | 113.2 | 0.399 | 45 | 48 | 46 | 40 | 179/200 = 89.5% |
| `e2e_enclr1_12k` | 12k | 1.0 | 0.9 | | 67.7 | 0.362 | 49 | 49 | 45 | 40 | **183/200 = 91.5%** |
| `e2e_12k_s1` | 12k | 1.0 | 0.9 | seed 1 | 66.7 | 0.380 | 48 | 47 | 42 | 42 | 179/200 = 89.5% |
| `e2e_12k_s2` | 12k | 1.0 | 0.9 | seed 2 | 67.5 | 0.373 | 47 | 45 | 43 | 43 | 178/200 = 89.0% |
| `e2e_12k_crop70` | 12k | 1.0 | 0.7 | | 67.4 | 0.339 | 48 | 45 | 40 | 38 | 171/200 = 85.5% |
| `e2e_20k_x1` | 20k | 1.0 | 0.9 | | 112.2 | 0.401 | 45 | 46 | 41 | 46 | 178/200 = 89.0% |
| `e2e_scratch_12k` | 12k | 1.0 | 0.9 | random-init encoder | 67.3 | 0.349 | 34 | 43 | 36 | 36 | 149/200 = 74.5% |
| `e2e_r34_12k` | 12k | 1.0 | 0.9 | ResNet-34 | 101.7 | 0.353 | 44 | 47 | 47 | 42 | 180/200 = 90.0% |
| `e2e_224a_12k` | 12k | 1.0 | 0.9 | agentview at 224 px | 119.4 | 0.365 | 48 | 47 | 47 | 41 | 183/200 = 91.5% |

Cells are successes out of 50. A blank cell was not evaluated: the first five runs are single-factor
tests that were run on Object and Goal only. The 95% interval of a four-suite average is about +-4.5 points
(`e2e_enclr1_12k`: 87-95%). `e2e_nocrop` took 57 min, longer than the others; the cause was not investigated.
"light + noise aug." is `--photo-aug`: per image a brightness gain log-uniform in [0.4, 2.5] and pixel noise with
std uniform in [0, 0.1].

For reference, the Stage 2 model (`v3_224aug`, frozen 224 px features, two cached crop copies) scored 56% average,
and SmolVLA 64% in the reduced CPU evaluation of Stage 1b (3 episodes per task).

## 4. What the runs show

- **Training the encoder is what matters.** With the encoder frozen and everything else the same
  (`e2e_frozen`), Object is 20/50 = 40%, against 39-49 out of 50 (78-98%) in every run that trains it. This
  is close to the 32% of the Stage 2 frozen 128 px run, so the frozen result is not a bug in the new pipeline.
  Goal is 82% frozen and 76-98% trained, so the effect is mostly on Object, where the model must find a named
  object among clutter. A frozen ImageNet grid at 128 px (one cell covers about a quarter of the table) does not
  carry that.
- **Seed to seed, about 2.5 points** of four-suite average (86.0% and 83.5% for the same 7k config, which is
  also the seed's effect on the validation split). On Object and Goal alone, two seeds of the main 7k run gave
  44/50 and 44/50 on Object and 41/50 and 44/50 on Goal. Only one repeat exists per config, so this is a rough
  guide to the noise, not a measurement of it. Differences of about 5 points between single runs should not be
  read.
- **Longer training helps a little.** Three seeds of 12k steps at x1 score 91.5%, 89.5% and 89.0% (mean 90.0%),
  against 86.0% and 83.5% for two 7k runs at x1; 20k steps at x0.3 scores 89.5%. The 12k seeds span 2.5 points, as
  the 7k pair did. 91.5% is the best of three, so 89-91.5% is the fair statement for this config. The gap to 7k
  is above the seed spread but inside the intervals.
- **ImageNet pre-training matters.** The same ResNet-18 with random initial weights (`e2e_scratch_12k`) scores
  74.5%, 16 points below the pretrained run with identical settings (91.5%, and 89.0-89.5% for its other two
  seeds), most of it on Object (34/50 against 47-49). Training the encoder is what lifts the score over the frozen
  one (section above), but it starts from good features: it does not learn them from 50 demonstrations per task
  alone.
- **More steps, a bigger encoder and a higher resolution add nothing.** 20k steps at x1 scores 89.0%, ResNet-34
  (12k) 90.0%, and the agentview at 224 px with the wrist at 128 px 91.5%: all inside the 89.0-91.5% spread of
  the three ResNet-18 seeds at 12k. The recipe has levelled off near 90% on layouts 0-4.
- **Narrower crop: no gain.** At 12k steps a crop of 0.7 scores 85.5% (171/200), below the three 0.9 seeds
  (89.0-91.5%), with Spatial and Long lowest (40 and 38). One run, so it is at most a hint that 0.7 is worse; it
  is clearly not better, and with 0.8 (section above) the crop size is not a lever.
- **Encoder learning rate.** On Object and Goal, the only suites run for both, x1 gave 48 + 43 and 44 + 46 (two
  seeds) and x0.3 gave 44 + 41 and 44 + 44 out of 100: no clear difference.
- **Crops.** Without a crop, Object is 78% (39/50), with it 88% (44/50); Goal is 90% without and 82-88% with. A
  crop of 0.8 is no better than 0.9 (84% on both Object and Goal). The data does not separate these.
- **Light and noise augmentation did not help** (`e2e_aug`: 79.5%, the lowest of the four-suite runs, with Goal
  at 38/50). It did not help the probes either (section 6). With one seed each, part of that gap may be noise.
- **Validation loss does not predict success.** `e2e_20k` has the worst validation loss (0.399) and the second
  best average; the frozen run has a validation loss close to the trained ones (0.355) and less than half
  their Object success. The same was seen with the no-language ablation in Stage 2c.

## 5. New layouts

Every number above is on layouts 0-4 of each task, and the README already flags that as a risk (LeRobot ties
parallel environment i to LIBERO's initial state i). `e2e_20k` was therefore run on 20 further layouts per task
(`--layout-block 1` to `4`, layouts 5-24), 200 episodes per suite:

| suite | layouts 0-4 | layouts 5-24 | 95% CI of the latter |
|---|---|---|---|
| Object | 45/50 = 90% | 185/200 = 92% | 88-95 |
| Goal | 48/50 = 96% | 186/200 = 93% | 89-96 |
| Spatial | 46/50 = 92% | 177/200 = 88% | 83-92 |
| Long | 40/50 = 80% | 157/200 = 78% | 72-84 |
| **all four** | **179/200 = 89.5%** | **705/800 = 88.1%** | **86-90** |

The result holds on layouts it was not scored on before. Only `e2e_20k` was run on these layouts.

**Overlap with training starts.** The demonstrations come from LIBERO's own initial states, so layouts 5-24 could
coincide with training starts. Checked by comparing the 128 px agentview first frame of each of the 1,693
demonstrations with simulator renders of layouts 0-24 of the same task (mean absolute pixel difference;
`scripts/e2e_runs/layout_render.py`, `layout_overlap.py`, output in `logs/e2e/layout_overlap.log`):

| | median distance to the nearest demo |
|---|---|
| a demo to its nearest *other* demo (reference) | 3.90 (10th percentile 2.32) |
| layouts 0-4 | 5.71 (smallest 3.98) |
| layouts 5-24 | 5.65 (smallest 3.47) |

No layout comes as close to a demo as the closest 10% of demo pairs do, and layouts 5-24 are no nearer the
training demos than layouts 0-4. So the evaluation layouts are not copies of training starts. This is an image
distance, not a comparison of simulator states, so it rules out near-identical starts but not small
object offsets.

**Not valid for Object.** On the Object suite the simulator renders a darker floor with a rotated texture, so
its frames are about 35 away from every demo (4-7 on the other three suites), whatever the layout. For Object the
check says nothing, and the table above is dominated by Goal, Spatial and Long. The policy copes with that
difference (Object is about 96%), but overlap for Object layouts 5-24 is unchecked.

## 6. Robustness probes

![probes](../media/e2e_probes.png)

The probes are those of Stage 1c (`probes.py`), applied to the 7k run with encoder lr x1 (`e2e_enclr1`) and to
`e2e_aug`, on Goal and Spatial, 100 episodes per cell. The control goes through the same physical-probe code
path with no change (light x1.0), as in Stage 1c.

| probe | Stage 2 model (`v3_224aug`) | `e2e_enclr1` | `e2e_aug` |
|---|---|---|---|
| control (physical path, no change) | 56% | **90%** | 78% |
| light, diffuse intensity x0.3 | 58% | 87% | 80% |
| camera moved sideways 20 cm | 30% | 69% | 70% |
| objects moved, +-6 cm in x and y | 25% | **48%** | 43% |
| pixel noise, std 0.1 | 30% | 88% | 86% |

- **Light and pixel noise stopped mattering**, even without augmentation: noise of 0.1 cost the frozen model 26
  points and costs this one 2. This suggests the fine-tuned encoder learned to ignore both on its own, which the
  light-and-noise augmentation then had nothing to add to.
- **A 20 cm camera shift** costs about 20 points (90% to 69%), against 26 before.
- **Moved objects are the weakness**: 48%, and the augmentation did not help (43%). Appearance augmentation cannot
  teach where objects can be. Closing this probably needs demonstrations from more layouts, or a policy that
  reads the scene better.
- `e2e_aug` is below `e2e_enclr1` even on the unchanged scene (78% against 90%), so its probe numbers should be
  read against its own control, not against `e2e_enclr1`'s.

**Does a higher resolution help with moved objects?** The hypothesis was that a 6 cm shift is only a few pixels
at 128 px. `e2e_224a_12k` gives the agentview 224 px (a 7 x 7 grid, 49 tokens; the wrist camera stays at 128 px,
16 tokens) and is compared with the 128 px run of the same length, `e2e_enclr1_12k`. Goal + Spatial, 100 episodes
per cell:

| | `e2e_enclr1` (7k) | `e2e_enclr1_12k` (128 px) | `e2e_224a_12k` (224 px) |
|---|---|---|---|
| control (unchanged scene) | 88 | 94 | 94 |
| objects moved, +-6 cm | 48 | 53 | 52 |
| camera moved sideways 20 cm | 69 | 65 | 73 |

No effect on moved objects (53 and 52 of 100); the camera probe is 8 points higher, within the noise of a single
run (the 95% interval of a count of 70 out of 100 is about +-9). So the resolution of the input is not what
limits the policy on moved objects. What is left is the data: 50 demonstrations per task, all from one layout
distribution, which does not teach a policy where an object can be. Collecting or generating demonstrations with
moved objects would be the next thing to try; no encoder change here does it.

The Stage 2 column is the Stage 1c table of the README: the same probes, levels, suites and 100 episodes per
cell. Its control (56%) was 9 points below its own unprobed run, which the README attributes to sampling noise
and a no-op step after reset; the same may apply to the new models' controls.

## 7. Videos

All clips are of `runs/e2e_enclr1_12k`, the best run, recorded with `eval_small.py --video`
(`scripts/e2e_runs/make_videos.sh`; the GIFs come from `scripts/make_figs.py e2e`). Each frame shows the agentview
camera on the left and the wrist camera on the right. The recordings are fresh evaluations, and they reproduced
the earlier ones exactly (49, 49, 45 and 40 successes on Object, Goal, Spatial and Long, identical per task), so
every clip is an episode of the 183/200 above. The full-length mp4s are in `media_full/rollouts/e2e12k/`, which is
not in the repo.

**Successes.**

![Spatial](../media/e2e_spatial.gif) ![Object](../media/e2e_object.gif)

![Long](../media/e2e_long.gif)

- **Spatial** ("pick up the black bowl next to the cookie box and place it on the plate"), **Object** ("pick up
  the orange juice and place it in the basket", which `v2_224` never solved, 0/5) and **Long** ("turn on the stove and put the moka pot on it": the burner turns red, then the pot is
  carried onto it). The model solved each of these tasks 5 times out of 5.

**A failure on the unperturbed scene.**

![failure, Long](../media/e2e_fail_long.gif)

- **Long, "put the black bowl in the bottom drawer of the cabinet and close it" (3/5 succeeded).** In this
  episode the arm picks up the bowl, carries it to the cabinet and sets it down in the open drawer. It never
  closes the drawer, and by the end of the 520 steps the arm is sweeping across in front of the cabinet. The first
  half of the task works; the second does not happen.

**Probes, the same task and layout with and without the change.** The model here is the 12k run. These are
single-suite recordings, so the figures differ from the 7k-run table in section 6 and are not directly comparable
to it.

![objects moved](../media/e2e_probe_objects.gif)

- **Objects moved by up to 6 cm** (Goal, 31/50 = 62% for this model). "Put the cream cheese in the bowl" succeeds
  5 out of 5 unperturbed and 0 out of 5 with objects moved. In the pair above, the arm that picks up the cream
  cheese box and carries it to the bowl (top) instead hovers over the bowl region (bottom); the box is still
  on the table in the last frame, and the episode runs to the step limit (290 recorded frames, against 118 for
  the unperturbed success).

![camera moved](../media/e2e_probe_camera.gif)

- **Camera moved sideways by 20 cm** (Spatial, 36/50 = 72% for this model; tasks 4 and 5 fall to 1/5 each). With
  the view shifted, the arm in the pair above still picks up the bowl and carries it to the plate, but sets it down
  across the plate's rim, partly overhanging, and the episode is scored a failure. This is an error in where to
  place, not in what to do.

**Language.**

![same scene, typed instruction](../media/e2e_instruction.gif)

- The scene is the Goal task "put the bowl on the stove". Typed instead: "turn on the stove" (`--instruction`;
  success is still judged on the original task, so all 5 episodes count as failures). In the burner-red pixel
  count of the last frame, the burner is on in all 5 episodes, and it is not on in any of the 5 episodes with the
  original instruction. The model follows the typed instruction, as the no-language ablation of Stage 2c suggested.
  That count is a rough colour threshold on the agentview image, checked by eye on two of the five clips.


## 8. Caveats

- **One seed per configuration, almost everywhere.** The only repeats are `e2e_s1` (against `e2e_128`),
  `e2e_enclr1_s1` (against `e2e_enclr1`) and the two extra 12k seeds. Differences of about 5 points between single runs are inside the noise
  of the evaluation and of training.
- **Layouts.** Layouts 0-4 for everything except section 5, and section 5 is `e2e_20k` only.
- **Layout overlap** was checked by image distance only (section 5), not by simulator state, and not at all for
  Object (its simulator frames differ from the dataset's).
- **128 px only.** The frozen-feature results that this is compared with include 224 px runs; the 128 px frozen run
  is the like-for-like control. 224 px end to end was not tried (82 GB of frames).
- **The SmolVLA figure is not like-for-like**: 3 episodes per task on layouts 0-2, from Stage 1b. The paper's 87.3%
  uses LIBERO's standard protocol.
- **No real-robot or other-benchmark evidence.** This is LIBERO in simulation only, and a model trained on LIBERO's
  own demonstrations.
- **Pascal and PyTorch.** The CUDA build has no `sm_61` kernels. Everything used worked; other ops might not.

## 9. Reproduce

On the training machine (GPU), with the repo and `data/feats` in place. `train_e2e.py` takes states, actions,
indices and text embeddings from `data/feats` (made by `scripts/cache_feats.py`); through `train.load` it also opens
`img_feats.npy` there without reading it, so that file has to exist:

```bash
# once: decode the videos to 128 px frames (26.9 GB, about 8 min on the 1070)
HF_HUB_OFFLINE=1 python scripts/prep_frames.py --out data/frames128.npy

# optional: the agentview at 224 px (41 GB, about 6 min), then train with --frames-agent data/frames224_agent.npy
HF_HUB_OFFLINE=1 python scripts/prep_frames.py --cam 0 --res 224 --out data/frames224_agent.npy

# train (about 40 min per 7k steps on a GTX 1070)
python train_e2e.py --enc-lr 1.0 --steps 12000 --out runs/e2e_enclr1_12k      # the best run
python train_e2e.py --enc-lr 0                 --out runs/e2e_frozen           # control: encoder frozen
python train_e2e.py --enc-lr 1.0 --photo-aug   --out runs/e2e_aug              # light + noise augmentation
```

`train_e2e.py` flags: `--enc-lr` (encoder learning rate as a multiple of `--lr`, 0 freezes it), `--crop-frac`
(0.9; 1 disables the crop), `--photo-aug`, `--steps`, `--bs`, `--seed`, `--device`, `--no-text`, `--arch`
(resnet18 or resnet34), `--no-pretrain` (random initial encoder), `--frames-agent` (agentview at its own resolution).
Studio (`studio.py`) does not load the 224 px or ResNet-34 checkpoints.

On the laptop, copy `runs/NAME` over and evaluate as before:

```bash
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python eval_small.py --run runs/e2e_enclr1_12k --suite libero_object
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python eval_small.py --run runs/e2e_enclr1_12k --suite libero_goal \
    --probe objects --level 0.06                       # a probe
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python eval_small.py --run runs/e2e_20k --suite libero_10 --layout-block 2
```

`studio.py` lists the run automatically.

The runs of this page were driven by the shell scripts in `scripts/e2e_runs/`: `queue*.sh` ran on the desktop (one
training after another in `tmux`), `overnight*.sh`, `driver3.sh`, `more_evals.sh`, `heldout.sh` on the laptop (fetch a
finished run and evaluate it), `make_videos.sh` for section 7. They have this machine's paths hard-coded.

Figures: `scripts/make_e2e_figs.py` (reads the result files in `logs/e2e/`). Files: `e2e.py` (encoder, crops,
simulator preprocessing), `train_e2e.py`, `scripts/prep_frames.py`. `train.py` also gained `--device cuda` for the
cached-feature model.

## 10. Self-collected episodes for moved objects (pilot)

Section 6 leaves moved objects as the weakness (about 50%), and the 224 px run showed it is not the resolution. The
data is the likely limit, but the dataset has no object poses or simulator states (videos, an 8-d state and actions
only), so the demonstrations cannot be retargeted to moved objects without the raw LIBERO files. The pilot instead
asks the policy to make the data: run `e2e_enclr1_12k` in scenes with every object moved by up to +-6 cm (the
objects probe), keep the successful episodes, and train on them with the original demonstrations.

**Collection.** `eval_small.py --record DIR` saves each successful episode as the 128 px frames the policy saw, the
state and the executed actions. `scripts/e2e_runs/pilot_collect.sh`: seed 5000 (the probe uses 1000), layout blocks
1 and 2 (layouts 5-14), 100 episodes per suite, 400 in all, 275 minutes on a loaded laptop.

| suite | successes of 100 |
|---|---|
| Object | 49 |
| Goal | 52 |
| Spatial | 44 |
| Long | 51 |
| all | 196 (49%) |

195 episodes were kept (one succeeded after a single step, because the shift left the task already satisfied; episodes
under 40 steps are dropped): 32,978 frames, mean length 168 steps against 162 for the demonstrations, with action
spread and gripper share within a few percent. Every one of the 40 tasks has at least one episode (smallest: Goal
task 6 and Spatial task 0, one each; about 5 per task on average).

On Object the simulator draws a darker floor with a rotated texture than the dataset's frames (about 35 mean pixel
difference against 4-7 on the other suites). The policy copes (Object is about 96%), but the new Object episodes
carry the simulator's look, not the dataset's.

**Retrain** (`e2e_rft1_12k`): the original data plus the 195 episodes (`scripts/build_rft_set.py`), the new rows
sampled three times as often (`--extra-from`, `--extra-weight 3`), 12k steps, encoder lr x1, otherwise as the best
run. Evaluated on layouts 0-4 with the probe's seed, so the new data (layouts 5-14, seed 5000) is not in the test.
Success criterion, set beforehand: at least 65 of 100 on the objects probe (baseline 52-53) with the clean total no
more than 3 below 183.

| | `e2e_enclr1_12k` | `e2e_rft1_12k` |
|---|---|---|
| objects moved 6 cm, Goal + Spatial (of 100) | 53 | **50** |
| clean, four suites (of 200) | 183 | 183 |
| camera moved 20 cm, Goal + Spatial (of 100) | 65 | 81 |

**Result: no gain on moved objects**, though the training data contained exactly that kind of shift. The pilot did
not clear its bar. The clean score is unchanged, so the added episodes did no harm. The camera probe is 16 points
higher (81 against 65); it was not what the pilot tested, there is one run, and the reason is unknown (a guess: the
new frames come from the simulator and add appearance variety). Treat it as a lead, not a finding.

The dose was small (about 5 episodes per task, 12% of the frames before the 3x weighting), so a larger collection
followed.

**Scaled collection.** The same procedure on layouts 25-49 (seeds 5000 and 6000), run on the laptop and on the desktop
(`scripts/e2e_runs/collect2.sh`, `collect_desktop.sh`; the desktop has its own copy of the simulator, whose first frames
match the laptop's to 0.73 px). Yield stayed near 50%. Together with the pilot: 523 + 544 + 267 + 195 = 1,529 episodes,
248,723 new frames, nearly as many as the original 273,465. The retrain reads them from a second frames file
(`train_e2e.py --frames-extra`, `--extra-from`; `build_rft_set.py --extra-only`), new rows at weight 1.

| | baseline 12k | pilot | scaled 12k | scaled 20k |
|---|---|---|---|---|
| objects moved 6 cm, Goal + Spatial (of 100) | 53 | 50 | **61** | 52 |
| clean, four suites (of 200) | 183 | 183 | 183 | 183 |
| camera moved 20 cm, Goal + Spatial (of 100) | 65 | 81 | 77 | 72 |

**Result: below the bar.** The 12k run reaches 61 on moved objects against the pre-set 65; the 20k run, trained on the
same data for longer, is back at 52. The two disagree by 9 points, which is about what one 100-episode evaluation can
move by (the Wilson interval at 55/100 is about +-10), so 61 is not clearly a gain over 53. Clean performance is
unchanged, so the data does no harm. Moved objects stay near 50-60% even with data of that very kind; adding more of
the policy's own successes is not the lever. The camera probe is 72-81 in all three retrains against 65, a consistent
but unplanned and unreplicated difference. Not tested: collecting under the other shifts, collecting from the
demonstrations themselves (needs the raw LIBERO files for retargeting), or a larger evaluation to separate 61 from 53.
