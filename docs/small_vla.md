# A small VLA trained from scratch on a laptop CPU

Stage 2 of this repo: a vision-language-action policy with 6.2M trainable parameters, trained on LeRobot's
LIBERO demonstrations and evaluated in the LIBERO simulator. Everything ran on a Ryzen 7 7730U (16 threads,
no GPU). The best model reaches 56% average over the four LIBERO suites. SmolVLA (0.45B) reaches 64% under
the same CPU evaluation.

Code:
- `vla_small.py`: the model.
- `scripts/cache_feats.py`: frozen features.
- `train.py`: training.
- `eval_small.py`: simulator evaluation.
- `scripts/make_figs.py`: the figures here.

![with and without the instruction](../media/roll_language.gif)

*Each panel: the agentview camera on the left, the wrist camera on the right. Top: "put the bowl on the
stove", same model and layout as below. Bottom: the instruction blanked. Without it the policy performs a
different LIBERO-Goal task in the same scene: it puts the wine bottle on the rack.*

## 1. The idea

A VLA maps (camera images, robot state, a language instruction) to robot actions. The large ones (OpenVLA,
π0, SmolVLA) share three pieces:
1. A pretrained vision-language backbone.
2. An action head that outputs a chunk of future actions.
3. Fine-tuning on robot demonstrations.

This model keeps that structure and shrinks each piece to what a CPU can train:

| piece | large VLA (e.g. SmolVLA, π0) | here |
|---|---|---|
| vision | VLM image encoder, fine-tuned or frozen | ImageNet ResNet-18, frozen; 7 x 7 grid of 512-d features per camera at 224 px |
| language | the VLM's language model | all-MiniLM-L6-v2 sentence embedding, frozen, 384-d |
| fusion | VLM transformer layers | 2-layer transformer encoder, d = 256 |
| action head | flow-matching action expert (π0, SmolVLA) | 4-layer transformer decoder, flow matching, chunks of 10 actions |
| trainable parameters | 0.1-7B | 6.2M |

**Freezing both encoders is what makes the CPU feasible.**
- Their outputs are computed once for the 273k dataset frames x 2 cameras and stored on disk.
- Training then only runs the small transformer.
- The cost: the image features cannot adapt to the task, and image augmentation has to be baked into the
  stored features (section 4).

## 2. Structure

```mermaid
flowchart LR
    A["agentview image<br/>224 x 224"] --> R1["ResNet-18<br/>(frozen)"]
    W["wrist image<br/>224 x 224"] --> R2["ResNet-18<br/>(frozen)"]
    R1 --> G1["7 x 7 x 512 grid<br/>= 49 tokens"]
    R2 --> G2["49 tokens"]
    S["robot state (8)<br/>eef pos, axis-angle, gripper"] --> PS["linear"]
    L["instruction"] --> M["MiniLM<br/>(frozen)"] --> PT["linear"]
    G1 --> PI["linear 512 to 256<br/>+ position + type"]
    G2 --> PI
    PI --> E["transformer encoder<br/>2 layers, 100 tokens"]
    PS --> E
    PT --> E
    N["noisy action chunk x_tau<br/>10 x 7"] --> PA["linear + position<br/>+ time embedding of tau"]
    PA --> D["transformer decoder<br/>4 layers: self-attention over the<br/>10 action tokens, cross-attention<br/>to the 100 observation tokens"]
    E --> D
    D --> V["velocity v<br/>10 x 7"]
```

**Observation tokens.**
- Each camera's 7 x 7 grid becomes 49 tokens: a linear map 512 to 256, plus a learned embedding per camera
  and grid cell.
- The robot state and the instruction embedding are one token each.
- A learned type embedding marks each kind of token.
- The encoder (2 pre-norm layers, 8 heads, FFN 1024, dropout 0.1) runs once per decision.

**Action tokens.**
- The decoder sees the H = 10 actions of the chunk being generated, each a 7-d vector: end-effector delta
  position (3), delta rotation (3), gripper (+-1).
- Each token gets a position embedding and a sinusoidal embedding of the flow time tau.
- Self-attention runs among the action tokens, and cross-attention reaches the observation tokens.
- The output head maps each token to a 7-d velocity.

A single transformer over all 110 tokens (as π0 does) cost ~5x more per step on this CPU. The
encoder-decoder split lets the observation be encoded once while the action tokens are refined 10 times.

## 3. Theory: flow matching for action chunks

Demonstrations are multimodal: in the same scene a demonstrator may go left or right around an object.
Regressing the mean action averages the modes into a path that goes through the obstacle. Generative heads
(diffusion, flow matching) instead learn the whole distribution of action chunks given the observation, and
sample from it.

**Flow matching** (rectified flow, as in π0 and SmolVLA) learns a velocity field that carries Gaussian noise
to data along straight lines:

- Take a demonstration chunk A (10 x 7, normalised) and noise e ~ N(0, I).
- Interpolate: x_tau = (1 - tau) e + tau A, for tau in [0, 1].
- Along that line the velocity is constant: dx/dtau = A - e.
- Train the network to predict it: loss = || v_theta(x_tau, tau, obs) - (A - e) ||^2.

**Time sampling.** tau = 1 - 0.999 u, with u ~ Beta(1.5, 1). This puts more weight near tau = 0, the noisy
end, where predicting the direction is hardest (π0's choice).

**Sampling.** Start from x_0 = e ~ N(0, I) and integrate dx/dtau = v_theta with 10 Euler steps:
x <- x + v_theta(x, i/10, obs) / 10. Different noise draws give different samples from the learned
distribution; the observation (including the instruction) selects which distribution.

![flow matching](../media/flow.gif)

*One LIBERO-Goal scene (frame 0 of a demonstration) and the same 24 noise draws, under three instructions.
Left plot: the end-effector path implied by each sampled chunk (cumulative dx, dy actions). Right: the
gripper channel. At tau = 0 the chunks are noise and identical across instructions. As tau goes to 1 they
separate into one bundle per instruction: toward the drawer, the stove knob or the wine bottle. The gripper
settles at "open". The dashed line is the demonstration for the blue instruction. Model: v2_224.*

**Action chunking and receding horizon.**
- The policy predicts 10 actions (0.5 s at LIBERO's 20 Hz control), executes the first 5, then
  re-observes and predicts again.
- Chunks smooth the motion and reduce compounding errors.
- Re-planning every 5 steps keeps it reactive.

## 4. Training from scratch

**Data.** LeRobot's `lerobot/libero`:
- 1693 demonstrations of the 40 tasks of LIBERO-Spatial, -Object, -Goal and -10 (Long).
- 273,465 frames, with images at 256 x 256 from two cameras.
- 5% of episodes are held out for validation.

**Stored features** (`scripts/cache_feats.py`, done once):
- The AV1 videos are decoded with PyAV.
- Each frame is resized and ImageNet-normalised, then passed through the ResNet-18 trunk (no pooling, no
  classifier).
- The grid is stored as fp16 memmaps.
- The 40 instructions go through MiniLM: mean-pooled, then L2-normalised.

| features | grid | size | time on the CPU |
|---|---|---|---|
| 128 px | 4 x 4 | 9 GB | 61 min |
| 224 px | 7 x 7 | 27 GB | 141 min |
| 224 px, 2 random-crop copies (90% of the side, a new position per frame and copy) | 7 x 7 | +55 GB | 363 min |

**Normalisation.**
- States and the 6 motion actions: per-dimension mean and standard deviation.
- The gripper action stays at +-1.

**Chunks.** For each frame, the target is the next 10 actions of the same episode. Past the episode's end,
it is padded with its last action.

**Optimisation.**

| setting | value |
|---|---|
| optimiser | AdamW, lr 3e-4, weight decay 1e-4 |
| schedule | 1000-step linear warm-up, then cosine to 0 |
| batch | 128 random frames |
| steps | 7000 (224 px runs), about 3.5 passes over the data |
| gradient clipping | norm 1.0 |
| time per step | 2.1 s (features in the page cache), 2.35 s (crop copies, read from disk) |
| total | about 4.5 h per run |

![validation loss](../media/train_curves.png)

**Validation loss is a poor guide to success.**
- The 128 px run's loss stopped improving at step 5k while its training loss kept falling.
- The 224 px runs reach only slightly lower loss, but much higher success.
- The no-instruction run's loss is almost the same as the full model's, yet it fails LIBERO-Goal (section 6).
- So model choices were judged in the simulator.

## 5. Evaluation in the simulator

`eval_small.py` uses LeRobot's own LIBERO wrapper and observation processing, so images and state match the
dataset.

**Each decision.**
- The two 360 px renders are resized to 224 px (the crop-trained model first takes a centre crop of 90%).
- Both go through the same frozen ResNet-18.
- The model samples a chunk; 5 actions are executed.
- Five episodes run in parallel processes.
- An episode ends on success or at the suite's step limit: 280 for Object, 300 for Goal, 520 for Long.

**Layouts.** LeRobot ties parallel environment i to LIBERO's fixed initial state i (the object layout), and
the seed does not change it. `--layout-block b` evaluates layouts 5b to 5b+4.

## 6. Results

![Spatial](../media/roll_spatial.gif) ![Object](../media/roll_object.gif)

![Long](../media/roll_long.gif)

**Resolution and augmentation**, on LIBERO-Object:

| run | features | success | 95% CI |
|---|---|---|---|
| v1 | 128 px | 16/50 = 32% | 21-46 |
| v2_224 | 224 px | 53/100 = 53% | 43-63 |
| v3_224aug | 224 px + 2 crop copies | 61/100 = 61% | 51-70 |

- **128 px to 224 px: a real gain** (p = 0.03).
  - At 128 px one grid cell covers about a quarter of the table, and the arm often reached into the clutter
    without the named object.
- **Crop copies: no significant gain** over 100 layouts (p = 0.25).
  - They change which tasks succeed (e.g. orange juice up, cream cheese down) more than how many.

**All four suites** (v3_224aug):

| suite | small VLA | SmolVLA, same CPU evaluation (3 episodes per task) | Diffusion Policy (OpenVLA paper) |
|---|---|---|---|
| Spatial | 64% | 57% | 78.3 |
| Object | 61% | 73% | 92.5 |
| Goal | 66% | 80% | 68.3 |
| Long | 34% | 47% | 50.5 |
| average | 56% | 64% | 72.4 |

**The instruction is used.** With it blanked in training and evaluation, LIBERO-Goal falls from 66% to 10%
and LIBERO-Object from 66% to 30%. In Goal the scene is shared, so without the instruction the policy runs
one fixed behaviour (the GIF at the top).

**Failures.**

![failure, Object](../media/roll_fail_object.gif)

![failure, Long](../media/roll_fail_long.gif)

- **Object, cream cheese (top).** The arm dips among the objects, closes without the target and carries an
  empty gripper over the basket. It is the dominant 128 px failure, now less frequent.
- **Long, two objects into the basket (bottom).** The arm hovers over the cans, lifts one late and runs out
  of steps.
  - Long two-object tasks are the weakest: three of the ten never succeed.
  - The policy has no memory beyond the current frame, and a 10-step chunk covers only 0.5 s.

**Per-task numbers are noisy.** Re-running the same layouts with different sampling noise changes per-task
counts by up to 3 of 5 (orange juice: 5/5, then 2/5). Only suite-level differences of ~10+ points over
100 episodes are meaningful.

## 7. What it would take to do better

All of these need a GPU (see [gpu.md](gpu.md)):
- **Train the image encoder** (or fine-tune it) with fresh random crops every step, as Diffusion Policy does.
  Cached crops were a weak substitute.
- **Use a VLM backbone** (SmolVLM-class) instead of separate ImageNet and sentence encoders.
- **Add history** (several past frames) for the long tasks.
