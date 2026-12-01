# The PR2L paper's Habitat ObjectNav setup and results

This document records what we confirmed by reading the original paper that our experiments follow. Until then, what this repository quoted as "the paper did this" rested on a summary note by a senior lab member, and parts of that note disagreed with the original. What follows contains only facts checked directly against the original (Section 4.2 of the main text, Appendices C and D).

> **Note (2026-12).** Sections 3 and 5 compare the paper with our "phase 3" experiment of August 2026. That code was removed from the repository in the 2026-12 cleanup and is kept in the tag `archive/pre-cleanup-2026-12`. The current reproduction in `pr2l/` follows the paper on every point listed in Section 3; see `IMPLEMENTATION.md`.

**Paper.** Chen, Mees, Kumar, Levine. *Vision-Language Models Provide Promptable Representations for Reinforcement Learning*. arXiv:2402.02651. A copy is kept at `docs/papers/PR2L_arxiv_2402.02651.pdf`.

**What PR2L is.** PR2L asks a frozen vision-language model (VLM) a question about the task, takes the representations the model forms while answering, and uses them as the input to a policy.

- A "representation" is the vector the model produces at each input position in each layer.
- The "policy" is a separate small neural network that takes those representations and chooses the next action.
- The VLM itself is never trained.

---

## 1. What counted as success, and how often it happened

The success criterion is Habitat's default HM3D ObjectNav setting. An episode succeeds **when the agent issues STOP itself within 0.1 m geodesic distance of a viewpoint of the goal object**. This is the same criterion we used in the phase 3 experiment.

Success rates on the 2,000 episodes of the Habitat ObjectNav validation scenes:

| Goal object (episodes) | PR2L (with CoT) | PR2L (without CoT) | VLM image encoder | VC-1 CLS (120 epochs) | VC-1 patch (120 epochs) |
|---|---|---|---|---|---|
| **All (2000)** | **41.9 %** | 27.8 % | 11.6 % | 8.9 % | 15.8 % |
| toilet (398) | 37.2 % | 22.9 % | 8.8 % | 2.0 % | 9.3 % |
| bed (433) | 45.0 % | 28.9 % | 12.9 % | 9.9 % | 19.2 % |
| sofa (376) | 48.1 % | 34.3 % | 11.7 % | 14.4 % | 19.4 % |
| chair (428) | 51.2 % | 40.9 % | 17.5 % | 15.0 % | 23.8 % |
| tv monitor (281) | 26.7 % | 10.3 % | 5.0 % | 3.2 % | 4.6 % |
| plant (84) | 23.8 % | 8.3 % | 9.1 % | 1.2 % | 9.5 % |

**CoT** (chain of thought) means that the VLM is asked to state its reasons as well as its judgement. The representations of that generated text are also passed to the policy.

- The question the paper actually uses is **"Would a [goal object] be found here? Why or why not?"**. The trailing "Why or why not?" is what makes it CoT.
- As the table shows, that one sentence separates 41.9 % from 27.8 %, a factor of 1.5.

The baselines show where PR2L's gain comes from:

- The **VLM image encoder** baseline uses only the vision part of the same VLM. It receives no question, so it does not know the goal object. It reaches only 11.6 %.
- **VC-1** is a general-purpose visual representation pretrained for robotics.
- The paper therefore argues that PR2L's gain comes from "representations conditioned on a question", not from "better visual features".

## 2. Reinforcement learning or imitation learning?

**The main experiment is imitation learning (behaviour cloning, BC).** Every number in the table above was obtained with BC. The paper states that it chose BC to stay comparable with earlier work.

Reinforcement learning was run only in **a separate, simplified setting** (Appendix D):

- the goal objects are reduced to three: toilet, bed and sofa;
- the scenes are reduced to 32;
- the policy has no history, so it acts only on the current observation and pose.

There PR2L reaches **60.4 %** and the VLM image encoder 35.2 %.

The data for this simplified RL setting were collected the same way as ours:

- The paper **generates demonstrations with Habitat's built-in shortest geodesic path follower**.
- It adds low-quality data by mixing in random actions. From a random point on the path (between 0 % and 90 % of the way), it takes a random action with probability between 0 % and 50 %.
- This is the same idea as the perturbed driving in our former `nav_baseline/collect.py`.
- In total: 2,364 trajectories and 107,518 observations.

## 3. Exactly how the representations are read out of the VLM

Most of this matched our phase 3 implementation, but **a few steps were missing or different**.

| Item | Paper | Our phase 3 (`encode.py`) |
|---|---|---|
| VLM | Prismatic, DINOv2+SigLIP vision + Llama-2-7B language, **224px** | same family but **384px** ← differs |
| Visual tokens | **256** (16×16), average-pooled with a 4×4 kernel to **16** | **729** (27×27), adaptively pooled to 16 ← differs |
| Layers used | **last two** | same |
| Combining two layers | concatenated per token, width 2048 | concatenated, width **8192** |
| **Dimension reduction** | **PCA, 4096 → 1024** | **none** ← differs |
| Text tokens | **every position** of the question and generated answer goes to the policy as is | pooled to 4 ← differs |
| Answer generation | sampling, temperature 0.4, 32–48 new tokens | greedy, 48 ← differs |

**Principal component analysis (PCA)** keeps only the directions along which the data actually spread and drops the rest, which shortens the vectors.

- The paper encodes one randomly chosen observation from each trajectory and finds the principal directions from those tokens.
- It then reduces every token from 4096 to 1024 dimensions along those directions.
- Our phase 3 skipped this step, so its token width was 8192, four times the paper's.
- With 1/47 of the paper's demonstrations and an input four times as wide, it was far more prone to overfitting.

**Policy architecture.** One frame produces a different number of tokens each time, so the paper summarises each frame into one fixed-length vector:

- A trained Transformer layer holds **one learned query token called "CLS"**. It attends to the frame's tokens and summarises them.
- The time axis is handled by an **LSTM** on top, a recurrent network that reads the sequence in order and carries the past in its hidden state.
- Our phase 3 summarised each frame the same way but handled time with a causally masked Transformer.
- The paper states that it uses the same policy architecture for every compared method so that architecture differences do not contaminate the results. So this difference by itself is not a problem.

## 4. Observation space and data size

**Observation space.** Appendix C.1 lists five items:

1. RGB image (480×640×3)
2. **Position** — the agent's two horizontal coordinates
3. **Compass** — the agent's heading angle
4. Previous action — a 4-dimensional one-hot
5. Goal object — one-hot

Section 4.2 says "only RGB, the previous action and the goal object are used; depth is dropped". The appendix list, however, **includes position and compass**.

- This is because the default Habitat ObjectNav configuration contains a GPS sensor and a compass sensor, and the paper says it follows those defaults.
- So the policy knows where it is and which way it faces. Only depth is removed.

**Action space.** Turn left/right by 30°, move forward a fixed distance, stop. The look-up and look-down actions are removed. Same as ours.

**Data size.**

- The paper starts from the Habitat-Web human demonstration dataset (77,000 trajectories, 12 million steps).
- It takes **one in ten per goal-object and scene combination: 7,550 trajectories, about 1.1 million steps**.
- There are 80 training scenes and 20 validation scenes, and **evaluation is in validation scenes never seen in training**.

**A measure of difficulty.** The paper describes the task as long-horizon: **80 steps** for the privileged shortest-path follower and over 150 steps for humans.

**Training details.**

- Learning rate 1e-4, batches of whole trajectories, about 40 epochs (about 40 million transitions).
- The loss upweights the steps where the action changes (inflection upweighting) and **weights the cross-entropy of stop and turn by 1.5**.
- No image augmentation or regularisation.
- The weighting in our phase 3 `train.py` matched this.

---

## 5. Differences from our phase 3 experiment

| Item | Paper | Our phase 3 |
|---|---|---|
| Demonstrations | 7,550 trajectories / 1.1 million steps | 160 trajectories / about 6,000 steps (per rule) |
| Demonstration source | humans (Habitat-Web) | shortest-path follower |
| Scenes | 80 for training, evaluation in 20 unseen | 8 routes, same routes for training and evaluation |
| Observations | RGB + position + compass + previous action + goal | RGB only |
| Token width | 2048 (after PCA) | 8192 (no PCA) |
| Success criterion | 0.1 m | 0.1 m (same) |
| Overall success | 41.9 % | — |

Phase 3 fixed the routes and trained and evaluated on the same routes. It therefore did not demand generalisation, but it had 1/47 of the paper's demonstrations.

Leaving position and compass out of the observations was deliberate.

- Phase 3 asked "can the VLM representation alone decide where to go?", and giving the agent its pose would have defeated that question.
- The cost is that its numbers cannot be compared directly with the paper's.

---

## 6. Where each fact comes from

| Fact | Source |
|---|---|
| Success-rate table | main text, Table 3 |
| Question wording and the CoT effect | main text, Section 4.2 |
| Imitation learning is the main experiment | main text Section 4.2; Appendix C.2, first paragraph |
| Observation and action spaces | Appendix C.1 |
| Success criterion is Habitat's default | Appendix C.1, first paragraph; also `success_distance: 0.1` and `distance_to: VIEW_POINTS` in the installed `habitat/config/habitat/task/objectnav.yaml` |
| Data subsampling, learning rate, loss weights | Appendix C.2, items 1, 2 and 6 |
| 4×4 pooling to 16 tokens | Appendix C.2, item 5 |
| PCA 4096 → 1024 | Appendix C.2, PR2L item 2 |
| Last two layers concatenated per token | Appendix C.2, PR2L item 3 |
| Sampling temperature 0.4 | Appendix C.2, PR2L item 4 |
| CLS-token Transformer summary | main text Section 3.1, Figure 2 |
| Simplified RL setting and 60.4 % | Appendix D.1, D.3, Figure 5 |
| 80 steps for the shortest-path follower | main text, Section 4.2 |
