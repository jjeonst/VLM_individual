# Plan for reproducing PR2L on Habitat ObjectNav

> This file is the authoritative plan. A copy with the same content exists at `~/.claude/plans/recursive-greeting-finch.md`, but that one was produced by a working tool, so changes go here.
>
> The model structure and detailed values settled during implementation are not kept in this plan. They accumulate separately in **`IMPLEMENTATION.md`**.
>
> - The plan records "what we decided to do and why".
> - The implementation document records "what actually went in".
>
> **Note (2026-12).** This plan dates from August 2026. Some paths it names belong to the repository layout of that time and were removed in the 2026-12 cleanup: `topovlm_data/`, `nav_baseline/`, `encoders/`, `configs/`. They are kept in the tag `archive/pre-cleanup-2026-12`. The code that implements this plan is now in `pr2l/`.

## Context

**What we want to do.** Reproduce, in this environment and as written, the **Habitat ObjectNav imitation-learning experiment** (main text, Table 3) of *Vision-Language Models Provide Promptable Representations for Reinforcement Learning*. The paper is by Chen, Mees, Kumar and Levine, [arXiv:2402.02651](https://arxiv.org/abs/2402.02651); a copy is at `docs/papers/PR2L_arxiv_2402.02651.pdf`.

**Why.** This repository had been citing PR2L, but the actual implementation had diverged from the paper in several places:

- text tokens were pooled to 4;
- PCA was applied in a different order;
- the time axis was a causally masked Transformer, not an LSTM;
- the vision backbone ran at 384 px, not 224 px.

Each choice was plausible. Taken together, they made it impossible either to compare with the paper's numbers or to locate the cause when the numbers differed.

This time we **follow what the paper states as written**. Where the paper is silent, we **find the value in the original source and record it with its evidence** before implementing it.

**What we get out of it.**

- One reproduction number directly comparable with the paper's Table 3 (41.9 % mean success over 2,000 validation episodes).
- A specification table in which every item is classified as "matches the paper / deliberate deviation / not stated in the paper (agreed with the user)".

---

## 1. Settled specification

### 1.1 What the paper states — followed as written

> **A caution when reading this table.** Appendix C.2 has two parts.
>
> - The first seven items apply to every condition ("we adopt many of the same design choices... but with a few critical differences").
> - The last five sit under `"For PR2L-specific design choices:"` and apply **only to the PR2L conditions**. They are marked **[PR2L conditions only]** in the table below.
>
> Missing this split makes PCA and the input width look like constants of the whole pipeline. That actually happened once (§1.4).

| Item | Value | Evidence |
|---|---|---|
| VLM | Prismatic, DINOv2+SigLIP vision + Llama-2-7B-pure language, **224 px** | Appendix C.2 PR2L 1 |
| Visual tokens | 256 (16×16) | Appendix C.2 PR2L 1 |
| VLM training | **none (fully frozen)** | main text 3.1 |
| Question | `"Would a {target} be found here? Why or why not?"` | main text 4.3 |
| No-CoT condition | the sentence above without `Why or why not?` | main text 4.3 |
| Decoding | sampling, **seed fixed just before decoding**, **temperature 0.4**, **32–48 new tokens** | Appendix C.2 PR2L 4 |
| Layers used | the last **2 layers** | Appendix C.2 PR2L 3 |
| Positions used | **every position** of visual + question + generated answer | main text 3.1, Appendix I Listing 2 |
| Visual pooling | 4×4 average pooling **after** the read-out → 16 tokens | Appendix C.2 general 5, comment in Listing 2 |
| Dimension reduction | **[PR2L conditions only]** PCA **4096 → 1024**, fitted on one randomly sampled frame per trajectory | Appendix C.2 **PR2L** 2 — "To reduce the size of VLM representations **for PR2L**" |
| Combining layers | **[PR2L conditions only]** the two layers **stacked** along the feature axis per token **→ 2048** | Appendix C.2 **PR2L** 3 |
| Policy input projection | `Linear(tf_embed_dim → 1024)`. **tf_embed_dim = 2048 in the PR2L conditions**, 2176 in the image-encoder condition | constructor argument in Listing 1 + Appendix C.2 PR2L 5. 2048 is not a constant written in the paper; it is derived from PR2L 3 |
| Per-frame summary | 1 encoder layer + 1 decoder layer, **one learned CLS query token**, d_model 1024 | main text 3.2, Figure 2 |
| Policy Transformer | **nhead 1**, dim_feedforward 1024, dropout 0.1, ReLU, batch_first | Appendix I Listing 1: `torch.nn.Transformer(1024, 1, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=1024, batch_first=True)` — the second positional argument is nhead. Dropout and activation are not passed, so PyTorch's defaults 0.1/ReLU apply |
| Input width of the control | the policy input projection is `Linear(tf_embed_dim → 1024)`, and **only this value changes between conditions** | Appendix I Listing 1 makes `tf_embed_dim` a constructor argument |
| Time axis | **2-layer LSTM** | main text 4.2 |
| Actions | 4-way (STOP / FORWARD / TURN_LEFT 30° / TURN_RIGHT 30°) | Appendix C.1 |
| Observations | RGB (480,640,3) + position (2) + compass (1) + previous-action one-hot (4) + goal one-hot (6). **No depth** | Appendix C.1 |
| Training | imitation learning (BC), learning rate **1e-4**, **batches of whole trajectories**, **40 epochs ≈ 40M transitions** | Appendix C.2 items 2, 3, 4 |
| Loss | cross-entropy + **inflection upweighting** + **stop and turn weighted 1.5×** | Appendix C.2 item 6 |
| Regularisation | **no image augmentation, no loss regularisation** | Appendix C.2 item 7 |
| Success criterion | Habitat default — the agent stops by itself within **0.1 m** geodesic distance of a goal viewpoint | Appendix C.1 |

### 1.2 Where the paper is silent — found in the original source and agreed with the user

| Item | Value adopted | Evidence |
|---|---|---|
| LSTM layers | **2** | VC-1 Appendix A.2 **states it directly** — "which is a **2-layer LSTM** for navigation and a 2-layer GRU for manipulation". PR2L main text 4.2 says "the same LSTM-based recurrent architecture used by that work [VC-1]", so this value is traced |
| LSTM hidden width | **2048** | **Matches VC-1's released code.** The paper never gives a width (neither `2048` nor any hidden size appears). But `cortexbench/habitat_vc/configs/experiments/objectnav_il.yaml` in `facebookresearch/eai-vc` says `STATE_ENCODER: {hidden_size: 2048, rnn_type: LSTM, num_recurrent_layers: 2}`. So layers, width and cell type all match what the authors actually used. About 59 M parameters |
| Non-visual observation embeddings | position → FC 32-d, compass → FC 32-d, goal one-hot → FC 32-d, previous action → 32-d | PIRLNav §3 |
| Optimiser | **AdamW, weight decay 1e-6** | VC-1 ([arXiv:2303.18240](https://arxiv.org/abs/2303.18240)) Appendix A.3 |
| Schedule | linear decay, **assuming a total length of 400M transitions** and stopping at 40M (→ the learning rate falls only about 10 %) | implements the sentence in PR2L Appendix C.2 item 4 as written |
| Batch size | **16,384 transitions** | derived from VC-1 Appendix A.3's "approximate total of 400 million steps, utilizing 25,000 updates and 512 parallel environments". Plain division gives 16,000, but 512 × 32 = 16,384 over 25,000 updates gives 409.6M, which fits "approximately 400 million" better. It also agrees with PR2L's "24k gradient steps ≈ 400M" |
| Checkpoint evaluated | **the final, epoch 40** | **Differs from VC-1.** VC-1 Appendix A.3 "evaluated checkpoints after every 10M steps and only reported metrics for the checkpoints with the **highest validation success rate**", i.e. it reports the best. PR2L does not say whether it inherited this convention. Reporting the best can only **raise** a number, so it does not explain why our success rate is higher. It is still a difference that must be stated when comparing |

> **Correction (2026-08-22).** This table once said "policy Transformer — nhead 8".
>
> - Rereading Listing 1 in Appendix I showed that **the head count is stated**: `torch.nn.Transformer(1024, 1, ...)`. The entry was therefore moved to §1.1 and the value changed to 1.
> - The head count does not change the parameter count of `nn.Transformer` (78,717,476 with 1 or with 8), so the correction cost nothing.
> - 8 remains available as `num_heads=8`, to be tried after the reproduction. With several heads, one could attend to the visual tokens and another to the generated sentence, which might help.

### 1.3 A typo in the paper's appendix

Appendix C.1 gives the goal-object one-hot size as **3**. But the main text and Table 3 use 6 kinds (toilet, bed, sofa, chair, TV, plant), and the 2,000 validation episodes span all 6. We take the 3 to be a value carried over from Appendix D's simplified setting (3 kinds) and use **6**.

### 1.4 Two reading mistakes made when this table was first written

Both were caught before anything ran, so they cost nothing. They are kept because they share one cause: **we read the paper only for the value we were looking for, and missed the other values in the same place and the scope those values apply to.**

**Mistake 1 — condition-specific values written down as pipeline constants.**

- The evidence column for PCA (4096→1024) and the input width (2048) said "PR2L 2" and "PR2L 5", yet the value column carried no condition marker.
- That created a problem that does not exist when we designed the control: "the image encoder is 2176 wide but the input is fixed at 2048, so how do we make it fit?"
- In fact PCA is PR2L-only, and the input width is a constructor argument of Listing 1.
- **The [PR2L conditions only] marker in the §1.1 table header is the remedy for this mistake.**

**Mistake 2 — not reading quoted code to the end.** When §1.2 listed nhead as "not stated in the paper", it gave this reason:

> ff keeps the 1:1 ratio the paper keeps in both Minecraft (512:512) and **Listing 1 (1024:1024)**

So we had read and quoted the 1st, 3rd, 4th and 5th arguments of `torch.nn.Transformer(1024, 1, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=1024, batch_first=True)` and **skipped only the 2nd (nhead)**. In its place we wrote our own justification: "the paper is silent, so we widen it to 8". We had invented a freedom that did not exist.

**Remedy.** Read the paper's code listings (Listings 1, 2, 3) **in full at once**, not when hunting for a value, and keep an item-by-item comparison table.

- The table for Listing 1 is in IMPLEMENTATION.md §3.1, and the one for Listing 3 (`argmax`) in §5.
- Listing 2 is for Minecraft (it concatenates layers) and differs from Habitat. Appendix C.2 PR2L 3 states that difference; we stack.

---

## 2. Data — Habitat-Web human demonstrations (same as the paper)

### 2.1 Source and confirmed facts

`objectnav_hm3d_hd` at [huggingface.co/datasets/axel81/pirlnav](https://huggingface.co/datasets/axel81/pirlnav) (ObjectNav-HD as distributed by PIRLNav). Licence CC BY-NC 4.0.

- 80 scene shards, **86.9 MB in total** (action sequences only, no RGB).
- One shard (`1S7LAXRdDqK`) checked directly:
  - 1,134 episodes; mean 151.3 steps, median 95, max 854;
  - 6 goal kinds;
  - `is_thda` all `null` (**pure human demonstrations, no synthetic augmentation**);
  - 276 AMT workers.
- This is the very data the paper used:
  - a mean of 151 steps matches the paper's "150+ steps for humans";
  - 77k × 151 ≈ 12M matches "77k trajectories (12M steps)".
- **All 80 scene assets are present locally**, confirmed by matching names (`scene_datasets/hm3d/train/`, navmesh and semantics included, 0 missing).
- **Re-rendering code already exists**: `topovlm_data/habitat_web_render.py`, `topovlm_data/habitat_web.py`, `configs/data/pr2l_habitat_web.yaml`. It currently points at MP3D paths, though, and must be switched to HM3D.

### 2.2 Subsample — 7,550 trajectories, as in the paper

We implement the sentence of Appendix C.2 item 1 as written.

> "we used a subset of the dataset, built by dividing the dataset by both target object and scene, then **sampling every tenth demo**. This would ensure that our training data still contained examples from every training scene + target object combination that existed."

Two things are settled here.

- The grouping unit is neither the scene nor the object alone but the **(scene, goal object) pair**.
- "Every tenth" is a **fixed stride**, not random sampling. There is no seed, and every run gives the same result.

(This item was once classified as "not stated in the paper", but the original states it. It belongs in §1.1, not §1.2.)

The paper gives the reason for splitting by combination first in the very next sentence. Taking a plain tenth of the whole set would leave some combinations with no example at all. The policy would then be asked to find, in that building, an object it never saw there in training. So **"zero lost combinations" is a condition that must pass, not a statistic to report**.

### 2.3 Storage — uncompressed, on `/data`

We measured the size per frame on a sample of 200 trajectories: **exactly 900 KB** (480×640×3 uint8, uncompressed). The RGB for 1.1 M steps is therefore **about 990 GB**.

| Output | Per frame | Total |
|---|---|---|
| RGB (step 1) | 900 KB | 990 GB |
| Embeddings — PR2L + CoT (about 76 tokens × 2048 × 4 B) | 622 KB | 684 GB |
| Embeddings — PR2L, no CoT | 622 KB | 684 GB |
| Embeddings — image encoder (16 tokens) | 131 KB | 144 GB |
| | | **about 2.5 TB** |

**Storage goes in `/data/topovlm/habitat/` (`data/habitat/` from the repository) and is not compressed.**

- It is the only large shared volume the compute nodes can see (68 TB free of 88 TB).
- It is faster than `/scratch` for sequential reads of large files ([[nfs-vs-scratch-io]]: 866 vs 552 MB/s).
- Lossy compression such as JPEG would change the VLM input itself, so we do not use it.

**RGB is an intermediate output.** It is deleted once all three encodings are done and verified.

- It is kept until then because each condition uses a different prompt, so embeddings cannot be shared. Without the RGB, the same scenes would have to be rendered three times.
- Peak usage is 2.5 TB, then 1.5 TB steady.

### 2.4 How rendering works

`reference_replay` holds only actions; its `agent_state` is `null`. Habitat's observations, actions and dynamics are deterministic (Appendix C.1). So starting from the episode's `start_position`/`start_rotation` and replaying the action sequence restores both the RGB and the poses exactly.

### 2.5 Data we do not use — with reasons

- **The local `sources/habitat_web_hf_metadata`** is MP3D THDA 70k.
  - A full scan found 56 scenes / 70,176 episodes, of which **10,091 are synthetic THDA**, and the goals span **28 kinds**.
  - That is not the paper's HM3D 6-kind setting.
  - Only one MP3D scene asset is present, and the rest need a separate consent procedure.
- **The existing `pr2l_hm3d_objectnav`** (6,000 trajectories / 333 k steps / 303 GB of RGB).
  - Its source is `hm3d_objectnav_shortest_path`, a shortest-path follower that knows the goal coordinates.
  - Episodes end after a mean of 55.5 steps, and the labels contain no exploration.
  - It cannot measure the same thing as the paper's Table 3.
  - For reference, it also has 961 trajectories (16 %) of length ≤1, and a path bug: `data/habitat/scene_datasets/` appears twice in the `scene_id` of the validation manifest.

### 2.6 General cautions

- **Position and compass.** The replay that renders the RGB also records the coordinates and heading at every step. The previous action follows directly from the action array. No separate step is needed.
- **The existing embeddings `embeddings/pr2l_hm3d_bc/` (5.5 GB) are not reused.** They differ in three ways:
  1. they have only 16 tokens, so no question or generated-text positions;
  2. their PCA stacked the layers first (8192→1024), whereas the paper reduces 4096→1024 and then stacks to 2048;
  3. they are in a topological-graph format with `frame_stride=4`, keeping one frame in four.

  The data itself also changes, since those came from a shortest-path follower.

---

## 3. Implementation order

Each step needs only the outputs of the steps before it, so we go in order and verify as we go.

0. **Get the data and choose the subsample** — `pr2l/subsample.py`. CPU only, no slurm. (The file must not be named `select.py`: that shadows the standard library's `select` module and breaks the `huggingface_hub` import.)
   - Download the 80 shards of `objectnav_hm3d_hd` (86.9 MB) to `/data/topovlm/habitat/sources/pirlnav_hf/objectnav_hm3d_hd/train/content/`.
   - **Check 1 — is the download the data the paper used?**
     - Totals within ±20 %: 77 k trajectories, 12 M steps, mean length 159.
     - Exact: 80 scenes, 6 goal kinds.
     - Stop if anything disagrees.
   - Select with a stride of 10 per (scene, object) combination, following §2.2.
   - **Check 2 — does the subsample match the paper?**
     - Within ±20 %: about 7,550 trajectories, about 1.1 M steps.
     - Exact: 80 scenes, 6 goal kinds, **zero lost combinations**.
     - If anything disagrees, stop without writing the selection file.
   - Output: `episode_selections/pr2l_habitat_web_hd/train_every_tenth.jsonl`
   - **Get the evaluation data at the same time.**
     - Locally there is only ObjectNav HM3D **v2** (`datasets/objectnav/hm3d/v2/`, 36 validation scenes).
     - The human demonstrations refer to v1 scenes, and the paper's "2,000 episodes in 20 validation scenes" is also v1.
     - `objectnav_hm3d_v1` must be downloaded separately to run step 5 under the paper's conditions.
1. **Replay rendering** — `topovlm_data/habitat_web_render.py`.
   - It produces RGB `(T,480,640,3)` uint8 and actions `(T,)` per trajectory, and **records `(x, y, yaw)` at every step in the same replay**.
   - It reuses `open_scene`/`reset_to`/`ACTION_NAME` from `nav_baseline/env.py`.
   - Check: the share of trajectories whose last position is within 0.1 m of a goal viewpoint (it should be high, since these are human demonstrations).
   - Run a small sample first to estimate the time for the whole 1.0 TB.
2. **VLM encoding** — adapt `encoders/prismatic.py` to 224 px and to return every token position.
   - Each frame gives `[16 + question tokens + 32–48, 4096] × 2 layers`.
   - Apply per-layer PCA (4096→1024), then stack → `[N, 2048]`.
   - The PCA is fitted first on one frame per trajectory, saved, and then held fixed.
   - Check: when the same frame is encoded with different goals, the visual tokens must be identical and the text tokens must differ.
3. **Policy** — implemented to the specification in 1.1 and 1.2.
   - `Linear(2048→1024)` → CLS Transformer → concatenate non-visual embeddings → 2-layer 2048 LSTM → 4-way.
   - A padding mask for the variable token count is required.
   - Check: about 16.8 M parameters in the Transformer and about 59 M in the LSTM.
4. **Training** — AdamW (lr 1e-4, wd 1e-6), linear decay scheduled on 400M, trajectory-level batches of 16,384 transitions (gradient accumulation), 40 epochs, inflection + stop/turn weighting of 1.5×.
5. **Evaluation** — closed-loop rollouts in unseen validation scenes. Success = the agent stops by itself within 0.1 m of a goal viewpoint.
   - Report by goal object, and **also report success by starting geodesic distance: 0–2 / 2–4 / 4–6 / 6+ m**. A single overall rate hides the collapse on distant episodes.
   - **Cache scene meshes on the executing node's `/scratch`.**
     - Evaluation opens and closes a scene for every episode, so meshes are loaded again and again.
     - That pattern is many small random reads, which NFS round-trip latency dominates. In the measurements in [[nfs-vs-scratch-io]], the scene cache took a load from 13.5 s to 0.1 s.
     - Conversely, sweeping whole large files such as RGB and embeddings is faster from `/data`, so those are not moved.
6. **Controls** — the two of the three Table 3 conditions that we reproduce.

   | Condition | Table 3 | Representation | Policy input width |
   |---|---|---|---|
   | PR2L + CoT | 41.9 % | visual 16 + question 21 + generated 32–48 | 2048 |
   | PR2L without CoT | 27.8 % | visual 16 + question (short) | 2048 |
   | VLM image encoder | 11.6 % | vision-backbone patches only, 16 after 4×4 pooling | **2176** |

   Three sentences of the paper settle the image-encoder condition.
   - **No PCA.** The PCA item of Appendix C.2 sits under "For PR2L-specific design choices", and its sentence begins `"To reduce the size of VLM representations for PR2L"`.
   - **4×4 average pooling is applied.** Appendix C.2 general 5 is a rule for "policies that receive visual observations as a sequence of tokens", which is exactly this condition.
   - **The input width is 2176.**
     - `dinosiglip-vit-so-224px` concatenates DINOv2 ViT-L (1024) and SigLIP SO400M (1152) (`embed_dim` in `dinosiglip_vit.py`) and has 256 patches.
     - This value goes into Listing 1's `tf_embed_dim`, and everything from d_model 1024 on is identical.
     - The layer stack (→2048) is PR2L-only item 3 and is not applied; there is only one layer.

   **The policy architecture is kept identical across all three.** This is the control condition stated in Appendix C.2 general 5. Only the width of the input projection changes with the condition, which is why Listing 1 makes `tf_embed_dim` an argument.

   **One thing the paper did not control is reported alongside the results.**
   - Appendix D observes that "in Habitat, longer visual-embedding sequences tend to perform better" and equalises the lengths in the simplified setting.
   - The main text's Table 3 does not equalise them: 16 tokens for the image encoder vs 70–85 for PR2L.
   - So 41.9 vs 11.6 mixes the prompting effect with a sequence-length effect.
   - 41.9 vs 27.8, by contrast, is relatively free of this confound, since both sides have question tokens.

---

## 4. Verification

- **Unit checks.**
  - The round-trip error of fitting and applying PCA.
  - Whether the CLS summary changes with and without the padding mask.
  - Whether the inflection weight lands only where the action changes.
- **Integration.** Run steps 1–5 end to end once on a small sample (2 scenes) and confirm that success is not zero.
- **Against the paper.** Finally, leave a table in the document that classifies every item of §1.1, §1.2 and §2 as "matches / deliberate deviation / not stated in the paper".

## 5. Known risks

- **The VLM encoding has to run three times.**
  - Controls 1 and 2 use different prompts, so they cannot share embeddings.
  - That means encoding 1.1 M frames twice (with and without CoT), plus one pass of the image encoder, which does no generation.
  - The paper used 16 A5000s.
- **Evaluation costs about as much as encoding the training data.**
  - Step 5 is closed-loop, so it **calls the VLM at every step**: 2,000 validation episodes × one call per step, and failed episodes run up to 500 steps.
  - With three conditions, evaluation alone needs about as much compute again as the training encoding.
  - This is why the paper says "data generation and evaluation were parallelised over 16 A5000s".
- **The two items above are reported after measuring the time per frame in the step 1 and 2 pilots.**
  - We do not reduce the number of validation episodes or conditions before those numbers exist.
  - Cutting early would only lose comparability with the paper, and the decision would be made without knowing how much it saves.
- **The paper does not give the embedding dtype.** float32 needs 1.5 TB and float16 0.77 TB, a factor of two. To be settled with the user before step 2 starts.
- **If the paper does not reproduce.** The six items of §1.2 (not stated in the paper) are the most likely causes. If the results disagree, vary these first, one at a time.

---

## 6. Remaining work (as of 2026-08-23)

### 6.0 The goal changed — feasibility of implementation, not reproduction

The user clarified the goal: **to determine whether the paper's model can be implemented as written**, not to reproduce the paper's numbers. New research will then proceed by changing it bit by bit.

This goal changes which conditions to run.

| Condition | Decision | Reason |
|---|---|---|
| **PR2L + CoT** | **run** | the paper's model itself |
| **Image encoder** | **run** | it needs a new code path (bypassing the LLM, width 2176, no PCA or stack), so it really proves the ability to implement. It is also cheap |
| PR2L without CoT | **on hold** | **zero lines of new code.** Only the string `build_prompt` picks differs; read-out, pooling, PCA, stack and policy all follow the same path. It proves nothing more about implementation |

On hold, not cancelled. Two reasons make it worth reviving.

- If future research changes the prompt, no-CoT is **the only marker for which the paper gives the right answer (27.8 %)**.
- A single number from the validation scenes cannot separate "the implementation is right and training is short" from "the implementation is subtly wrong". **The ordering CoT > no-CoT** is a stronger diagnostic than any absolute value.

### 6.1 Evaluation size: 500 validation episodes

The paper uses 2,000. The stage-A measurement gave 303 s per episode. That is 168 GPU-hours per condition for 2,000 episodes and 42 for 500. The gap we want to measure is 30 %p, and the standard error at 500 is 2.2 %p, which is enough to decide.

### 6.2 Order and status

| # | Task | Status | Size |
|---|---|---|---|
| 1 | CoT encoding (7,824 trajectories) | **running** (10330, 12 shards) | about 19 h / rtx3090 ×4 |
| 2 | Image-encoder encoding | **running** (10339, 6 shards) | 15 GPU-h, 22.5 frames/s measured |
| 3 | CoT training | waiting | 40 epochs, about 11 h |
| 4 | Image-encoder training | waiting | faster, only 16 tokens |
| 5 | Validation-scene evaluation ×2 conditions | waiting | 500 episodes, about 42 GPU-h per condition |
| 6 | **PCA figure** | **on hold** (§6.3) | rollouts done, encoding onward remains |

Item 5 runs with `--split val` and without `--max-scenes`. `--max-scenes` is for stage-A checks; in the validation run, diversity is the point.

### 6.3 PCA figure — design settled, execution on hold

**The rollouts must be redone.** They were first recorded as "28 trajectories / 2,304 frames, 28/28 reached", but a check found two errors.

1. **A file-name collision lost 3 trajectories.**
   - Names were `{object}_{episode_id}`, but episode_id restarts from 1 in every scene.
   - The manifest has 28 rows, but there are only 25 unique names and 25 npz files, and the real frame count is **2,063**, not 2,304.
   - `toilet_9` is listed with 500 steps, but its stored array has 27 steps: two different trajectories overwrote the same file.
   - The manifest kept all 28 rows, so everything looked normal from outside.
   - **Rerun with the scene key in the name.**
2. **Some trajectories did not take the shortest path.**
   - The ratio of `start_geodesic` to the distance actually walked is below 0.5 in 6 of 25: toilet_28 0.25, sofa_32 0.38, toilet_60 0.38, sofa_6 0.42.
   - Turns do not count as distance walked, so turns are not the cause. The follower seems to have headed for a different viewpoint from the instance its distance was measured to.
   - The figure's colour is "value under a near-optimal policy". If the trajectories are not near-optimal, the colour is false.
   - Either **record the distance to the goal the follower actually aimed at**, or drop trajectories with efficiency below 0.5.

A rerun costs 2–3 minutes. Widen the scene pool to fill 30, matching the paper's "thirty episode rollouts".

**What remains**: encode the same frames three times and draw the figures. All of it needs bf16-capable cards, and items 1 and 2 currently occupy all of them.

| Encoding | Used for | Cost |
|---|---|---|
| CoT prompt | top row of figure A | about 10 min |
| `"What room is this?"` | top row of figure B + **the room-name boxes in both figures** | about 10 min |
| image encoder | bottom row of both figures | about 2 min |

**Two figures.**

- A: the top row is our CoT condition. Does the condition we actually use separate by room?
- B: the top row is `"What room is this?"`, for a direct comparison with Figure 8.

**Method.** Appendix H.1 fixes it in words: "we then perform principal component analysis (PCA) on the **tokenwise average of all embeddings for each observation**, thereby projecting the embeddings to a 2D space with maximum variance."

- H.2 says "we conduct a **similar** analysis on the Habitat data", so the same applies.
- That is, it is **the mean over every token position**, not a position for us to choose.
- PR2L becomes 78 tokens × 2048 → 2048; the image encoder becomes 16 tokens × 2176 → 2176.
- A separate 2-D PCA is fitted for each panel (Figure 8's axes are labelled per panel).

**Colour — using the paper's definition as written turns the figure upside down**

The paper colours by "value under Habitat's built-in oracle shortest path follower". Its caption reads it as "in find toilet, high-value observations are classified as bathrooms". So **high value should mean near the goal**.

Yet computing the discounted return on the actual rollouts gives the opposite. We used the reward of Appendix D.1 (+10·SPL at stop, plus the decrease in geodesic distance at every move) and γ=0.99 from Appendix D.2.

| Colour definition (γ=0.99) | Correlation with remaining distance |
|---|---|
| the paper as written (shaping ×1) | Pearson **+0.685**, Spearman +0.786 |
| shaping ×0.1 | +0.112 |
| terminal reward only | +0.011 |

**The reasoning originally written in this section was wrong.**

- It said "with potential-based shaping, value is a monotonically decreasing function of the remaining distance".
- But potential-based shaping with Φ = −d gives `V_shaped = V_task + d`, which **grows with** distance.
- The shaping reward is dense, so the farther the start, the more of it is collected.

The third row matters too. Even with no shaping the correlation is zero.

- **Within a trajectory the relation is negative, but overlaying several trajectories cancels it out.** The far states of a short episode have higher value than the near states of a long one.
- Discounted return is relative to its episode, so its meaning collapses in this figure, which overlays ten episodes in one panel.
- Remaining geodesic distance means the same thing across episodes.

**Decision (user).** Draw **both colourings** on the same PCA coordinates: (a) remaining geodesic distance, and (b) the discounted return with γ=0.99, exactly as the paper defines it. The PCA is fitted only once, so the extra cost is almost nil. The figure can then show why the paper's definition contradicts its narrative.

**One difference from the paper remains.**

- Figure 8 comes from Appendix D's simplified setting, so its VLM is **InstructBLIP**. We use the Prismatic model of the main-text experiment.
- Reproducing it to the letter would mean downloading another model. That is **validating a different model**, which is outside the goal.
- Everything else matches the paper: the data (30 shortest-path rollouts), the 3 objects, the method (PCA after token averaging) and the boxes (room names).

### 6.4 To decide before starting

- Which cards to put training items 3 and 4 on. With only two conditions, all 4 cards cannot be used.
- How many cards to split evaluation item 5 over. It splits cleanly by episode.
