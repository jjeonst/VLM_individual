# PR2L on Habitat — implementation specification

This document records **what actually went into the code**. "What we decided to do and why" is in `PLAN.md` in the same folder. Settled values and measurements are added here as each step finishes.

The reproduction target is the Habitat ObjectNav imitation-learning experiment (main text, Table 3) of Chen, Mees, Kumar, Levine, *Vision-Language Models Provide Promptable Representations for Reinforcement Learning*, [arXiv:2402.02651](https://arxiv.org/abs/2402.02651). A copy is at `docs/papers/PR2L_arxiv_2402.02651.pdf`.

> **Note (2026-12).** File names in this document refer to the modules as they were when each section was written, without folder prefixes. Since the 2026-12 cleanup they live in `pr2l/`, `analysis/`, `checks/` and `tools/`; see the README of each folder. Paths such as `topovlm_data/` and `nav_baseline/` belong to the earlier layout kept in the tag `archive/pre-cleanup-2026-12`.

Each item is classified as one of three kinds.

- **[match]** The paper states the value and we followed it.
- **[deviation]** We did something different from the paper. The reason is given.
- **[unstated]** The paper gives no value, so we found it in the original source or agreed it with the user. The evidence is given.

---

## Step 0 — getting the data and choosing the subsample

Code: `subsample.py`. CPU only; no slurm needed. (Naming the file `select.py` shadows the standard library's `select` module and breaks the `huggingface_hub` import. The file was first created under that name and renamed after hitting the error.)

### 0.1 Source of the training data

**[match]** The paper uses demonstrations made by people controlling the agent. The first paragraph of Appendix C.2 says "Habitat-Web human demonstration dataset of 77k trajectories (12M steps)". The PIRLNav authors distribute this data as `objectnav_hm3d_hd` ("HD" = human demonstrations) at [huggingface.co/datasets/axel81/pirlnav](https://huggingface.co/datasets/axel81/pirlnav). The licence is CC BY-NC 4.0.

Downloaded to: `/data/topovlm/habitat/sources/pirlnav_hf/objectnav_hm3d_hd/train/content/` (80 scene files, 86.9 MB).

This data **contains no images**.

- Each demonstration is stored only as a starting pose and an action sequence.
- What the person saw is recovered only by replaying those actions in the simulator.
- Appendix C.1 states that Habitat's observations, actions and dynamics are deterministic, so the replay reproduces the original view exactly.
- That replay is step 1.

We checked that what we downloaded is the data the paper used:

| Item | Paper / original source | Measured | Difference |
|---|---|---|---|
| Trajectories | 77 k (PR2L Appendix C.2) | 76,394 | 0.8 % |
| Steps | 12 M (PR2L Appendix C.2) | 12,156,643 | 1.3 % |
| Mean trajectory length | 159 (VC-1 Appendix A.3) | 159.1 | — |
| Training scenes | 80 (PR2L Appendix C.1) | 80 | match |
| Goal objects | 6 kinds (PR2L main text 4.2) | 6 kinds | match |

It matches the paper's rounded values down to the decimal.

### 0.2 The subsampling rule

**[match]** We implemented the sentence of Appendix C.2 item 1 as written.

> "we used a subset of the dataset, built by dividing the dataset by both target object and scene, then sampling every tenth demo. This would ensure that our training data still contained examples from every training scene + target object combination that existed."

- The grouping unit is neither the scene nor the object alone but the **(scene, goal object) pair**.
- "Every tenth" is a **fixed stride**, not random sampling. There is no seed, and every run gives the same result.
- Within a group, the order is the order in the scene file.

The paper gives the reason for splitting by combination first in the very next sentence. Taking a plain tenth of the whole set would leave some combinations with no example at all. At evaluation the policy would then be asked to find, in that building, an object it never saw there in training.

So **"zero lost combinations" is a pass condition, not a statistic to report.** If it fails, the script stops without writing the selection file.

### 0.3 Subsample result

Output: `/data/topovlm/habitat/episode_selections/pr2l_habitat_web_hd/train_every_tenth.jsonl`

| Item | Paper | Measured | Verdict |
|---|---|---|---|
| Selected trajectories | about 7,550 | **7,824** | 3.6 % more |
| Selected steps | about 1.1 M | **1,236,438** | 12 % more |
| Scenes | 80 | 80 | match |
| Goal objects | 6 kinds | 6 kinds | match |
| (scene × object) combinations | 0 lost | **403/403, 0 lost** | pass |

Trajectories per goal: chair 1,503 · bed 1,477 · toilet 1,418 · tv_monitor 1,375 · sofa 1,246 · plant 805. There are no zero-length trajectories in either the source or the selection.

**The 274 extra trajectories are explained.** 76,394 ÷ 10 = 7,639. A fixed stride rounds up within each group, so the 403 groups add about 0.5 each, about +185. The sum comes to 7,824.

**Why the paper's 7,550 is smaller is unknown.**

- Back-calculating, the paper's subsample has a mean length of 1.1 M ÷ 7,550 = 145.7 steps, 8 % shorter than the overall mean of 159.
- A fixed stride does not change the mean length; ours is 158.0, almost the same as the whole.
- So the paper either kept fewer long trajectories somewhere or simply wrote a round number.

The paper says "approximately" and the difference is 3.6 %, so **we use the 7,824 that implements the paper's sentence as written**. Forcing 7,550 would require inventing a rule the paper does not have, which would take us further away.

Expected RGB size: 1,236,438 steps × 900 KB = **1,061 GB**.

### 0.4 Evaluation data

**[match]** The paper evaluates on 2,000 episodes in 20 validation scenes never seen in training (Appendix C.1, main text Table 3). We downloaded Habitat's official ObjectNav HM3D **v1** dataset to `/data/topovlm/habitat/datasets/objectnav/hm3d/v1/` (138 MB).

The episode counts of the downloaded validation set match the per-object sample counts of the paper's Table 3 **exactly, on all six rows**. It is the very episode set the paper evaluated on.

| Goal object | Paper Table 3 | Downloaded v1 val |
|---|---|---|
| bed | 433 | 433 |
| chair | 428 | 428 |
| toilet | 398 | 398 |
| sofa | 376 | 376 |
| tv_monitor | 281 | 281 |
| plant | 84 | 84 |
| **All** | **2000** | **2000** |

The validation scenes also number 20. The ObjectNav **v2** set already in the repository (36 validation scenes) is not used, because the human demonstrations refer to v1 scenes and the paper's evaluation setting is also v1.

### 0.5 Format of the demonstration files — three things that affect step 1

These were found by inspecting every demonstration file after choosing the subsample. All three change the design of the step 1 renderer, so they are recorded here.

**(1) Every episode starts and ends with STOP.**

- There are 152,788 STOPs in total, exactly 76,394 × 2, confirming two per episode.
- The first marks "no action yet"; the last is the real stop.
- **If the first one is not dropped, the policy learns to stop at step 0.**
- `_drop_leading_initial_stop` in the existing `topovlm_data/habitat_web_render.py` already did this, and this implementation does the same.

**(2) Poses are not recorded at every step.** Only 29.5 % of steps have `agent_state` filled in (sample of 5 scenes), and irregularly at that: 1,573 of 5,003 episodes have only the first step filled in.

The existing `HabitatSimReplayRenderer` cannot be used on this data.

- It **teleports** the agent to the recorded pose at every step and raises an exception when the value is missing.
- It seems to have been written for the MP3D release, which has full poses at every step.

So we replay by **starting from the initial pose and actually feeding the actions to the simulator**. Habitat's dynamics are deterministic (Appendix C.1), so the result is what the person saw. `make_sim` and `reset_to` in `nav_baseline/env.py` were closer to this approach and were reused.

**(3) The demonstrations contain look actions. [unstated → agreed with the user]**

Appendix C.1 says "the actions that change pitch are removed, leaving four", but it **does not say what was done with the look actions present in the demonstrations**. The actual distribution:

| Action | Steps | Share |
|---|---|---|
| MOVE_FORWARD | 7,549,277 | 62.10 % |
| TURN_RIGHT | 2,209,186 | 18.17 % |
| TURN_LEFT | 2,139,199 | 17.60 % |
| STOP | 152,788 | 1.26 % |
| LOOK_DOWN | 54,066 | 0.44 % |
| LOOK_UP | 52,127 | 0.43 % |

21,141 of the 76,394 episodes (27.7 %) contain a look action.

**Decision: drop only those steps and render everything at a level view.**

- In Habitat a look action changes only the camera angle; it leaves the agent's position and heading untouched.
- So dropping those steps **does not change the path the person walked at all**; only the camera's vertical angle at those moments changes.
- Training and deployment then both use a level view, so the observation distributions match.

We rejected two alternatives.

- **Move the camera only during replay.** That would reproduce exactly what the person saw, but the policy would train on frames from viewpoints it cannot produce when deployed.
- **Drop every episode that contains a look action.** That loses 27.7 % and would not match the paper's reported 77k and 7,550, so the paper evidently did not do it either.

### 0.6 Final size after the two edits

The result of applying the two edits above to the 7,824-trajectory subsample. These numbers set the size of the step 1 renders and the cost of the step 2 encoding.

| | Steps | Change |
|---|---|---|
| Source | 1,236,438 | |
| After dropping the leading STOP | 1,228,614 | −7,824 (exactly one per episode) |
| After dropping look actions | **1,219,318** | −9,296 |

Mean 155.8 steps, median 109, maximum 2,612. No zero-length trajectories. **RGB size is 1,219,318 × 900 KB = 1,047 GB.**

The median (109) is much smaller than the mean (155.8) because the length distribution of human demonstrations has a long right tail. Most episodes find the goal quickly, and a few that wander the house for a long time pull the mean up.

---

## Step 1 — replay rendering

Code: `render.py`. Check tool: `verify_replay.py`. slurm scripts are under `slurm/`.

### 1.1 What it produces

The demonstrations contain no images. They hold only a starting pose and an action sequence, so the view the person saw must be restored by feeding those actions back into the simulator.

- Appendix C.1 states that "all observations, actions and dynamics are deterministic", so this restoration is exact in principle.
- **But only when the simulator is set up exactly as in the paper.** Most of this section is about matching that setup.

Three things are stored per trajectory:

- RGB `(T,480,640,3)` uint8;
- actions `(T,)` int64;
- poses `(T,4)` float32 = (x, y, z, heading).

The observation is recorded **before the action is executed**, because the situation the policy faces is "look at the view and choose what to do". So there are as many frames as actions, and the last frame is the view on which the person chose to stop.

### 1.2 Simulator settings — read directly from the configuration file the paper cites

**[match]** Appendix C.1 says the space and agent specifications are "largely the defaults Habitat provides, i.e. the HM3D ObjectNav configuration file". The main text gives only the turn angle (30°) and the image size.

The rest was read from that configuration file itself: habitat-lab 0.3.3, `benchmark/nav/objectnav/objectnav_hm3d.yaml`. Items it does not set take the defaults in `config/default_structured_configs.py`.

| Item | Value | Source |
|---|---|---|
| RGB size | 480 × 640 | objectnav_hm3d.yaml `height`/`width` |
| Field of view | 79° | objectnav_hm3d.yaml `hfov` |
| Camera height | 0.88 m | objectnav_hm3d.yaml `rgb_sensor.position` |
| Agent height | 0.88 m | objectnav_hm3d.yaml `height` |
| Agent radius | 0.18 m | objectnav_hm3d.yaml `radius` |
| Turn angle | 30° | objectnav_hm3d.yaml `turn_angle` (also matches Appendix C.1) |
| Forward step | 0.25 m | default_structured_configs.py `forward_step_size` |
| Wall sliding | **off** | objectnav_hm3d.yaml `allow_sliding: False` |
| Success distance | 0.1 m (to a viewpoint) | objectnav.yaml `success_distance`, `distance_to: VIEW_POINTS` |
| Maximum episode length | 500 steps | objectnav_hm3d.yaml `max_episode_steps` (used in step 5) |

### 1.3 The navmesh must be recomputed — where the reproduction succeeded or failed

**The `.navmesh` files HM3D ships are built for an agent of radius 0.10 m and height 1.5 m.** The ObjectNav agent has radius 0.18 m and height 0.88 m, so it is wider and shorter.

- A narrow agent passes through gaps a wide one cannot.
- With the shipped file, **the replay passes through places where the person was blocked, and from then on walks a different path.**

This is exactly why habitat-lab recomputes the navigable surface when the configured agent differs from the one the file was built for (the `default_agent_navmesh` block in `sims/habitat_simulator/habitat_simulator.py`). We followed that procedure exactly:

- `NavMeshSettings.set_defaults()`;
- then radius 0.18, height 0.88, `agent_max_climb` 0.2, `agent_max_slope` 45.0, `include_static_objects` False.

The effect was measured on 40 demonstrations with complete pose records.

| | Shipped file | Recomputed |
|---|---|---|
| Navigable area | 80.3 m² | 65.4 m² |
| Single forward step accurate (within 1 cm) | 79.7 % | **99.7 %** |
| Turn left / right | 98.8 % / 99.7 % | **100 % / 100 %** |
| **Accumulated error over a whole trajectory (median)** | **0.173 m** | **0.0000 m** |
| Whole trajectory within 1 cm | 34.5 % | **99.8 %** |

### 1.4 How we checked that the replay is right

This kind of problem is invisible: rendering finishes without error and the files look normal. So there are two layers of checks.

**Check 1 — direct comparison with the recorded poses.** About 30 % of the demonstrations still contain the pose at every step. Comparing those poses with the replayed ones shows directly whether the replay is right. Two points had to be settled here.

- The recorded `agent_state[i]` is the state **after executing** action i. The evidence: index 6 is a forward step, its position is already exactly 0.25 m ahead, and actions 1–5 before it are all turns, which cannot move the agent.
- A one-step check and a whole-trajectory check must be kept apart.
  - The first shows whether a single action is right; it is what you need to find a cause.
  - The second shows whether errors accumulate; it is what you need to judge the actual quality.

**Check 2 — goal reach rate.** Every human demonstration is a successful trajectory. If the replay is right, each trajectory must end within 0.1 m of a goal viewpoint. This was the signal that first showed something was wrong (7.5 %).

**We also checked separately that the success check itself is right.**

- Without simulation, we measured the distance from the person's last recorded pose: all 200 were within 0.1 m (median 0.047 m, maximum exactly 0.100 m).
- So the goal-viewpoint lookup and the criterion were right, and every demonstration did succeed.
- That narrowed the fault down to the replay.

### 1.5 The starting pose comes from `start_position`

In about 20 % of the demonstrations, the episode's declared `start_position` disagrees with the first pose in the replay record. The gap is always exactly 0.250 m, one forward step. We replayed from both to see which is right.

| Starting point | Median whole-trajectory error | Within 1 cm |
|---|---|---|
| **`start_position`** | **0.0000 m** | **99.8 %** |
| first pose in the replay record | 2.396 m | 14.6 % |

**`start_position` is right.** In the disagreeing demonstrations, it is the recorded poses that are shifted.

### 1.6 Check results

The full rendering started only after both checks passed.

| | Before the navmesh fix | After |
|---|---|---|
| Ends within 0.1 m of a goal viewpoint | 7.5 % (3/40) | **97.5 % (39/40)** |
| Whole-trajectory pose error (median) | 0.173 m | **0.0000 m** |
| Rendering speed | 61 frames/s | **102 frames/s** |

The speed-up came along because there is less collision handling.

We separately confirmed that the goal viewpoints are still reachable on the recomputed navmesh. Measured from where the person was recorded as actually stopping, **100 % are within 0.1 m on both navmeshes, and none is unreachable**. The navigable area shrinks by 19 %, but the viewpoints themselves are unaffected.

### 1.7 A lesson from debugging — check that the code reached the server

Even after the navmesh fix, the reach rate came out at the same 7.5 %, and for a while we wrongly concluded that "the navmesh is not the cause".

- In fact `rsync --update` had **silently skipped** the edited file, and the compute node ran the old code.
- The two machines' clocks disagreed, so `--update`'s "the destination is newer" test misfired.
- The job finished normally, so nothing looked wrong from outside.

So in this project, code is pushed with `rsync -a -c` (checksums), and important changes are confirmed with `ssh <head> "grep -c <new symbol> <remote path>"`.

### 1.8 Full rendering result

The 80 scenes ran as a slurm array (one job per scene, at most 8 at once), and all finished normally.

| Item | Result |
|---|---|
| Scenes | 80 (all) |
| Demonstrations | 7,824 (the whole selection, 0 missing) |
| Frames | **1,219,318** (matches the precomputed count) |
| **Goal reach rate** | **98.9 %** (7,739/7,824) |
| RGB | 1.1 TB |
| Actions / poses | 33 MB / 38 MB |
| Trajectory length | mean 155.8, median 109, max 2,612 steps |

Outputs are in `/data/topovlm/habitat/{rgb,actions,pose}/pr2l_habitat_web_hd/train/`. The per-scene manifests are joined in `episodes/pr2l_habitat_web_hd/train/manifest.jsonl` (7,824 lines).

**The 85 that did not reach the goal (1.1 %):**

- they are spread evenly over the objects (bed 1.8 % to toilet 0.6 %);
- their end points are a median 2.70 m and at most 14.5 m from the goal;
- none is unreachable.

The replay was separately shown to be accurate, so we take these to be **cases where the original demonstration itself did not reach the goal**.

### 1.9 Computing the distance to the goal viewpoints

`goals_by_category` holds hundreds of viewpoints for each scene and object combination. Habitat's `MultiGoalShortestPath` finds the shortest path to all of them in one query.

We did not shortlist candidates by straight-line distance. The point that looks closest through a wall can be the farthest on foot.

---

## Step 2 — VLM encoding

Code: `vlm_features.py` (representation read-out), `pca.py` (dimension reduction), `encode.py` (check / fit / encode).

### 2.1 The actual token sequence

**[match]** Prismatic inserts the image's patch embeddings right after the opening token, so the sequence the language model reads is as follows, with the counts confirmed by measurement:

```
[BOS]  [256 visual tokens]  [21 question tokens]  →  [32–48 generated tokens]
```

After pooling, the policy receives visual 16 + question 21 + generated 43 = **80** (for one sample).

### 2.2 Checking the read-out positions — passed

That the visual tokens do not know the goal object is a property that **must hold** in this layout.

- The language model uses causal masking, so each position sees only what comes before it.
- The image comes before the question.
- So changing the goal cannot change the values at the visual positions.

This was made into a check (`encode.py check`). The result of encoding the same frame with `tv_monitor` and with `toilet`:

| Check | Result |
|---|---|
| Are the 16 visual tokens bit-for-bit identical? | **OK** |
| Do the question tokens differ? | **OK** |

The generated answers had the same character as the paper's Table 4. They judge the room type and answer from the common-sense relation between that room and the goal object.

> Goal TV: "Yes, a tv_monitor would be found here **because it is a living room**. It is common for living rooms to have televisions. The presence of a **fireplace and couch** also…"
>
> Goal toilet: "No, a toilet would not be found here **because it is a living room**. Toilets are typically found in **bathrooms**…"

### 2.3 Why we wrote our own decoding loop

**[not a deviation — a different implementation of the same computation]** We did not use the library's generation functions.

- `PrismaticVLM.generate` returns only a string and throws away the internal representations.
- `generate_batch`, despite its name, loops one image at a time (the source comment says "for now, only support batch size of 1").
- Measured: batch 1 runs at 0.86 frames/s and batch 8 at 3.47 frames/s, **4×** faster. For 1,219,318 frames that is 392 GPU-hours against 98.

The paper also requires **a fixed seed per frame**, which cannot be kept with one global random state for the whole batch. The answer would depend on which frames happen to be batched alongside.

- The loop gives each item its own generator, so the same frame gives the same answer whatever the batch size or however the work is split.
- The seed is built as `blake2b(episode_id:frame_index)`. Python's built-in hash is salted differently in every process, so it is not reproducible.

**There is no padding at all.** Every frame of a trajectory has the same goal, so the question text is identical. Batching within a trajectory therefore makes the lengths match automatically.

### 2.4 Memory — the batch-size limit was set by the implementation, not the model

Batch 16 ran out of CUDA memory, for two reasons.

**The prefill output was being held.**

- The library has no way to ask for particular layers, so `output_hidden_states=True` builds **all 33 layers**, plus logits at **all 277** prefix positions.
- Only 2 layers and the last position are needed, but everything stayed in memory while the name `output` was alive.
- It is now released right after the needed values are taken.

**The allocator fragmented.**

- At the failure, 22.66 GiB were in use, of which **5.88 GiB were reserved but unused**.
- Generation lengths vary between 32 and 48, so blocks of assorted sizes pile up.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` alleviated this.

### 2.5 Settled configuration

| Item | Value | Evidence |
|---|---|---|
| Model | `prism-dinosiglip-224px+7b` | **[unstated → chosen]** — corrected 2026-09-14. The paper says only "Dino+SigLIP, Llama2-7B-pure, 224px", and two checkpoints fit. The answer format in the paper's Table 4 matches this checkpoint and not the controlled one (C.9) |
| Temperature / generation length | 0.4 / min 32, max 48 | paper |
| Layers | last 2 | paper |
| Visual pooling | 4×4 after read-out → 16 | paper |
| PCA | 4096 → 1024, **one shared basis** | paper (§2.6) |
| Combining | reduce per layer, then stack → 2048 | paper |
| Prompt format | `In: {question}\nOut: ` | Prismatic's training format [unstated] |
| Seed | fixed per frame | [unstated → agreed] |
| Stored dtype | **float16** | [unstated → agreed] |

### 2.6 Why there is one PCA basis

Appendix C.2 item 2 says to "compute all resulting tokens' principle component vectors" and reduce every token from 4096 to 1024 with those vectors. Several things point to a single shared basis.

- The phrase refers to a single set.
- **The item never mentions layers at all**; the use of two layers first appears in the next item. So at this step the authors treat what was read out as one pool of tokens.
- In code, the shortest implementation is to `reshape(2n, 4096)` the `[2 layers, n tokens, 4096]` array and fit once.
- The item opens with "To reduce the size of", describing a storage measure rather than a representation design, which also points to the simple implementation.

Still, it had to be confirmed that the two layers are not symmetric.

- HuggingFace's Llama stores its last hidden state **after the final RMSNorm** (right after `self.norm` in `modeling_llama.py`). The layer before it is the residual stream before normalisation.
- If their scales differ a lot, the principal components lean toward the larger one and discard the smaller one's information. Using two layers would then be pointless.
- So the fit step **also computes per-layer bases and records how much each layer keeps**. They come from the same sample with no extra encoding, so this costs nothing.

**Because the aim is reproduction, we use the shared basis even if per-layer bases keep more.** Changing it here would make it impossible to tell, later, whether a success rate that differs from the paper comes from the representation or from the changed PCA. If the gap is large, we report it and ask for a decision, but as an extra experiment after the reproduction.

### 2.7 Three environment problems hit while running

Three runs failed for reasons unrelated to the code. None **raised an error at once**, so diagnosis was slow. They are recorded so the same traps are not hit again.

1. **`bml-compute07` (titanrtx) could not write to `/data`.**
   - The job showed RUNNING, but no log file was ever created. A three-line `echo` job did the same, while the same code ran normally on compute01/02/04.
   - The node was stuck in `comp` (COMPLETING).
   - → Send a diagnostic job to any node used for the first time, and write diagnostic logs somewhere other than `/data`.
2. **`rsync` was run with a relative path, so the edit never reached the server.**
   - The shell's working directory was left over from an earlier `cd`, and the wrong directory was synced.
   - → Push with absolute paths and confirm with `grep`.
3. **`HF_TOKEN` was missing.**
   - Before loading the VLM checkpoint, `prismatic.load()` builds an empty Llama-2 shell from a configuration it fetches from the **gated** `meta-llama/Llama-2-7b-hf`.
   - Without authentication it dies with a 401 **four minutes in**, after both vision backbones are already loaded.
   - → Scripts that load the VLM export both `HF_HOME` and `HF_TOKEN`.

---

## Step 3 — the policy

### 3.1 Corrected after rereading Listing 1 in Appendix I — the number of attention heads

Appendix I of the paper prints example code for the policy.

```python
class Policy(torch.nn.Module):
    def __init__(self, num_actions, tf_embed_dim=4096):
        self.embed_fc = torch.nn.Linear(tf_embed_dim, 1024)
        self.action_fc = torch.nn.Linear(1024, num_actions)
        self.transformer = torch.nn.Transformer(
            1024,                     # d_model
            1,                        # ← nhead
            num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=1024, batch_first=True)
        self.cls = torch.nn.Embedding(1, 1024)
```

The second positional argument of `torch.nn.Transformer` is `nhead`, so **there is one head**. PLAN.md once classified this item as "not stated in the paper" and chose 8, but the paper does state it. It was corrected to `NUM_HEADS = 1`.

The head count does not change the size of `nn.Transformer`.

- The input projection is 1024×3072 either way.
- Running `policy.py` directly gives **78,717,476 parameters with 1 head or with 8**.
- What changes is only how the CLS query looks at the frame's tokens: all 1024 dimensions at once, or split into eight 128-dimensional heads.

`num_heads=8` remains as an argument, to be tried after the reproduction. With several heads, one could attend to the visual tokens and another to the generated sentence, which might help. This is handled the same way as the compass encoding (`heading_encoding`).

The rest of Listing 1 matches our implementation.

| Listing 1 | Ours | |
|---|---|---|
| d_model 1024 | 1024 | match |
| num_encoder_layers 1 / num_decoder_layers 1 | 1 / 1 | match |
| dim_feedforward 1024 | 1024 | match |
| dropout (not passed → PyTorch default 0.1) | 0.1 | match |
| activation (not passed → PyTorch default ReLU) | ReLU | match |
| batch_first True | True | match |
| `src_key_padding_mask` + `memory_key_padding_mask` | same | match |
| nhead 1 | **corrected from 8 to 1** | |

Listing 1 is abridged: it has no LSTM and no non-visual observations, and its `tf_embed_dim` default is the pre-PCA value (4096). Still, it is the only concrete value the paper gives for the head count, so we follow it.

### 3.2 The control's input width differs by condition — that is what `tf_embed_dim` in Listing 1 is for

This is why Listing 1 makes the input width a constructor argument. "The policy architecture is kept the same" in Appendix C.2 general 5 does not mean the representation width must be the same. It means **everything after the projection down to 1024 must be the same**.

| Condition | Representation | Width | PCA | Layer stack | 4×4 pooling |
|---|---|---|---|---|---|
| PR2L + CoT | LLM last 2 layers, every position | 2048 | 4096→1024 | yes | yes |
| PR2L without CoT | same, no generation | 2048 | 4096→1024 | yes | yes |
| VLM image encoder | vision-backbone patches only | **2176** | **no** | **no** | yes |

Three sentences settle each column.

1. **PCA is PR2L-only.** Appendix C.2 is split into "general" items and "For PR2L-specific design choices". PCA is item 2 of the latter, and its sentence begins `"To reduce the size of VLM representations for PR2L"`.
2. **4×4 pooling is applied.**
   - General item 5 applies "for policies that receive visual observations as a sequence of tokens".
   - The examples in its parentheses are only `PR2L, VC-1 with patch embeddings`. But the rule itself is keyed to the form of the input, not to a condition, and the image-encoder condition is a sequence of 256 patch tokens.
3. **The width 2176 was confirmed in the model.** `prismatic/models/backbones/vision/dinosiglip_vit.py`:

   ```python
   "dinosiglip-vit-so-224px": {"dino": "vit_large_patch14_reg4_dinov2.lvd142m",
                               "siglip": "vit_so400m_patch14_siglip_224"}
   def embed_dim(self): return self.dino_featurizer.embed_dim + self.siglip_featurizer.embed_dim
   ```

   ViT-L 1024 + SO400M 1152 = 2176, with 256 patches (16×16).

There is no layer stack because there is only one layer. In the vision backbone, "the last two layers" has no meaning equivalent to PR2L's (Appendix C.2 PR2L item 3 refers to LLM layers).

### 3.3 One confound the paper did not control — reported alongside the results

Appendix D says:

> We empirically note that **longer visual embedding sequences tend to perform better in Habitat.** To control for this, we opt to use InstructBLIP's Q-Former unprompted embeddings instead of the ViT embeddings directly

So the paper knew that sequence length affects performance, and controlled for it by equalising lengths in the simplified setting (Appendix D).

- **It did not equalise them in the main text's Table 3**: the image-encoder condition has 16 tokens, PR2L (CoT) about 70–85.
- So 41.9 % vs 11.6 % mixes two effects: "prompting improves the representation" and "the policy sees five times as many tokens".

We reproduce the paper as is, but record this point in the result report.

**41.9 % vs 27.8 %** (with and without CoT) is relatively free of this confound, since both sides receive question tokens. It supports the paper's core claim more cleanly.

---

## Step 4 — training

### 4.1 What the overfit gate caught — all-padding frames produce NaN

The first run (job 10232) had **loss `nan` from epoch 1**, and the policy issued STOP at every step.

```
epoch   1 | loss nan | accuracy  28.5% | stop  60.0% forward 41.2% left 0.0% right  5.3%
epoch   2 | loss nan | accuracy   0.8% | stop 100.0% forward  0.0% left 0.0% right  0.0%
```

**Cause.** When trajectories of different lengths share a batch, the shorter ones are padded past their end.

- In a padded slot, **all** 85 token positions are padding.
- When the CLS query attends there, every term of the softmax is masked out.
- The result is not 0 but **NaN**.
- Measured: in a batch of shape (3, 293, 85, 2048), **121** of 879 slots were all padding. The stored embeddings themselves contained no abnormal values.

**Why the loss did not filter it out.**

- `weighted_loss` erased invalid steps with `losses * weights * valid`, but **NaN times 0 is still NaN**. Multiplication does not stop NaN.
- So the sum became NaN, then the gradient, then the weights.
- `argmax` over all-NaN logits returns index 0, which is STOP.
- That is exactly the sequence from epoch 1's 28.5 % (near random) collapsing to epoch 2's 0.8 % (all STOP).

**Two fixes.** One removes the cause and one stops the spread.

1. `policy.FrameSummary.forward` — an all-padding row leaves one position open. The summary that row produces is meaningless but finite, and downstream code already discards it via `valid`.
2. `train.weighted_loss` — **select** with `torch.where` instead of multiplying. Multiplication lets NaN through; selection does not.

The second alone revives the loss, but without the first, NaN flows into the LSTM. Both are needed.

**Fix confirmed** on the same batch, with the same 121 all-padding slots:

- all logits finite, loss 2.8923, **0 abnormal gradients**;
- the loss value is plausible: random choice among 4 gives ln 4 = 1.386, and the inflection weight averages about 2×, so the product is about where it should be.

### 4.2 The overfit gate passed — and the inflection weighting is visible

```
epoch   1 | accuracy 61.6% | stop   0.0% forward 91.7% left  4.3% right  3.1%
epoch  10 | accuracy 64.5% | stop  75.0% forward 82.2% left 27.7% right 31.0%
epoch  50 | accuracy 92.9% | stop  90.0% forward 93.3% left 91.3% right 93.1%
epoch 200 | accuracy 99.4% | stop 100.0% forward 99.8% left 98.5% right 98.7%
```

- Epoch 1 is exactly the policy Appendix C.2 general 6 tries to prevent: it **only moves forward and never stops or turns**. Two thirds of the demonstrations are forward steps, so predicting only that pays off early.
- At epoch 10, turns rise to 27–31 %. That is evidence that the inflection weighting and the 1.5× weight on stop and turn actually work.
- After that, all four actions converge together.

**This curve cannot be read from overall accuracy alone.** Epoch 1's 61.6 % and epoch 10's 64.5 % are almost equal, but what happens inside is the opposite. That is why accuracy is printed per action.

### 4.3 The ratio of reading to compute

For 20 trajectories (about 1 GB): **2–3 s of reading, 1 s of compute**.

- Reading dominates, but the effective speed comes out at about 330 MB/s.
- Scaled to 782 trajectories (37 GB), that is about 110 s per epoch, **about 1.2 hours** for 40 epochs.
- The estimate before starting had allowed up to 32 hours in the worst case; it narrowed a lot.
- There is no need to move the embeddings to `/scratch`.

The `/data` figure of 115 MB/s behind that earlier estimate was produced by the mmap in `frames_of`.

- Reading the same file in one piece exceeds 1 GB/s. On a 145 MB file, a batched mmap read took 1.12 s against 0.13 s for a whole-file read, 8.3× slower.
- On NFS, mmap is split into requests of 4 KB pages.

---

## Step 5 — evaluation

### 5.1 Actions are chosen by argmax — Listing 3 states it

Appendix I, Listing 3:

```python
act_logits = policy.forward((seq, mask)).reshape(env.num_actions)
action = torch.argmax(act_logits)
obs, _, _, _ = env.step(action)
```

This is deterministic selection, not sampling, and `evaluate.py` also uses `argmax`.

- In ObjectNav a deterministic policy easily gets trapped in a loop of turning left over and over.
- The symptom is `steps` in the evaluation log piling up at the 500-step limit.
- The paper did it this way, so we leave it.

### 5.2 The decoding seed differs per episode

During training the seed was `blake2b("{episode_id}:{frame_index}")`.

- Evaluation runs several episodes at once and encodes them grouped by goal, so one batch spans several episodes.
- At first a single `f"eval:{goal}"` was passed for the whole batch, so **two episodes with the same goal used the same seed at the same step**.
- The images differ, so the generations diverged anyway and it was not a correctness problem. But it was inconsistent with training.

`encode_batch` was changed to accept either one name or one per frame.

```python
owners = [episode_id] * batch if isinstance(episode_id, str) else list(episode_id)
if len(owners) != batch:
    raise ValueError(f"{len(owners)} episode ids for {batch} frames")
```

`encode.py` passes a string, so its seeds do not change by a single bit (`ep_A:7` gives the same value as before). Embeddings already made and ones made later can be mixed safely, and no re-encoding is needed.

---

## After step 4

(To be filled in as we go.)

---

## Step 6 — the image-encoder control

### 6.1 What the paper settles — it is silent on almost nothing

| Quote | Source |
|---|---|
| "a policy on **Prismatic VLM image encoder embeddings** (equivalent to Minecraft approach (a), but with Dino+SigLIP)" | main text 4.2 |
| "instead using **task-agnostic embeddings from the VLM's image encoder** … For a fair comparison, we use **the exact same policy architecture and hyperparameters**" | main text 4.1 (a) |
| "replace the image embeddings with **a learned Transformer layer that condenses our input token embeddings (from the VLM, VLM image encoder, or VC-1)** into a single summary embedding" | main text 4.2 |
| "PR2L outperforms (a) … **even though both approaches receive the same visual features**, with PR2L simply transforming those features via prompting an LLM (**with no additional information from the environment**)" | main text 5 |

The last sentence is why this condition exists.

- Only if both conditions receive the same pixels can 41.9 % vs 11.6 % be read as **the effect of prompting**.
- So the implementation must keep **the same preprocessing, the same backbone and the same arithmetic**, not merely "something similar".

### 6.2 Three things apply only to PR2L

| | Applied | Evidence |
|---|---|---|
| 4×4 average pooling | **yes** | Appendix C.2 **general** 5 — applies to "policies that receive visual observations as a **sequence of tokens**". 256 patches are exactly that |
| PCA 4096→1024 | **no** | Appendix C.2 **PR2L-only** 2. Its sentence: "To reduce the size of VLM representations **for PR2L**" |
| Stacking two layers | **no** | the same PR2L-only item 3. The vision backbone has no "last two layers" in that sense |

#### 6.2.1 The pooling item's parentheses do not list the image encoder — applying it is still right

The list in Appendix C.2 general 5 reads:

> "For policies that receive visual observations as a sequence of tokens (**PR2L, VC-1 with patch embeddings**), we apply 2D average pooling with kernel sizes of 4 × 4 … **We do this to ensure that policy performance differences are due to representation quality, not architecture.**"

The image encoder is not in the parentheses. We once set up the hypothesis "the paper may not have pooled the control", but **we drop it because it conflicts with the sentence's own rationale.**

- The purpose of pooling is "to make differences come from representation quality, not architecture".
  - Leaving only the control at 256 tokens would give it a sequence **more than three times longer** than PR2L's (16 visual + 21 question + 32–48 generated ≈ 78).
  - That would reverse the purpose exactly.
- Main text 4.2 describes the summary Transformer's input as "our input token embeddings (from the VLM, **VLM image encoder**, or VC-1)", explicitly including the control. So the control also feeds a token sequence into the Transformer.
- "The exact same policy architecture and hyperparameters" in main text 4.1 (a) points the same way.

So the omission in the parentheses is an incomplete list, and **applying the pooling is the only reading consistent with the paper's intent**. Our implementation stays as it is.

### 6.3 The width 2176 is not in the paper, but it is in the model

```python
# prismatic/models/backbones/vision/dinosiglip_vit.py
"dinosiglip-vit-so-224px": {"dino": "vit_large_patch14_reg4_dinov2.lvd142m",
                            "siglip": "vit_so400m_patch14_siglip_224"}
def forward(self, pixel_values):
    return torch.cat([self.dino_featurizer(...), self.siglip_featurizer(...)], dim=2)
def embed_dim(self): return dino.embed_dim + siglip.embed_dim      # 1024 + 1152 = 2176
```

This is why Listing 1 makes the width a **constructor argument**: `def __init__(self, num_actions, tf_embed_dim=4096)`.

- It moved into `policy.NavigationPolicy(token_dim=...)`.
- **After the projection down to 1024, the three conditions do not differ by a single line.** That is the control Appendix C.2 general 5 requires.

#### 6.3.1 Before or after the projector — Appendix G answers

The Habitat section does not say which is the "image encoder embeddings": the vision-backbone output (2176) or the value after the projector (4096). The answer turned up later in Appendix G (Minecraft details).

> "InstructBLIP's token embeddings are larger than **ViT-g/14's (used in the VLM image encoder baseline)**, and so may carry more information. … to ensure consistent policy expressivity, we include **a learned linear layer projecting all representations for this baseline and our approach to the same size (512 dimensions)**"

- ViT-g/14 is InstructBLIP's **original vision tower**, before the Q-Former. So the control uses the backbone output before it crosses to the language side.
- The paper explicitly mentions that the two conditions have different widths and **absorbs the difference with one learned linear layer**, as our implementation does. Minecraft reduces to 512; Habitat's Listing 1 reduces to 1024.
- The Habitat control is "equivalent to Minecraft approach (a), but with Dino+SigLIP", so the same rule applies.

So **2176, before the projector,** is right. It is a value the paper fixed, not one we chose.

#### 6.3.2 Which layer of the backbone — not our choice

Both DINOv2 and SigLIP output **the second-to-last layer**, not the last, because Prismatic changed them to.

```python
# dinosiglip_vit.py:61  "By default set `get_intermediate_layers` to return the
#                        *SECOND-TO-LAST* layer patches!"
self.dino_featurizer.forward = unpack_tuple(
    partial(self.dino_featurizer.get_intermediate_layers, n={len(...blocks) - 2}))
```

- We call `vlm.vision_backbone(pixel_values)` as is, so we take exactly the layer the PR2L path takes. The layer choice is inherited, not an implementation decision.
- This also confirms why there are 256 tokens (16×16): `get_intermediate_layers` drops the prefix tokens (CLS, registers) and returns only patches.
- `encode_vision_batch` checks the count and stops at once if it differs.

### 6.4 The precision was wrong once and then fixed

At first the vision backbone ran in **float32**. The reasoning was: "rtx2080 has no bfloat16 and 13 of those cards are idle, so set the precision to fit the cards." **That was backwards.**

- `load_vlm()` casts the whole model to `llm_backbone.half_precision_dtype`, which is **bfloat16** (`llama2.py`: "LLaMa-2 was trained in BF16").
- So on the PR2L path the vision backbone runs in bfloat16.
- Running the control in float32 would be more accurate, but **it would no longer be "the same visual features"**.
- This control's value comes from agreement, not accuracy.

Three fixes:

1. `load_vision_backbone` casts to `torch.bfloat16`.
2. `encode_vision_batch` runs **in the same form as the CoT path**: float32 pixels go in and autocast does the casting. Matching only the dtype while the form differs could change how values accumulate.
3. On a card without bfloat16, it **stops immediately** with a `RuntimeError`. Having shards at different precisions is the worst outcome.

The cost is that Turing cards cannot be used, and the job requests only bfloat16 cards with `--partition=rtx5090,rtx4090,rtx3090`.

**The stored precision was always the same on both sides**: `STORE_DTYPE = np.float16`. This is easy to confuse, so to state it plainly: storage is float16, compute is bfloat16.

### 6.5 That the weights are the same is no accident

A Prismatic checkpoint contains only the projector and the language model.

```python
assert "projector" in model_state_dict and "llm_backbone" in model_state_dict, \
    "PrismaticVLM `from_pretrained` expects checkpoint with keys for `projector` AND `llm_backbone`!"
```

Both paths get the vision backbone from timm. So a backbone built on its own has **the same weights as the one inside the VLM**, and the paper's "same visual features" holds in this implementation too.

### 6.6 Measurements

| | |
|---|---|
| Speed | **22.5 frames/s** (rtx5090, batch 32) — 5.7× CoT's 3.95 |
| Per frame | 16 tokens × 2176 × 2 bytes = **68 KB** (a fifth of CoT's 332 KB) |
| Total | 1,219,318 frames → **15 GPU-hours**, about 83 GB |
| Value range | −71.9 to 55.4, 0 abnormal values |

**Not loading the 7B model matters in practice.**

- The backbone alone cuts VRAM from 20 GB to 3 GB.
- So it can run **in parallel on other cards** while PR2L occupies four 3090s for 19 hours.
- At first it was chained with `--dependency=afterany` to wait those 19 hours. There was no reason to.

---

## Step 7 — PCA figure of the representations (on hold, design settled)

The plan and remaining work are in `PLAN.md` §6.3. Only what has already been made is recorded here.

**Expert rollouts: 28 trajectories / 2,304 frames** (`rollout.py`, job 10341, 2 min 42 s).

| | Value | Comparison |
|---|---|---|
| Reached goal | **28/28** | the shortest-path follower is near optimal, so 100 % is normal. Below 80 % is set to count as a failure |
| Mean steps | **82** | main text: "taking **80 steps** for a privileged shortest path follower to succeed and 150+ for humans" |
| Human demonstration mean | 155 | matches the "150+" in the same sentence |
| Starting distance | 4.0 to 21.9 m | a wide enough range for the colour (value) to actually vary |

There are 28 rather than 30 because some objects had fewer than 10 episodes in the 4 chosen scenes. Adding scenes would fill 30 without changing the character of the figure.

The **geodesic distance to the goal** was recorded at every step. Why it corresponds to the paper's colour (the oracle's value) is explained in `PLAN.md` §6.3.

### 6.7 The rtx5090 warning — checked and judged harmless

The whole image-encoder encoding (7,824 trajectories, 80 GB) ran on rtx5090 cards. When training started, this warning turned up in stderr:

```
NVIDIA GeForce RTX 5090 with CUDA capability sm_120 is not compatible with the current
PyTorch installation. The current PyTorch install supports CUDA capabilities sm_50 ... sm_90.
```

**This is not the kind of thing to wave through with "it ran, so it's fine".**

- A kernel silently producing wrong values is the same class of bug as step 4's NaN: training proceeds while the values are wrong.
- What was at stake was 11 GPU-hours and one entire condition.

**The circumstantial evidence said everything was normal.**

- The GPU really was occupied (6 GB, 97 %), so it was not a CPU fallback.
- The embeddings had no NaN or divergence, and the first training epoch looked plausible.

But circumstance is not verification.

**Comparison.** We passed the same 6 frames again **on the CPU in float32** and compared them with the stored values.

- With different precisions they cannot match exactly (bfloat16 compute, then float16 storage).
- But if the kernels were broken, the difference would be far beyond rounding.

```
max absolute difference 0.0151   (value range −71.9 to 55.4)
max relative difference 0.0220   (about the 0.008 from bfloat16's 8-bit mantissa, plus float16 storage)
correlation             1.000000
```

It is **fine**. The warning means this build has no native sm_120 kernels, and the driver JIT-compiles PTX for a lower architecture and runs that. We did not re-encode.

**One thing to note.** `load_vision_backbone(device="cpu")` cannot be used as is.

- It casts the weights to bfloat16, but the autocast in `encode_vision_batch` turns on only when `device.type == "cuda"`.
- On the CPU, float32 input therefore meets bfloat16 weights and crashes.
- This surfaced the first time the check took that path.
- The run path is always cuda, so it has no practical effect and was not fixed.

### 5.3 Confirming that the success check matches habitat-lab's

The paper does not define success itself. Appendix C.1 delegates it to "the defaults provided by Habitat, as specified in the HM3D ObjectNav configuration file". So this item is not settled by reading; it has to be **confirmed by comparison**, the same way the pose conversion was verified.

**What the configuration fixes** (`objectnav_hm3d.yaml` + the inherited `task/objectnav.yaml`):

```yaml
distance_to: VIEW_POINTS      success_distance: 0.1      max_episode_steps: 500
turn_angle: 30   hfov: 79   height: 0.88   radius: 0.18   allow_sliding: False
```

**The measuring code** (`habitat/tasks/nav/nav.py`):

```python
# DistanceToGoal
view_points = [vp.agent_state.position for goal in episode.goals for vp in goal.view_points]
distance    = sim.geodesic_distance(current_position, view_points, episode)
# Success
is_stop_called and distance_to_target < success_distance
```

Three things must match for the check to be the same, and all three were confirmed in the source.

| | habitat-lab | This implementation |
|---|---|---|
| Viewpoints | `episode.goals = goals_by_category[goals_key]`, `goals_key = f"{basename(scene_id)}_{object_category}"` — **every instance of that object** | looks up the same dictionary with the same key |
| Distance | `HabitatSim.geodesic_distance` passes every point as `requested_ends` to `habitat_sim.MultiGoalShortestPath` | `geodesic_to_viewpoints` makes the same call |
| Threshold | `< 0.1` | `<= 0.1` (differs only exactly at the boundary) |

It matters that `episode.goals` holds **every instance of the category**. "Find a chair" means every viewpoint of every chair in the house is a goal, which is why the median episode has 741 viewpoints.

**Comparison result** (`evaluate.py --check-success`, job 10489):

```
largest distance error  0.000e+00 m
success disagreements   0
-> same as habitat-lab
```

This scores random positions in the navigable area both ways and compares them, and the error is exactly 0. It can be rerun at any time with `--check-success`.

**It failed once.**

- The check block sat after model loading. Before it could compare anything, it tried to load the vision backbone onto a Turing card and died at the bfloat16 guard (job 10488).
- The check needs only the pathfinder, so the block was moved ahead of the checkpoint, policy and model.
- The guard itself worked as intended: it stopped instead of silently running at a different precision.

---

# Appendix Z. Things to fix (code audit, 2026-08-26)

We reread the whole pipeline while the CoT evaluation ran. The audit started from the question "is our success rate twice the paper's because of a bug?". **We found no bug that inflates the success rate.**

Below are the real defects found along the way. None of the three overturns a result, but all three differ from the paper's specification.

## Z.1 The visual tokens are shifted by one position — the biggest one

The order in which Prismatic feeds the language model is set at `prismatic/models/vlms/prismatic.py:329`.

```python
multimodal_embeddings = torch.cat([
    input_embeddings[multimodal_indices, :1, :],   # BOS
    projected_patch_embeddings,                    # 256 patches
    input_embeddings[multimodal_indices, 1:, :],   # rest of the question
], dim=1)
```

`vlm_features._assemble` sliced it like this:

```python
visual = prefix[:, :VISUAL_GRID**2]     # BOS + patches 0–254
text   = prefix[:, VISUAL_GRID**2:]     # patch 255 + question
```

**It is off by one.** `prefix[:, 1:257]` is the visual span, and BOS belongs with the question.

`visual_count = prefix.shape[1] - prompt_length` comes out at 256 and passes the check, because the total length is `1 + 256 + (prompt_length-1)`: **wherever you cut, the difference is 256**. The check looks at length only, not position.

**Effects**

- The 4×4 pooling averages together patches that are not spatial neighbours, and BOS is mixed into the first pooled token.
- Patch 255 escapes pooling and remains as a "question token".
- **No information is lost.** BOS and all 256 patches are in the representation, and the total token count is as intended.
- **It affects only the PR2L path.** `encode_vision_batch` takes patches straight from the backbone, so there is no BOS.

So **only CoT was trained with scrambled visual information, and it still beat the image encoder.** The defect pushes performance down, so it is not why our numbers are high. Fixing it may raise CoT further.

**Fixed (2026-08-26).** `_assemble` now slices like this:

```python
visual = prefix[:, 1:1 + VISUAL_GRID**2]
text   = torch.cat([prefix[:, :1], prefix[:, 1 + VISUAL_GRID**2:]], dim=1)
```

**But every output so far was made with the code before the fix.** That covers:

- the stored embeddings (1.2M frames);
- the trained checkpoints;
- every success rate and PCA figure in this document.

Getting the same results with the fixed code needs **13 hours of re-encoding + 7 hours of retraining + 1 hour of re-evaluation**. That decision is made separately.

**Also confirmed by measurement (job 10749).** With causal masking, position 0 can only see itself. If that position is BOS, its hidden state must not change when the image changes. Two different images passed through with the same prompt:

```
first token id 1 | BOS id 1 | question length 18
prefill length 274 = 256 + 18

position   0:  max difference between the two images  0.000e+00   ← independent of the image = BOS
position   1:  1.175e+01
position   2:  7.656e+00
position 255:  7.547e+00
position 256:  6.203e+00
```

The difference at position 0 is **exactly 0**, and it grows from position 1. The patches start at 1. Reading the source and measuring gave the same answer.

The output also shows why the length check was powerless: `274 − 18 = 256`, so any cut gives 256.

**It is important not to create an in-between state.**

- Fixing only the encoding and evaluating with an old checkpoint would feed the policy representations it has never seen.
- Performance would drop, and there would be no telling whether the bug fix or something else caused it.
- Encoding, training and evaluation must be rerun as one bundle.

## Z.2 Training in float16, evaluation in float32

```python
# encode.py:218        when storing training data
pieces.append(reduced.astype(np.float16))
# evaluate.py:434      when built during evaluation
tokens[slot, 0, :count] = torch.from_numpy(reduced)   # float32
```

The policy trains on tokens rounded to float16 but sees unrounded values at evaluation.

- The relative error is about 10^-3 and **applies equally to both conditions**, so the comparison is not distorted.
- But it breaks the premise that "training and evaluation use the same representation".

**Fix (implemented 2026-09-10).**

- `STORE_DTYPE` moved to one place, `vlm_features.py`. Before, the same value was written twice, in `encode.py` and in `figure_encode.py`.
- Evaluation rollouts now round with the same constant.
- No re-encoding is needed; only the evaluation has to be rerun.

**But the default is off (`--match-train-precision`).**

- Every success rate reported so far (image 25.2 %, C3 13.6 %, C3′ 15.2 %, CoT 60.2 %) came out without rounding.
- Turning it on for new evaluations would mix this fix into the recipe effect.
- That would be the same kind of mistake as Appendix X, which changed width and depth at once and needed two more runs.

**When to turn it on.** When a whole batch of runs to be compared with each other is run with it on.

- One comparison is needed first: re-evaluate an existing checkpoint (e.g. `stageB_image`, 25.2 %) with it on, and see whether the total is the same within noise.
- In Appendix V.10 the trajectories diverged even with inputs matching to 2.4e-7, yet the totals agreed within 1.0σ.
- So the totals are expected to survive a 1e-3 perturbation too, but this has not been measured.

**Comparison result (2026-09-13, job 15850).** `stageB_image` was re-evaluated with rounding on, on the same 500 episodes: **27.4 % vs 25.2 %, +2.2 %p, 0.8σ** — not distinguishable.

- float16 rounding does not move the total, so every number so far stays valid.
- Later runs can be run with it on and still be compared with the past.

## Z.3 PyTorch runs in JIT fallback on the 5090

```
torch 2.2.0, CUDA build 11.8  →  no sm_120 kernels
```

An episode takes 137 s on a 3090 and 177 s on a 4090, but **423–582 s on a 5090**. In the figure encoding too, the 5090 ran at 0.78 frames/s and the 3090 at 3.05. That was put down to a difference in prompt length at the time, **wrongly**.

**Fix.** Install torch 2.7 + cu128 in a separate environment.

- habitat-sim 0.3.3 is tied to `torchvision 0.17.0 py39_cu118`, so it needs a rebuild or careful version matching.
- **Keep the existing environment.** In the new one, first evaluate one scene with the same checkpoint and check that the success rate matches.
- If it does not match, first establish whether the version or a mistake is to blame.

The right time to switch is when all three conditions (image / cot / no-cot) are **rerun in the new environment**. Switching now would put the image encoder's 25.2 % on a different arithmetic footing.

## Z.4 What was fixed

The inequalities in `evaluate.check_success_against_habitat` were `<` on one side and `<=` on the other.

- It is comparison code, not scoring, and the chance of hitting the boundary exactly is zero, so it had no effect.
- But it weakens what the comparison means, so both sides are now `<=`.

## Z.5 What was checked and found fine

| Item | Confirmed |
|---|---|
| Policy input at evaluation | only tokens, position, compass, previous action, goal one-hot. No privileged information |
| Success check | `stopped and distance <= 0.1m`. Success requires pressing STOP; running out the 500 steps is a failure |
| Distance to the goal | `MultiGoalShortestPath` = minimum over all viewpoints. Same as habitat-lab |
| Navmesh | radius 0.18 / height 0.88 / climb 0.2 / slope 45 / static objects excluded — **exactly habitat-lab's defaults**, and habitat-lab also recomputes by default |
| Training / evaluation scenes | 80 vs 20, 0 overlap |
| Representation assembly | `encode.py` and `evaluate.py` use the same formula and the same basis file |
| Observation–action alignment | both replay and evaluation record the observation before the action |
| Loss masking | padding steps are excluded by selection (not multiplication by 0), and the sum is divided by the number of valid steps |
| Object indices | defined in one place, `dataset.py`, and imported by evaluation |
| Subsampling rule | stride 10 per (scene×object) group → 7,824 trajectories / 1.22M steps (paper 7,550 / 1.1M) |
| Evaluation subsample | median distance 6.09 m vs 6.02 m overall; same object proportions |
| `pca.py` | float64 accumulation, symmetric eigendecomposition, descending order. encode and evaluate load the same basis |
| `attention.py` | not imported by training or evaluation |

---

# Appendix Y. Why our numbers are twice the paper's (unresolved)

```
paper  PR2L(CoT) 41.9 %   image encoder 11.6 %   ratio 3.6×
ours   CoT       64.3 %*  image encoder 25.2 %   ratio 2.6×
                 * provisional, 227/500
```

**The key point is that both conditions rose together.** Had only one risen, our PR2L implementation would have gone wrong in its own favour. But the baseline also rose 2.2×, which points to a factor acting on both sides.

## Y.1 What has been ruled out

| Candidate | How it was ruled out |
|---|---|
| The evaluation sample was easy | median distance 6.09 m for the 500, 6.02 m for all 2,000. Object proportions identical to the percent |
| The evaluation environment was lenient | the navmesh settings match habitat-lab's defaults exactly, and habitat-lab also recomputes by default |
| The success check was loose | compared with habitat-lab at 362 positions: max error 0.000e+00 m, 0 disagreements. Success requires pressing STOP |
| Training scenes leaked in | the 80 training scenes and 20 evaluation scenes do not overlap |
| The policy saw privileged information | evaluation input is only tokens, position, compass, previous action, goal one-hot |
| Constraints the paper states | a tenth of the data, 40 epochs, no augmentation, trajectory-level batches — **we followed all of them** |

## Y.2 The replay-quality hypothesis — weaker than first thought

Without recomputing the navmesh, the rate of ending within 0.1 m of the goal falls to 7.5 %. On that basis we wrote that "92.5 % of the demonstrations are broken". **That reading was wrong.**

| | Shipped navmesh |
|---|---|
| Single forward step accurate | 79.7 % |
| Turn left / right | 98.8 % / 99.7 % |
| Median accumulated trajectory error | **0.173 m** |

The success radius is 0.1 m, so **a shift of just 17 cm always counts as failure**.

- 7.5 % measures how often trajectories pass a narrow gate, not whether the observation–action correspondence broke down.
- If 80 % of forward steps and 99 % of turns are accurate data, "go forward when you see a corridor" is still mostly learned.

It is still a factor pushing one way, but **not enough to explain a factor of two on its own**.

## Y.3 Remaining candidates

**(1) Policy implementation details.**

- Values the paper does not give were taken from PIRLNav: LSTM 2048×2 layers, side-input embeddings of 32, 1 attention head.
- The paper says only "the same LSTM as [43]".
- If these values differ, performance differs, and **it acts equally on both conditions**, which fits the observed pattern.

**(2) The paper's policy may have been undertrained.**

- The paper does not report training accuracy.
- Ours at 40 epochs is 91.9 % for CoT and 92.9 % for the image encoder.
- There is no way to know whether the paper reached the same level.

**(3) Replay quality** (weakened in Y.2).

## Y.4 The experiment that settles it

**Retrain the image encoder on data rendered without recomputing the navmesh.**

- If it lands near 11.6 % → replay quality is the cause; the hypothesis is confirmed.
- If it stays in the 20s → replay is not the cause; move on to (1) and (2).

Either outcome teaches something. Cost: 12 hours of rendering + 7 of training + 1 of evaluation.

---

# Appendix X. The capacity hypothesis and an experiment to refute it (design only, not run)

## X.1 Hypothesis

Our policy is larger than the paper's, and that is why our success rate is twice as high.

- It is neither an information leak nor an implementation error; we simply put a **bigger network** on the same data and the same information.
- It acts equally on both conditions (CoT and image encoder), which fits the observed pattern: both rose 2.2×.

## X.1a "Policy capacity" is in effect one number: the LSTM width (measured, 2026-08-28)

Counting parameters per module makes clear where there is anything to vary.

```
memory  (LSTM 2048 x 2 layers)               59,801,600    75.8%
summary (Transformer + CLS)                  19,038,208    24.1%
action  (4-way head)                              8,196     0.0%
side    (position, compass, prev action, goal)      544     0.0%
──────────────────────────────────────────────────────────────
total                                        78,848,548
```

**Three quarters of the policy is the single LSTM.**

- The side-input embeddings have 544 parameters, which rounds to 0.
- So of the "three unsettled values" in X.2, the embedding width (32) is not at a scale that could move the success rate.
- Reducing it to 16 in run S simplifies the experiment; it does not test that value.

So the variable this experiment actually varies is **the LSTM width and depth**, and criteria (1) and (2) should be read as statements about that.

## X.2 What the paper states and what it does not

**There is neither a table nor code describing the Habitat policy architecture.**

- Of the 8 tables, only Table 3 (results) and Table 4 (CoT examples) concern Habitat.
- Tables 6 and 7 and Listing 1 are all for Minecraft (Table 7 is titled "All policy hyperparameters for all **Minecraft** tasks").

The LSTM is mentioned in a single sentence of main text 4.2:

> "We adopt **the same LSTM-based recurrent architecture used by that work** [Majumdar et al.], but replace the image embeddings with a learned Transformer layer..."

Neither width nor depth is given. Appendix C.2 item 3 only reconfirms that recurrence exists: "hidden states for the RNN portion of our policy".

So our values were obtained by tracing back two steps:

```
PR2L paper "the same LSTM as [43]"  →  VC-1 (Majumdar)  →  PIRLNav  →  LSTM 2048 × 2 layers
```

**Correction (2026-09-03, after reading the VC-1 original).** This chain is only half true. Reading VC-1 showed:

* **The depth of 2 is traced.** Appendix A.2 states it directly — "for use by the policy layers, which is **a 2-layer LSTM for navigation** and a 2-layer GRU for manipulation".
* **The width of 2048 is an inference.**
  - VC-1 gives no width anywhere; neither `2048` nor the words "hidden size" appear.
  - **VC-1 does not cite PIRLNav as the source of its architecture.** PIRLNav [47] appears once, as the source of the "best prior result" on ObjectNav (70.4 %). For the demonstration data, VC-1 cites Habitat-Web [62].
  - Same authors, same data, same task: it was a reasonable place to look. But **we took the value from a similar work rather than following a citation**.

**This changes how the capacity experiment is read.**

```
L  2048x2   depth stated in the paper, width inferred
W  2048x1   departs from the depth of 2 VC-1 states
N   512x2   keeps the depth, shrinks only the width   <- the reduction closest to the paper's evidence
S   512x1   departs on both width and depth           <- the run that decided the verdict
```

**S, the run that decided the verdict, is the one that breaks VC-1's stated 2 layers.**

- For the claim "the paper may have used this size", **N (512x2) is a more defensible candidate** than S.
- So of the two runs added later, W and N, N is worth more than first thought.

**One piece of circumstantial evidence.**

- The same paper's Minecraft policy (Listing 1) has no recurrent layer at all: `action_fc` follows the summary Transformer directly, and Table 7's MLP is 1 hidden layer × 128.
- The authors' interest is in "a good representation makes a small policy enough", so they do not seem inclined to use large policy networks.
- Habitat is said to follow the VC-1 line, so this cannot be carried over directly. But it remains possible that we took the upper end.

There are three unsettled values, and **all three act equally on both conditions**:

- the LSTM width and depth;
- the side-input embedding width (32);
- the number of attention heads (only this one is confirmed, by the second argument of Listing 1).

## X.3 Design

**Run it on the image-encoder condition**, for three reasons.

1. Its gap (11.6 → 25.2 %) is the only one that a VLM checkpoint variant cannot explain; that path passes through neither the projector nor the language model.
2. Its tokens are already stored, so **no re-encoding is needed; only the policy changes.**
3. The data is 80 GB, which fits in the node's page cache, so epochs are fast (unlike CoT's 365 GB).

| Run | LSTM | Side embedding | Note |
|---|---|---|---|
| **L** | 2048 × 2 layers | 32 | current. **25.2 % already exists** |
| **M** | 1024 × 2 layers | 32 | middle |
| **S** | 512 × 1 layer | 16 | smaller than any reasonable reading |
| **XS** | no recurrence | 16 | Listing 1 form — summary straight to action |
| **L′** | 2048 × 2 layers | 32 | **L rerun with a different initialisation seed** |

**Without L′ the experiment does not stand.** Otherwise there is no telling whether a difference between L and S comes from capacity or from initialisation luck.

Everything else is held fixed: same data, 40 epochs, lr 1e-4, same schedule, same loss weights.

## X.4 Criteria (fixed before running)

```
(1) L, M and S fall within ±3 %p of each other
    → capacity does not drive success in this range
    → whatever size the paper used, it cannot produce 11.6 %. Hypothesis rejected

(2) S drops to 12–16 %
    → capacity is a live explanation, and the number of %p of the gap it covers comes out

(3) |L − L′| is as large as |L − S|
    → underpowered. (1) and (2) cannot be read before more seeds are run
```

**(3) must be checked first for (1) and (2) to mean anything.**

XS is expected to drop a lot, because it cannot remember the past in an exploration task. That is useful in itself: it gives a lower bound on how much recurrence contributes to success.

## X.5 Power and cost

The standard error at 500 episodes is ±1.9 %p, and the difference to resolve (13.6 %p) is 7 times that. Cutting to 250 episodes (±2.7 %p) still leaves 5 times, which is enough.

```
training    4 runs (M, S, XS, L′) × about 6 h  →  6 h on 4 GPUs in parallel
evaluation  4 runs × 500 episodes (sharded)    →  about 1 h
total       about 7 h
```

**A cheap pre-check.** Run S for only 10 epochs and compare its training-accuracy trajectory with L's first 10 epochs (1.5 hours). If it tracks closely, that is weak evidence that capacity does not limit fitting in this range.

## X.6 Code changes needed (about 20 lines, not yet done)

`LSTM_HIDDEN`, `LSTM_LAYERS` and `SIDE_EMBED_DIM` in `policy.py` are module constants.

- They must become constructor arguments and CLI flags, and **must be saved in the checkpoint**.
- `evaluate.py` rebuilds the policy from the checkpoint. Without the saved values, evaluation would build a different size and fail to load the weights.

```python
payload = {..., "lstm_hidden": ..., "lstm_layers": ..., "side_dim": ...}
```

## X.7 A confound to acknowledge

A smaller network may have a different optimal learning rate, and fixing the learning rate disadvantages S.

- But the proposition under test is **"if the paper had used a small network with the same recipe"**, so fixing the recipe is right.
- Only if (2) comes out do we need to separate "capacity or learning rate?".

---

# Appendix W. Validating our results (design only, not run)

Appendices X and Y ask "why do we differ from the paper?". This appendix asks a different question: **how do we show that nothing in our implementation is wrong, and the policy simply navigates well under the same conditions?**

So far, most of the checks have been **our code checking our code**.

- The success check was compared with habitat-lab, but that covered only the distance computation.
- The rollout loop, pose restoration, episode termination and batching are all ours.

Below are tests that break that chain from outside. They are **designed as attempts to refute, not to confirm a pass**, and their criteria are fixed before running.

## W.1 Experiment 1-A — run the policy inside habitat-lab's environment ★ top priority

Roll out the same policy with habitat-lab's `Env`, without `evaluate.py`.

```
habitat-lab provides                         we provide
observations (rgb, gps, compass, objectgoal) VLM encoding + policy forward
episode progress and termination             one action
success check (Success measure)
```

All that remains of our code is **the part that builds the representation and chooses the action**; the rest becomes the standard implementation.

**Criterion (revised 2026-08-28).** The two loops' success rates agree **within ±3 %p** over **all 2,000** validation episodes.

The original criterion was "within ±3 %p on the same 100 episodes", and **it was wrong**.

- It assumed episodes could be compared in pairs, which does not hold in a closed loop.
- As the diagnosis (V.9) showed, given the same input, a 1e-4 logit difference at some step flips the argmax. From that moment the agent goes somewhere else and every observation differs.
- That is what produced 380 vs 202 steps and 500 vs 117 steps in the 6-episode preliminary run.
- **Requiring individual episodes to agree on success or failure was impossible in principle.**

The statement that does hold: if the policy and the environment are the same, then even if the paths all differ, **the expected success rate must be the same**. A difference is a bias in the loop.

Without pairing, more samples are needed:

```
n=100    ±4.3 %p   larger than the ±3 %p criterion, so it cannot decide pass or fail
n=500    ±1.9 %p
n=2000   ±1.0 %p
```

The condition is the **image encoder**.

- habitat-lab hands over episodes one at a time. With CoT, the batch composition would necessarily differ from our loop, and the sampling divergence shown by 3-A would enter the compared numbers.
- The image encoder has no generation, so it has no such confound.
- What is under test (rollout, termination, scoring) is shared code regardless of condition.

**Cost**: a wrapper of about 200 lines (written) + a 2,000-episode run. **If it passes, the objection "it is high because the evaluation is lenient" is closed at once for every number in this project.**

## W.2 Experiment 1-B — a random-action policy

Roll out 500 episodes with an untrained policy that draws the four actions uniformly.

**Criterion**: **below 1 %**. Above 3 % would mean the task or the scoring is loose.

**Cost**: 30 minutes, almost no GPU.

## W.3 Experiment 1-C — determinism and batch equivalence

(a) Run the same evaluation twice and check that **per-episode success is exactly identical**. (b) Check that `--parallel 1` and `--parallel 8` give **the same set of successes**.

**Criterion**: exact agreement.

- A single difference would mean a problem with simulator sharing (episodes taking turns setting and restoring poses).
- The design rests on the premise that habitat is deterministic (Appendix C.1), so this tests that premise directly.

**Cost**: 1.5 hours.

## W.4 Experiment 2-A — scramble the visual input ★

During evaluation, feed **episode B's frames to the policy running episode A**. Leave position, compass, previous action and goal as they are.

**Criterion**: success with scrambled vision **must equal the zero-token floor**. If it is clearly higher, the policy uses vision not for its content but for incidental signals (token count, length and the like).

**Cost**: 5 lines of code + 1 hour. **Cheap and decisive.**

## W.5 Experiment 2-B — cut the side inputs one at a time

During evaluation, set gps / compass / previous action / goal one-hot to zero, one at a time, and look at success.

**Criterion**: **cutting the goal one-hot must cause a large drop.** If it does not, the policy is not looking at the goal, and the claim "it finds the specified object" does not hold.

**Cost**: 4 runs × 1 hour, parallelisable.

## W.6 Experiment 3-A — training and evaluation representations are identical ★

**Re-encode one training trajectory through `evaluate.py`'s path** and compare with the stored tokens.

**Criterion**: agreement within float16 rounding. Where they disagree is where the two paths diverge.

**This single test checks encoding, PCA and the storage format at once.** It also quantifies the float16 (training) / float32 (evaluation) mismatch found earlier (Appendix Z.2).

**Cost**: 30 minutes.

## W.7 Experiment 5-A — are the two conditions' training sets literally the same?

Check that the two conditions' **sets of episode ids match exactly**. After the 261-duplicate incident (before Appendix Z) the step counts were matched, but **the id sets themselves were never compared**.

**Cost**: 5 minutes.

## W.8 Experiment 5-B — are the policy parameter counts the same apart from the input projection?

```
CoT             Linear(2048, 1024) + the rest
image encoder   Linear(2176, 1024) + the rest
```

**Criterion**: the difference is exactly `(2176 − 2048) × 1024 = 131,072`.

**Cost**: 2 minutes.

## W.9 Priority

| | Experiment | What it tries to break | Cost |
|---|---|---|---|
| ★1 | 1-A habitat-lab environment | "the evaluation loop is lenient" | 100-line wrapper + 2h |
| ★2 | 2-A scrambled vision | "it succeeds without using vision" | 5 lines + 1h |
| ★3 | 3-A representation identity | "training and evaluation see different things" | 30 min |
| 4 | 1-B random policy | "the task is loose" | 30 min |
| 5 | 2-B cutting side inputs | "it ignores the goal" | 4h (parallel) |
| 6 | 5-A, 5-B condition identity | "the comparison is unfair" | 10 min |
| 7 | 1-C determinism and batching | "the evaluation is unstable" | 1.5h |

**The top three (about 4 hours) carry most of the claim.** 5-A and 5-B take 10 minutes and can be slotted in at any time.

**The order is decided after seeing the zero-token control**, because 2-A's criterion is that floor value.

---

# Appendix V. Results of the Appendix W experiments (2026-08-26)

The design is in Appendix W. Only **what was actually run and the numbers it produced** are recorded here.

## V.0 The order was changed from W.9 — why

W.9 put 1-A at ★1. When work started, a constraint surfaced:

- **the BOS fix (Z.1) was already in the code**;
- **every stored embedding and checkpoint predated the fix**.

Running the experiments that do VLM encoding (1-A, 2-A, 2-B, 3-A) as they were would feed the fixed representation to a pre-fix policy. If the results got worse, the cause could not be separated. That is exactly the situation Z.1 warns about: "do not create an in-between state".

Rather than reverting or re-encoding (21 hours), **we added a switch**:

```python
# vlm_features.py
LEGACY_BOS = os.environ.get("PR2L_LEGACY_BOS", "") == "1"
```

The default is the fixed version; only when the switch is on does the old slicing come back. This gives two things:

1. the validation experiments run on the distribution the checkpoints were actually trained on;
2. the difference between the two versions can be measured separately.

The new order: **5-A, 5-B → 3-A → 1-B → (zero tokens) → 2-A → 1-A → 2-B, 1-C.**

- 3-A moved up because it also checks that the switch is correct.
- 1-A moved down because it alone needs 100 lines of new code, so its design depends on the earlier results.
- The order of importance is unchanged.

## V.1 5-A and 5-B pass (`validate_conditions.py`)

```
5-A  CoT    trajectories 7824 | unique 7824 | steps 1,219,318
     image  trajectories 7824 | unique 7824 | steps 1,219,318
     set differences 0 / 0 | of 7824 shared, 0 differ in length       pass

5-B  width 2048 → 78,717,476 | width 2176 → 78,848,548
     1 tensor differs in shape: summary.project.weight (1024,2048) vs (1024,2176)
     difference 131,072 = (2176-2048) x 1024                          pass
```

After the 261-duplicate incident the step totals had been matched, but **the id sets had never been compared**.

- In fact not one differs, and even the lengths match, so the two conditions saw the same replays.
- 5-B compared not only the parameter count but the full set of names and every tensor's shape, because matching counts could hide two differences that cancel.

## V.2 1-B passes — the random policy scores 0.0 %

```
500 episodes  success 0.0%  SPL 0.000  stopped by itself 100.0%  (134 s)
all 6 objects 0.0% | all 3 distance bins 0.0%
```

It passes the below-1 % criterion by a wide margin.

- With uniform draws, STOP comes with probability 1/4 at every step, so the agent stops after 4 steps on average.
- What this control really asks is **"does stopping near the start succeed?"**, and the answer was no all 500 times.
- The smallest starting-distance bin of the validation set is 2–4 m, so this is expected, but it is only confirmed once checked.

No checkpoint is read (`evaluate.py --random-actions`). A floor that only holds when a trained artifact exists is not a floor.

## V.3 3-A — the chain is clean, but the batch-independence claim is refuted

The first run (job 10754) compared the stored and re-encoded tokens as a whole, and 4 of 12 disagreed.

- It could not be told whether that was a defect in the chain or sampling noise.
- The token sequence is `[16 pooled visual][18 question][32–48 generated]`, and **sampling cannot touch the first 34**.
- So the comparison was split into four parts and rerun (job 10756).

| | What was compared | Result |
|---|---|---|
| (a) | stored vs re-encoded, **deterministic block only** | shapes 12/12 agree, cosine ≥ 0.99973, max relative 2.57e-02 |
| (b) | stored vs re-encoded, whole sequence | shapes 9/12; 3 with a different generation length |
| (c) | **the same batch twice** | **relative 0.00e+00, 12/12 identical** |
| (d) | batch of 4 vs one at a time | shapes 8/12; 4 generations diverged, the rest also moved by ~1e-3 |

**(c) is the key.** With the same batch, the pipeline reproduces bit for bit. Our code has no wobble such as order dependence or uninitialised state.

**(d) settles the cause: changing the batch composition makes the outputs diverge.**

- The random sequence itself is batch-independent, since each frame has its own generator. **But the logits those random draws compete against are not.**
- A different batch shape selects different kernels, and half-precision results move in the last digit.
- When a token near a probability boundary falls the other way, everything after it diverges.

So the disagreement in (b) is sampling noise, not a defect in the chain. (a) supports this.

- The deterministic block has 12/12 matching shapes, and its cosine never drops below 0.9997.
- So the image transform, layer slice, pooling, PCA basis and stored dtype produce the same thing on both paths.

**But (a) exceeded the 5e-3 threshold fixed in advance in 2 cases, and that is not a pass.**

- When the threshold was set, only the rounding from float16 storage was counted. **We left out that the half-precision forward pass is sensitive to batch shape.**
- (d) measures that separately: 1e-3 to 3.6e-3. With storage rounding on top, 2.57e-02 is possible.
- The threshold was set wrongly; the result did not pass it.
- Until a new threshold is set and the test rerun, 3-A stands as **"structure verified, numeric criterion not met"**.

**There is no effect on the success rate.**

- The paper says to sample at temperature 0.4, so the representation of a frame is a random variable to begin with.
- Training receives one draw and evaluation another draw from the same distribution; neither side is favoured.
- If anything, the mismatch pushes performance down.

**The documentation in `vlm_features.py` was corrected.** The sentence "each frame draws from its own generator, so the answer is the same however the work is split" is refuted. Only "the random sequence is batch-independent" is true.

## V.4 Quantifying Z.1 — the BOS fix changes the representation a lot

The same frames with the same seeds were encoded with the legacy and fixed versions, comparing **the deterministic block only**.

```
cosine  0.718 to 0.795  (12 frames, minimum 0.718290)
```

The structure explains it.

- Of the 34–37 rows of the deterministic block, the 17 question rows are shared by both versions.
- **All 16 pooled visual rows and 1 boundary row change.** So half of the block changes.
- Over the whole sequence (generation included), about 20 % changes, giving a cosine of 0.82.

**This is the number to justify re-encoding (13h) + retraining (7h) + re-evaluation (1h).**

- A cosine of 0.72 is not negligible.
- But the direction still **lowers** performance (it averages patches that are not spatial neighbours).
- So it is not a candidate for why our success rate is above the paper's.

## V.5 Not yet done

2-A (scrambled vision) waits for the zero-token floor. **Its criterion needs adjusting.**

- At epoch 17 the zero-token training predicts stop only 0.1–0.3 % of the time, so the floor is likely to be structurally 0 %.
- Then "scrambled ≈ floor" would be true almost automatically, and the test would be powerless.
- We use **the distribution of final geodesic distances** as the main measure instead of success.

1-A, 2-B and 1-C come after that. 1-A must be run with the legacy switch on.

## V.6 The zero-token control — the floor is 3.4 % (2026-08-26)

```
500 episodes  success 3.4%  SPL 0.015  stopped by itself 23.2%

by object                    by starting distance
  chair       9.3%           2-4 m   111 episodes   12.6%
  plant       4.8%           4-6 m   133 episodes    2.3%
  sofa        4.3%           6+  m   256 episodes    0.0%
  bed         1.9%
  toilet      0.0%
  tv_monitor  0.0%
```

**The prediction made during training was wrong.**

- Seeing stop predicted 0.8 % of the time at epoch 19, we wrote: "by epoch 40 it will be effectively 0, so success will be structurally 0 %".
- But stopping rose further over the remaining 20 epochs, reaching 23.2 % self-stops.
- Extrapolating the final value from the early slope of the stop rate was a stretch.

**The 3.4 % comes from distance**: 12.6 % at 2–4 m, exactly 0.0 % at 6 m or more.

- Without vision there is nothing to choose a direction by, so the agent wanders and occasionally stops.
- If the goal is close it may stop inside the radius by chance; if far, it never does.
- The objects show the same thing: chair 9.3 % (found anywhere in a house) vs toilet and TV 0.0 % (only in particular rooms).

**Four points now line up.**

```
random actions   0.0 %   the floor of the task itself
zero tokens      3.4 %   only position, compass, previous action, goal
image encoder   25.2 %
PR2L (CoT)      60.2 %
```

The **56.8 %p between CoT and zero tokens is what the VLM representation earns.** Side inputs alone reach only 3.4 %, so the objection "success comes from position and compass, not the representation" is closed.

**2-A's criterion is settled.** Earlier we worried the floor would be pressed to 0 % and proposed geodesic distance as the main measure, but that is no longer necessary. The policy with scrambled vision:

- **near 3.4 %, with a similar distance profile (12.6 / 2.3 / 0.0)** → pass;
- **clearly higher** → the policy uses vision not for its content but for incidental signals (such as the token count).

We keep looking at the three per-distance values together rather than one success rate. A matching total with a different profile would mean it succeeds in a different way.

## V.7 Learning curves — degree of convergence is not the cause (2026-08-28)

Of the four points the advisor raised, this addresses **"did ours simply converge better?"**. Intermediate checkpoints, saved every 10 epochs and never used, were rolled out. No training was done.

```
CoT (200 episodes)                    image encoder (500 episodes)
      success  self-stop  vs paper           success  self-stop  vs paper
ep10   46.5%    53.0%     1.11×      ep10    14.0%    53.6%     1.21×
ep20   60.5%    72.5%     1.44×      ep20    20.2%    63.4%     1.74×
ep30   62.0%    74.0%     1.48×      ep30    25.2%    69.6%     2.17×
ep40   62.0%    71.0%     1.48×      ep40    25.2%    76.4%     2.17×
paper  41.9%                         paper   11.6%
```

**Epoch 10 is decisive.**

```
              our epoch 10   paper epoch 40   difference   combined standard error
CoT             46.5%           41.9%          +4.6%p      3.7%p  (1.2σ)
image           14.0%           11.6%          +2.4%p      1.7%p  (1.4σ)
```

**A quarter of the way through our training, we are statistically indistinguishable from the paper's final value.**

- The paper also says it trained for 40 epochs. With the same training length, "ours is higher because we trained longer" does not hold.
- Nor did more training buy anything. Our curves saturate at epoch 20 for CoT and epoch 30 for image. Over those stretches training accuracy rises 89.3 → 95.2 % while success does not move.

**A limitation to state honestly.**

- This experiment cannot distinguish "the paper's curve has the same shape as ours but sits lower" from "the shape itself differs".
- Optimisation details such as the learning-rate schedule or batch size can change the curve's shape, and that possibility stays open.
- What is ruled out is **training length**, not optimisation in general.

**An aside.** In both conditions only self-stopping keeps rising late in training while success is flat (image: 69.6 → 76.4 % self-stops with no change in success). The ability to imitate when people stop and the ability to reach the goal separate late in training.

**Handling of the subset.**

- `stratified_subset` does not nest: it calls the same random generator with different sizes, so the 200 are not a subset of the 500.
- Left as it was, only the last point of the curve would have been measured on different episodes, and the differences between points would not be a convergence effect.
- `evaluate.py --episode-ids` and `pick_subset.py` were added. They **pick 200 from the finished 500, keeping the object proportions**, and name them explicitly.
- The epoch-40 value was recomputed on those 200 (60.2 % on 500 → 62.0 % on 200).

## V.8 The image encoder on all 2,000 episodes — the subset was representative (2026-08-28)

This closes the episode-count part of **"the full validation set, as in the paper"**, the first item the advisor named. The image encoder does no generation, so it takes 8.4 s per episode; 2,000 finish in an hour on 4 shards.

```
              500      2000     difference
overall       25.2%    24.2%    -1.0%p
SPL           0.110    0.108
self-stop     76.4%    78.0%

by object     500      2000            by distance   2000     episodes
  chair       29.0%    30.4%           2-4 m        36.1%     443
  sofa        25.5%    28.2%           4-6 m        29.8%     553
  bed         25.9%    26.1%           6+  m        15.8%    1004
  toilet      24.0%    21.6%
  plant       23.8%    19.0%
  tv_monitor  20.0%    11.7%   <- 8.3%p drop
paper          11.6%
```

**The 1.0 %p difference is within the standard error of 500 (±1.9 %p).** The ratio to the paper also barely moves, from 2.17× to 2.09×. **Evaluation sample size is not the cause of the gap.**

**The per-object numbers, however, differ.**

- `tv_monitor` dropped from 20.0 to 11.7 %. With only 70 episodes among the 500, it was overestimated (281 among the 2,000).
- `plant` has only 84 even among the 2,000, so it is still unstable.
- **The overall success rate was fine at 500, but per-object numbers wobble where samples are few.** That caveat belongs on any per-object number quoted from now on.

**Not yet closed.**

- The advisor asked for "the habitat-lab standard evaluation path + the full validation set", and only the second part is closed here.
- The evaluation loop is still ours; that is experiment 1-A's job.
- CoT on all 2,000 takes about 150 s per episode, 83 GPU-hours, so it should run together with 1-A in one go.

## V.9 1-A preliminary run and diagnosis — no systematic bias in our loop (2026-08-28)

`validate_env.py` rolled out the same image-encoder checkpoint inside habitat-lab's `Env`.

**In a 6-episode preliminary run, success split 16.7 % vs 33.3 %.**

- Six episodes are not a sample: one episode is 16.7 %p, so the number itself means nothing.
- What meant something was **the step counts**. From the same starting poses, the same policy went 380 vs 202 and 500 vs 117 steps.
- It was the driving that diverged, not the scoring.

Two explanations were possible, calling for opposite responses:

1. the two loops feed the policy different things — a bug;
2. they feed the same thing, but argmax flips and the closed loop amplifies it — not a bug.

**We separated them by tying the action sequence** (`diagnose_env.py`). Record the action sequence habitat-lab produced freely, and have our loop replay it exactly. The action history is then forced to be the same, so any observation difference is a difference between the loops.

```
steps 0–29   rgb fingerprint matches 30/30
             gps difference      max 2.38e-07
             compass difference  max 1.19e-07
             max logit difference exactly 0.00e+00 in 29 of 30 (1e-4 once)
             actions             30/30 match
```

**There is no systematic difference.**

- The two simulators render the same image pixel for pixel.
- Our reimplementation of `episodic_pose` matches habitat's sensors within float32 precision.
- The same input gives the same logits.
- Our non-standard structure, where several episodes share one simulator and set and restore poses, is indistinguishable from the standard in pose restoration and rendering.

So the preliminary difference is **closed-loop amplification**.

- At step 2 the logits differed by 1e-4. If the top two actions were close there, argmax flipped, and every observation after that differs.
- This is the same mechanism as in 3-A: there sampling amplified it, here the closed loop does.

**An aside.** Only on the habitat-lab side does `SemanticScene.cpp: SSD Load Failure` appear (`.basis.scn`).

- Our `make_sim` does not request semantic annotations, so it does not appear there.
- The rgb matched 30/30, so rendering is unaffected.
- Goals are given as viewpoints in the episode file, so scoring is unaffected too.

**The smoke test paid for itself.** In three runs of 6 episodes it caught two errors that would have wasted time on 2,000:

- hydra parsed the `{split}` braces in `data_path` as syntax;
- habitat-lab renumbered `episode_id` as 0, 1, 2, …, so `episode_uid` differed between the two sides (none of 495 matched).

The second was a design mistake.

- `episode_uid` was created because the original `episode_id` could not serve as an identifier, yet that useless half was kept inside the name.
- It was changed to link by the starting-pose hash alone (`pose_key`).

## V.10 1-A passes — the evaluation loop has no bias (2026-09-02)

The same image-encoder checkpoint was rolled out inside habitat-lab's `Env` on all 2,000 validation episodes: 4 shards, 0 duplicates.

```
habitat-lab standard environment   25.6 %   SPL 0.112
our evaluation loop                24.2 %   SPL 0.108
difference                        +1.4 %p   combined standard error ±1.4 %p  (1.0σ)   pass (tolerance ±3 %p)
```

**Not only do the totals match; the structure is the same.**

```
              lab    ours   diff              lab    ours   diff
  chair      35.0   30.4   +4.6      2-4 m   37.7   36.1   +1.6
  sofa       29.5   28.2   +1.3      4-6 m   32.5   29.8   +2.7
  bed        28.4   26.1   +2.3      6+  m   16.4   15.8   +0.6
  toilet     20.9   21.6   -0.7
  plant      17.9   19.0   -1.1
  tv_monitor 10.7   11.7   -1.0
```

- The ranking of objects is identical, and so is the shape of the collapse with distance.
- The differences scatter both ways, from +4.6 to −1.1, so this is sampling fluctuation, not systematic bias.

**The explanation "it is high because the evaluation loop is lenient" is closed for every number in this project.** Everything that existed only in our loop was swapped for the standard, and the same value came out within 1.0σ:

- several episodes sharing one simulator and setting and restoring poses;
- termination at 500 steps;
- the reimplemented `episodic_pose`;
- the SPL computation.

### Two things fixed during the run

**The depth sensor was turned off.** At first we wrote "accepting the stock configuration as is is the point of this experiment" and left `rgbd_agent` as it was. **That was a wrong call.**

- The paper's Appendix C.1 explicitly excludes depth, and our `make_sim` has no depth sensor.
- Leaving it on would make habitat-lab's side **differ from both sides of the comparison**: we were adding a rendering difference to an experiment that measures a loop difference.
- Success, SPL and DistanceToGoal are computed from poses and the pathfinder, so the measurements do not move.

**The thread count was matched to the request.**

- `--cpus-per-task=8` enforced nothing, so torch took 16/32 threads based on the node size.
- Four shards on one node competed for 48 cores with 248 threads.

```
                per episode     runnable r      idle    GPU
before          20.8–31.2 s     97 / 48 cores    0%     5–19%
after           10.7–11.9 s     32 / 48 cores   33%    19–34%
```

**2.2× faster** (3–4.5 hours → 1 hour 34 minutes). Both fixes went in together, so their separate shares cannot be told apart.

- `OMP_NUM_THREADS=8` went into `slurm/validate_env.slurm`, and `torch.set_num_threads` into `validate_env.py`.
- The environment variable alone can be ignored once torch has initialised, so it is also pinned in code.

### Status against the advisor's advice

```
(1) standard evaluation path + full validation set   closed (V.8 + V.10)
(2) convergence at intermediate checkpoints           closed (V.7; already above the paper at epoch 10)
(3) policy memory size                                Appendix X, design only
(3) demonstration replay method                       Appendix Y.4, design only
```

**Both items named to do first are finished, and both came out "not the cause".**

# Appendix X-R. Results of the capacity experiment (2026-09-02)

The design is in Appendix X. In the image-encoder condition, only the recurrent size was changed and everything else held fixed. Each run trained for 40 epochs and was evaluated on the same 500 episodes.

```
              LSTM        parameters   success   std err   SPL     self-stop   vs paper
L  (seed 0)   2048x2      78,848,548   25.2%    ±1.94p    0.110    76.4%      2.17×
L' (seed 1)   2048x2      78,848,548   22.6%    ±1.87p    0.094    74.0%      1.95×
M             1024x2      36,360,740   19.2%    ±1.76p    0.088    57.6%      1.66×
S              512x1      22,321,428   13.0%    ±1.50p    0.056    57.8%      1.12×
XS        no recurrence   19,042,836    1.4%    ±0.53p    0.005    12.6%      0.12×
paper        unstated                  11.6%
```

## X-R.1 Verdict — criterion (2) met

```
seed |L - L'|          +2.6%p   ±2.70p   1.0σ    indistinguishable from noise
size |mean L - M|      +4.7%p   ±2.22p   2.1σ
size |mean L - S|     +10.9%p   ±2.02p   5.4σ
S - paper              +1.4%p   ±1.67p   0.8σ    indistinguishable
```

**(3) Power.** The size effect (10.9 %p) is **4.2×** the seed effect (2.6 %p). Pass.

**(2) Capacity is a live explanation.** S landed in the 12–16 % band, and its difference from the paper is 0.8σ, indistinguishable. **Recurrent size covers 10.9 %p of the 12.3 %p gap, 89 %.**

**What can be said.**

- Shrinking the recurrent size, which the paper does not state, within a plausible range reproduces the paper's number.
- Nothing else changed: same data, same 40 epochs, same learning rate and schedule, same loss weights.
- Our 2048x2 was obtained by tracing the paper's "the same LSTM as [43]" back two steps, through VC-1 to PIRLNav. Had the authors used something smaller, 11.6 % would follow naturally.

**What cannot be said.**

- This does not prove that the paper used 512x1; it only shows that such a size exists. The paper has no hyperparameter table and no code, so there is no way to check.
- The confound of Appendix X.7 also remains: a smaller network may suit a different learning rate, but we fixed the recipe.
  - The proposition tested is "if the paper used a small network **with the same recipe**", so fixing it is right.
  - Still, S's training accuracy of 76.1 % stays far below L's 95.2 %.
  - Whether the paper's policy was similarly underfit is unknown; the paper does not report training accuracy.

**This is the image-encoder condition.** The same logic probably applies to CoT, but that is **an inference, not a measurement**.

## X-R.2 The seed comparison exposed the experiment's limits

Without L′, with L alone, we would have declared |L − M| = 6.0 %p a capacity effect.

- In fact changing only the seed moves the result by 2.6 %p.
- Depending on which L M is compared with, the gap is 6.0 %p (2.3σ) or 3.4 %p (1.3σ).

**The power calculation in Appendix X.5 was partly wrong.** It said "the difference to resolve, 13.6 %p, is 7 standard errors, so 500 is enough".

- That holds for *whether S collapses to the paper's level* (5.4σ).
- It is not enough for *ranking L, M and S against each other*: adjacent sizes differ by about 5 %p, around 2σ.
- If adjacent comparisons are needed, they must be remeasured on 2,000 episodes.

## X-R.3 What recurrence contributes is a different kind of thing from what size contributes

```
shrink size 18×      25.2% -> 13.0%   (-12.2%p)
remove recurrence    13.0% ->  1.4%   (-11.6%p)
```

Self-stopping collapses from 57.8 % to 12.6 %.

- XS's **training** accuracy on stop was 77.5 %, almost the same as S (78.6 %), yet in unfamiliar buildings it cannot stop.
- When to stop depends on "what have I seen on the way here", which cannot be known without memory.

**One contrast is especially sharp.**

```
zero-token control   no vision + LSTM 2048x2      ->  3.4%
XS                   vision    + no recurrence    ->  1.4%
```

**A policy given full vision but no memory does worse than one given memory but no vision.** As the PCA figure of Appendix V.4 showed, the representation distinguishes rooms, but if it cannot be accumulated over time it loses much of its use.

## X-R.4 Things fixed during the run

**The sizes in `policy.py` became arguments.**

- `LSTM_HIDDEN`, `LSTM_LAYERS` and `SIDE_EMBED_DIM` were module constants.
- They are also saved in the checkpoint. `evaluate.py` rebuilds the policy from the checkpoint, and without them it would build the default size and fail to load the weights.
- `lstm_layers=0` builds no recurrence at all and connects the summary straight to the action head (the form of Listing 1).

**Copying in `stage_locally` was made atomic.**

- Four runs share one staging directory. `shutil.copyfile` wrote in place, and the skip test was "exists and the size matches".
- One run could see a file another was still filling as complete, read a truncated array for all 40 epochs, and never raise an exception.
- It now copies to a temporary name and moves it with `os.replace`.

**`evaluate.py` could not take a policy without recurrence.**

- The batched rollout splits the LSTM state per episode. XS returns `(logits, None)`, and it died trying to split `None`.
- The policy's forward pass alone had been tested beforehand, and `validate_env.py` handles one episode at a time, so `None` passed there.
- The cause: **we had not tested the point where the two evaluation paths diverge**.

## X-R.5 Node placement doubled training time

Sending the two small models to the nodes with less memory was a mistake.

```
              node         total   reading   compute
L' 2048x2   compute08     244s       2s      242s     memory 128 GB
M  1024x2   compute08     184s       7s      177s
S   512x1   compute10     503s     338s      166s     memory  64 GB
XS  512x0   compute10     532s     402s      130s
```

The embeddings are 80 GB.

- On compute08 they fit entirely in the page cache, and reading vanishes to 2–7 s.
- On compute10 they do not fit, so every epoch reads them again.
- **On compute alone S (166 s) is faster than L′ (242 s), yet its total is twice as long.**

When splitting the runs 2 and 2 to avoid CPU contention, we did not account for the two nodes differing twofold in memory.

## X-R.6 Checking against the VC-1 original (2026-09-03)

After the capacity experiment, we downloaded the VC-1 PDF ([arXiv:2303.18240](https://arxiv.org/abs/2303.18240)) to `docs/papers/VC1_arxiv_2303.18240.pdf` and checked, one by one, every value this project had set on its authority.

**Matches the original (Appendices A.2, A.3)**

```
AdamW, weight decay 1e-6        "we employed a weight decay of 10−6 ... with the AdamW optimizer"
400M / 25,000 / 512 env         "approximate total of 400 million steps, utilizing 25,000
                                 updates and 512 parallel environments"
mean 159 steps                  "an average of ∼159 steps per episode"        we measured 159.1
77k demos / 80 scenes / 12.1M   "77k demonstrations for 80 scenes ... ∼12.1 million steps"
height 0.88 radius 0.18 640x480 79°   as is
500-step limit                  "within 500 steps"
HM3D v0.1 val, 20 val scenes    "v0.1 HM3D-SEM VAL split ... 20 validation scenes"
success check                   "stopping within 0.1m of a viewpoint that is (a) within 1m of any
                                 instance of the target object and (b) from which the object is visible"
2-layer LSTM                    "which is a 2-layer LSTM for navigation"
```

The batch of 16,384 is also confirmed. Plain division gives 400M / 25,000 = **16,000**, but 512 x 32 = **16,384** over 25,000 updates gives 409.6M, which fits "approximately 400 million" better.

**What was wrong — the citation chain** (the correction is in X.2). VC-1 states the depth of 2; **the width of 2048 is not in VC-1, and PIRLNav is not cited as the source of the architecture.**

**Newly learned — checkpoint selection.** VC-1 Appendix A.3:

> "we evaluated checkpoints after every 10M steps and **only reported metrics for the checkpoints with the highest validation success rate**"

**VC-1 reports its best checkpoint.** We report the final one, at epoch 40.

- PR2L says "the same optimizer, scheduler, and associated hyperparameters as Majumdar et al.", but does not say whether that includes the evaluation convention.
- Table 3's footnote "VC-1 policies' performance saturated at 120" shows that performance was tracked during training.

**This does not explain the gap.** Reporting the best can only *raise* a number. Our L also saturates at epoch 30 (25.2 → 25.2), so best and final are the same. Still, it is a difference of convention that must be stated in any comparison.

**An aside — the same encoder gives 60.3 % and 13.6 %.**

```
VC-1 frozen ObjectNav        60.3 %   10× the data + image augmentation (VC-1 Table 2)
VC-1 adapted                 67.7 %
PIRLNav (prior best)         70.4 %
PR2L + CoT (paper)           41.9 %
VC-1 + Patch (PR2L's run)    13.6 %   1/10 of the data, no augmentation, 40 epochs
```

The representation is the same, yet the training setup alone makes a 4.4× difference. **The papers already contain an example where, in this task, policy and training variables matter more than the representation.** It is the same kind of thing as our moving 25.2 → 13.0 % with capacity alone.

## X-R.7 Correcting the correction — 2048 is not an inference but the value VC-1 actually used (2026-09-04)

X-R.6 and X.2 said "the width of 2048 is inferred, not traced". **That is right for the paper's text, but wrong once the code is included.** The ObjectNav training configuration in VC-1's public repository `facebookresearch/eai-vc` (`cortexbench/habitat_vc/configs/experiments/objectnav_il.yaml`):

```yaml
  RGB_ENCODER:
    hidden_size: 512          <- output width of the visual encoder, not the recurrent network
  STATE_ENCODER:
    hidden_size: 2048
    rnn_type: LSTM
    num_recurrent_layers: 2
```

**Depth 2, width 2048 and cell type LSTM all match our L.** The paper's text (A.2) gives only the depth and omits the width; the values the authors actually used are the ones we adopted.

**The detour through PIRLNav was unnecessary, and it led down a different path besides.**

- PIRLNav §3 and its source OVRL [30] (arXiv:2204.13226) use a **2-layer 2048-d GRU** for ObjectNav.
- OVRL differs by task: for ImageNav it uses a **2-layer 512-d LSTM**.
- The 2048 we took was **the GRU's number**, while VC-1 uses an **LSTM** of the same width.
- **The numbers happened to match, but the lineage differs.**

Had the 512 under `RGB_ENCODER` been read as the recurrent width, we would have reached the opposite conclusion. `hidden_size` appears twice in the same file, in different blocks.

### What this means for X-R's verdict (2)

```
L  2048x2 LSTM   matches VC-1's code       <- the setting the paper says it followed
W  2048x1        departs on depth only
N   512x2        departs on width only
S   512x1        departs on both -> 13.0 % ~= paper's 11.6 %
```

**The reading "the paper probably used a smaller LSTM than ours" weakens.**

- VC-1 used a 2048x2 LSTM, and PR2L main text 4.2 says "the same LSTM-based recurrent architecture used by that work".
- So PR2L was most likely 2048x2 too, and the gap must come from something other than capacity.

**This is not settled, though.**

- PR2L has not released its code.
- Appendix C.2 lists seven things done differently from VC-1, and the recurrent network is not among them.
- "Not mentioned, so unchanged" is the natural reading, but not a proof.

**X-R's experimental results themselves remain valid.** That success falls monotonically as capacity shrinks, and reaches the paper's value at 512x1, is a measured fact. What changed is its **interpretation**.

- It is hard to use as evidence that "the paper used a small network".
- Instead it stands as an independent finding: **"in this task, recurrent capacity strongly drives success"**.

## X-R.8 Separating width from depth — width is everything (2026-09-04)

X-R's S (512x1) reduced **width and depth at once** from L (2048x2), so it could not say where its 13.0 % came from. Two more runs filled a 2x2 grid. The side embedding was fixed at 32 (only S used 16, so that value is left out of the grid).

```
              2 layers   1 layer   depth effect
width 2048     25.2%      24.4%     +0.8%p   0.3σ
width  512     14.0%      13.0%     +1.0%p   0.5σ
──────────────────────────────────────────────
width effect  +11.2p     +11.4p     4.5σ / 4.7σ
```

- **The width effects in the two rows, 11.2 %p and 11.4 %p, are practically equal.**
- **The depth effects in the two columns, 0.8 %p and 1.0 %p, are both within noise.**
- There is no interaction.
- **Dropping a layer is practically free.** It cuts the LSTM's parameters by more than half, from 59.8 M to 26.2 M, and success drops by 0.3σ.

### The parameter count does not explain it

```
              LSTM     training loss   success
W  2048x1    26.2M     0.5899         24.4%
M  1024x2    17.3M     0.7262         19.2%    1.5× fewer parameters, 5.2%p lower (2.0σ)
N   512x2     5.5M     0.9389         14.0%
S   512x1     3.3M     1.0171         13.0%    1.7× fewer parameters, 1.0%p lower (0.5σ)
```

**Training loss follows the parameter order exactly (0.59 < 0.73 < 0.94 < 1.02), but success does not.**

- N and S differ 1.7× in parameters yet sit together in success.
- W sits with L, which has the same width, rather than with M.
- At epoch 20, seeing "loss follows the parameter order exactly", we wrote that success would too. That was wrong.
- **Width decides, not capacity.**

**The interpretation is a guess.**

- Width is how much information the hidden state holds at one step; stacking layers transforms that state in more complex ways.
- An exploration task may need room to hold "where have I already been", not complex transformations.
- XS (no recurrence, 1.4 %) fits this reading: with zero room to remember, it collapses.
- But this is a story attached to the result, not a tested proposition.

### What happened during the runs

**slurm requeued W onto another node after 5 hours, and it restarted from epoch 1.**

- The slurm script had no `--resume`, so the optimizer moments, `seen` and `history` in the checkpoint went unused.
- The script was fixed. `--resume` takes a path, not a flag (`type=Path`), so it is added only when the file exists.

**We also pinned two runs with `--nodelist=bml-compute08`, and they waited 20 hours.**

- Four GPUs were idle on other nodes.
- The rationale was a measured 2.7× faster epoch on the 125 GB node, but a 20-hour wait far exceeds that gain.
- Pin a node only when a slot there is certain.

---

# Appendix Z-③. Answering the advisor's point (3) (2026-09-05)

The advisor asked us to look at four things in order. (1) and (2) were closed in Appendix V. (3) had two items.

## Z-③.1 Policy memory size — not the cause

**The experiment gave an answer: the recurrent width strongly drives success.**

```
width 2048 -> 512      25.2% -> 14.0%    -11.2%p   4.5σ
depth 2 -> 1 layer     no effect          0.3–0.5σ
recurrence removed     1.4%               floor
```

**But this does not explain the gap to the paper.**

- VC-1's public code (`cortexbench/habitat_vc/configs/experiments/objectnav_il.yaml`) has `STATE_ENCODER: {hidden_size: 2048, rnn_type: LSTM, num_recurrent_layers: 2}`.
- PR2L main text 4.2 says "the same LSTM-based recurrent architecture used by that work".
- **The paper most likely used 2048 too.** Then width is not a variable that separates us from the paper.

It is true that the reduced runs reach the paper's value (S 13.0 %, N 14.0 %, paper 11.6 %). But that shows "if we shrink the width we get the paper's number", not "the paper shrank the width". **It is removed from the list of candidate causes.**

**What remains is an independent finding: in this task, the policy's recurrent width drives success about as much as the representation does.** Put side by side, they show how large the policy-side variable is:

- CoT 60.2 % vs image encoder 24.2 %: a representation difference of 36 %p;
- width 2048 vs 512: 11.2 %p.

## Z-③.2 Demonstration replay method — not yet done

As designed in Appendix Y.4: retrain the image encoder on data rendered with navmesh recomputation turned off, and see whether it lands near 11.6 %. Rendering 12 h + training 7 h + evaluation 1 h.

**This candidate was already weakened in Y.2.**

- Reading "7.5 %" as "92.5 % of the demonstrations are broken" was wrong.
- In fact forward steps are 79.7 % accurate and turns 98.8/99.7 %, with a median accumulated trajectory error of 0.173 m.
- With a 0.1 m success radius, a 17 cm shift counts as failure. That does not mean the observation–action correspondence broke down.

## Z-③.3 What candidates remain

(1), (2) and (3) are all closed or weakened.

```
evaluation protocol       closed (1-A, 1.0σ)
evaluation sample size    closed (2,000 episodes, 1.0%p difference)
degree of convergence     closed (already above the paper at epoch 10)
policy capacity           not the cause (the paper also appears to use 2048)
replay quality            weak, not run
```

**What remains are the conditions we have not yet reproduced, and variables that exist only on the CoT path.**

1. **The capacity experiment was not repeated in the CoT condition.**
   - All the conclusions above come from the image encoder.
   - The headline number is CoT (60.2 % vs 41.9 %); whether the result carries over to that condition is an inference.
2. **The BOS off-by-one (Z.1) is still in the CoT number.**
   - The code was fixed, but nothing was re-encoded.
   - The representations before and after the fix differ, with a cosine of 0.72 on the deterministic block.
   - The direction is to **lower** performance, so it widens the gap rather than narrowing it.
3. **We have not run three of the paper's five reported conditions**: PR2L without CoT (27.8 %), VC-1 + CLS (6.8 %), VC-1 + Patch Embeds (13.6 %).
   - VC-1 + Patch is structurally closest to our image encoder and uses the same LSTM.
   - Reproducing it in our pipeline and seeing whether it gives 13.6 % is the most direct test among the remaining candidates.

---

# Appendix C. A difference in training recipe — gradient clipping (2026-09-08)

## C.1 The finding

The ObjectNav imitation-learning configuration in VC-1's public repository (`cortexbench/habitat_vc/configs/experiments/objectnav_il.yaml`):

```yaml
  BehaviorCloning:
    lr: 0.001
    encoder_lr: 0.0001
    eps: 1.0e-5
    wd: 1.0e-6
    clip_param: 0.2          # PPO's ε. BC has no ratio, so this is an unused leftover
    max_grad_norm: 0.2       # gradient-norm clipping — this does act in BC
    use_linear_lr_decay: True
```

**Our `train.py` has no gradient clipping.** There is no `clip_grad_norm_` call before `optimiser.step()`; the backpropagated gradient is applied as is.

0.2 is much tighter than the usual values (0.5 to 5.0).

**AdamW's eps also differs.**

- VC-1 uses `1.0e-5`; we did not set it, so it is PyTorch's default `1e-8`. That is a factor of 1,000.
- A larger eps enlarges the denominator and lowers the effective learning rate.
- It pushes the same way as clipping, but we expect a smaller effect.

`lr 1e-4` (PR2L changed it from VC-1's 1e-3) and `wd 1e-6` match ours.

## C.2 Why it could have raised our success rate

> **Correction, 2026-09-08.** This section first said that "clipping the gradient norm at 0.2 caps how far one update can move". **That is not so with Adam.** Below is the right explanation. This correction produced a prediction about C1, and that prediction came true (C.6).

Adam's update is `lr × m̂/(√v̂ + ε)`.

- `m` is a moving average of the gradient and `v` a moving average of its square.
- So **scaling every gradient by `c` scales numerator and denominator alike, leaving the ratio unchanged.**
- Adam therefore normalises away the gradient's absolute size; the step length is set by the consistency of the direction, not its size.
- Clipping scales the gradient down by a constant, so **when `ε` is negligible it barely changes the update.**

`ε` is where that property breaks.

```
√v̂ ≫ ε    update ≈ lr × m̂/√v̂     independent of gradient size   ← Adam's own behaviour
√v̂ ≪ ε    update ≈ lr × m̂/ε      proportional to gradient size  ← closer to SGD
```

- Raising `ε` 1,000× from 1e-8 to 1e-5 widens the second regime, and **only then does clipping actually cut the update.**
- The two settings do not add independently; they **interact**. `ε` creates the conditions in which clipping can bite, and clipping shortens the step under those conditions.

So the direction "ours trains more deeply" stands, but the cause is not "there is no cap". It is **that both settings are missing together**. Our training accuracy did in fact reach 93–95 %.

**This candidate is one of the few to pass the filters set so far.**

* It is a training recipe, so it **acts equally on CoT and the image encoder**. That fits the observation that both conditions rose 2× together.
* The direction is right: without clipping the policy trains more, and more training raises success.
* **There is explicit evidence that PR2L inherited it.**
  - Appendix C.2 lists seven things done differently from VC-1, and clipping is not among them.
  - The main text says "the same optimizer, scheduler, and **associated hyperparameters** as Majumdar et al.", and `max_grad_norm` falls within that.

It contrasts with the capacity hypothesis.

- Capacity dropped out as a candidate once VC-1's code was confirmed to use 2048.
- For clipping, both sides are confirmed: **VC-1 uses it and we do not**.

## C.3 Design

The condition is the **image encoder**, for the same reasons as Appendix X.3:

- no re-encoding needed;
- 80 GB, so fast;
- the only gap that a VLM checkpoint variant cannot explain.

| Run | max_grad_norm | AdamW eps | Note |
|---|---|---|---|
| base | none | 1e-8 | current. **25.2 % on 500 episodes already exists** (24.2 % on 2,000) |
| **base′** | none | 1e-8 | **rerun with only the seed changed** |
| **C1** | 0.2 | 1e-8 | clipping only |
| **C2** | none | 1e-5 | eps only |
| **C3** | 0.2 | 1e-5 | both = the VC-1 recipe |

**Separating C1 and C2 is the key.** Changing both at once would make it impossible to tell which one has the effect. That is the same mistake as Appendix X's S, which shrank width and depth together and later forced a 2x2 grid to be filled in.

**base′ cannot be left out either.** In the capacity experiment, changing only the seed moved the result by 2.6 %p (1.0σ). Smaller differences than that cannot be read.

## C.4 Criteria (fixed before running)

```
(3) |base - base′| is as large as |base - C3|   -> underpowered. Nothing can be read   <- first
(1) C3 near 11.6 % (±3 %p)                     -> the recipe difference explains the gap
(2) only C1 drops a lot                        -> clipping is the culprit
(2) only C2 drops a lot                        -> eps is the culprit
(4) all three near 24 %                        -> the recipe is not the cause. Drop it
```

**A prediction fixed before running** (recorded in the comment at the top of `merge_recipe.py`):

- If the mechanism in C.2 is right, then **C3 ≫ C1**: C1, with clipping only, must be indistinguishable from base.
- If C1 drops as much as C3, the reading in C.2 is wrong.
- The prediction directly contradicts (2)'s "clipping is the culprit", so either way it can be refuted.

## C.5 Cost

```
training    4 runs (base′, C1, C2, C3) x about 4 h    4 h on 4 GPUs in parallel
evaluation  4 runs x 500 episodes                     about 1.5 h
total       about 6 h
```

The code change is three lines:

- `clip_grad_norm_` before `optimiser.step()`;
- `AdamW(..., eps=...)`;
- both values as CLI arguments and in the checkpoint (`evaluate.py` rebuilds the policy from the checkpoint).

## C.6 Results — all five runs finished (2026-09-09)

All in the image-encoder condition, on the 500-episode stratified subset, with the final epoch-40 checkpoint.

| Run | clip | eps | seed | success | SPL | self-stop |
|---|---|---|---|---|---|---|
| base | none | 1e-8 | 0 | **25.2 %** | 0.110 | 76.4 % |
| base′ | none | 1e-8 | 1 | **24.8 %** | — | — |
| C1 | 0.2 | 1e-8 | 0 | **25.0 %** | 0.112 | 73.2 % |
| C2 | none | 1e-5 | 0 | **25.0 %** | 0.115 | 72.8 % |
| C3 | 0.2 | 1e-5 | 0 | **13.6 %** | 0.063 | 52.8 % |
| paper Table 3 | — | — | — | 11.6 % | | |

### Verdict (in the order of C.4)

**(3) passes.** Against the 0.4 %p from changing only the seed, the recipe difference is 11.6 %p, **29×**. The rest can be read.

```
seed    |base − base′|    +0.4 %p   ±2.74p   0.1σ
recipe  |base − C3|      +11.6 %p   ±2.47p   4.7σ
C3 − paper                +2.0 %p   ±1.69p   1.2σ
```

**(1) holds.** C3 (13.6 %) and the paper (11.6 %) are indistinguishable at **1.2σ**. Of the 13.6 %p gap from base to the paper, this one recipe covers **11.6 %p (85 %)**.

**(2) Decomposition — a pure interaction.**

```
clip only        +0.2 %p   0.1σ    ← indistinguishable
eps only         +0.2 %p   0.1σ    ← indistinguishable
sum of singles   +0.4 %p
both            +11.6 %p   4.7σ    ← 29× the sum of the singles
```

**Neither setting does anything on its own.** The effect appears only with both on.

- This is exactly the mechanism C.2 predicted before the runs.
- `ε` must be large to push `√v̂` out of Adam's denominator; only then does the update become proportional to gradient size, and clipping bites.
- The prediction was recorded in the `merge_recipe.py` comment before running. It **rejected both** of the original criterion (2)'s options ("clipping is the culprit" / "eps is the culprit"), so it was falsifiable.

The learning curves gave the same answer (all at epoch 22):

```
base    loss 1.0200   accuracy 76.7 %
C1      loss 1.0430   accuracy 76.3 %     clipping only — almost identical
C3      loss 1.3532   accuracy 70.3 %     both — clearly different
```

### What this means

In the image-encoder condition, **we were 2.17× the paper because we had left out two items of VC-1's training recipe together.** Putting them back gives the paper's number.

This candidate differs in kind from the ones investigated so far.

- Appendix X's capacity hypothesis landed at a similar number, but its documentary support collapsed once VC-1's code was confirmed to use 2048.
- Here it is the reverse:
  - **both sides are confirmed in code: VC-1 uses these settings and we did not**;
  - the mechanism produced a prediction in advance;
  - the prediction came true.

**Caution — base′ ran on a different GPU.**

- base trained on a 3090 and base′ on a 5090, so seed and GPU are confounded.
- That **widens** the measured noise, which makes (3) stricter, not looser.
- It passed at 0.4 %p, so the noise from the seed alone is smaller still.

### Remaining check — the CoT condition

This conclusion has so far been confirmed in **only one condition, the image encoder**. The recipe is a training setting independent of condition, so it should act the same way on CoT. But the ratios do not line up.

```
                image    CoT      ratio
ours            25.2 %   60.2 %   2.39×
paper           11.6 %   41.9 %   3.61×
```

If the recipe effect were uniform across conditions (×0.540), CoT should drop to **32.5 %**, which does not match the paper's 41.9 %. So applying the recipe to CoT is not a confirmation but **a falsifiable test**.

```
CoT ≈ 32 %   ->  the recipe acts uniformly. The CoT gap has an additional cause
CoT ≈ 42 %   ->  the recipe acts differently by condition. The prediction was wrong and the explanation must be rebuilt
```

## C.7 Applying the recipe to CoT and no-CoT (2026-09-14)

Setup:

- both conditions use the `cot_fixed`/`nocot` encodings (after the BOS fix);
- clipping 0.2 · eps 1e-5, 40 epochs;
- the 500-episode stratified subset;
- aggregated with `merge_campaign.py`.

The two runs' shard files share the episode list and field layout, so before combining them we confirmed with md5 that they are different files.

| Condition | success | SPL | self-stop | paper Table 3 | difference from paper |
|---|---|---|---|---|---|
| CoT + recipe | **47.4 %** | 0.256 | 55.4 % | 41.9 % | +5.5 %p, 2.2σ |
| no-CoT + recipe | **46.6 %** | 0.248 | 54.6 % | 27.8 % | **+18.8 %p, 7.7σ** |
| CoT − no-CoT | **+0.8 %p, 0.3σ** | | | +14.1 %p | |

### (1) The multiplicative prediction is refuted; the additive model fits

C.6's prediction (×0.540 → 32.5 %) is **4.9σ** from 47.4 % and is rejected. Instead, the recipe removes the same **absolute amount** in both conditions.

```
               no recipe   with recipe   absolute effect
image encoder   25.2 %  →   13.6 %       −11.6 %p
CoT             60.2 %  →   47.4 %       −12.8 %p      the two effects differ by 1.2 %p, 0.3σ
```

The additive model also fits the mechanism.

- Clipping and eps limit how far training proceeds. There is no reason for them to act in proportion to the quality of the representation.
- Choosing the multiplicative model was an unfounded choice.

### (2) CoT is no better than no-CoT — this is a new gap

The paper reports that adding "Why or why not?" raises success from 27.8 % to 41.9 %, **14.1 %p**. That is PR2L's core claim.

- In our reproduction it vanishes to **0.8 %p (0.3σ)**.
- no-CoT sits **18.8 %p (7.7σ)** above the paper, and that is most of the gap left after the recipe.

The two conditions are close in all four shards (36.6/33.3, 49.6/52.0, 49.2/53.3, 50.8/50.8). The breakdowns by object and by distance look the same.

```
distance  2-4 m          4-6 m          6+ m
CoT       68 % (111)     60 % (133)     32 % (256)
no-CoT    72 % (111)     59 % (133)     29 % (256)
```

### (3) A likely cause — the minimum generation length turns no-CoT into CoT

The sample answers stored in the encoding manifest show that **no-CoT's answers explain reasons even without "Why or why not?"**

```
CoT     Yes, a tv_monitor would be found here because it is a living room. It is common for
        living rooms to have televisions. The presence of a fireplace and couch also supports this.
no-CoT  Yes, a tv_monitor is present in the image. It is placed on the mantle above the
        fireplace. The monitor is currently turned off.
no-CoT  No, there is no plant found in the image. The image contains a dining room with a
        table, chairs, and a window, but no plants are visible.
```

`MIN_NEW_TOKENS = 32` applies equally to both conditions (`vlm_features.py`).

- Forcing 32 tokens on a question that would end with a one-word "Yes." makes the model write more of something, and that content becomes scene description and justification.
- The rest either continues with its own questions, as in "Would a tv_monitor be found in a kitchen? No...", or degenerates, as in "(interrogative) (ro) (best)".
- So our no-CoT has **a shorter question, but generation that is an explanation as long as CoT's**.

**The paper does not say** whether Appendix C.2 PR2L 4's "32–48 new tokens" also applied to no-CoT.

- If the paper allowed short generations for no-CoT, that condition's representation would contain almost no reasoning.
- That could be the difference that separated 27.8 % from 41.9 %.
- **It is still a hypothesis.**

> **Correction, 2026-09-14 — the original rechecked.** "Does not say" in the paragraph above overstated it. Appendix C.2 puts this setting not under any one condition but in the **"For PR2L-specific design choices" list**.
>
> > "4. For generating text in response to our task-relevant prompt, we use sample-based decoding with fixed random seed prior to the decoding with temperature 0.4 and 32 − 48 new tokens generated."
>
> And main text 4.3 defines the no-CoT condition only as **the prompt with its second part removed**.
>
> > "we train PR2L policies both with and without the second part of the prompt."
>
> The prompt is the only difference written between the conditions.
>
> - So **the most faithful reading is that 32–48 applied to both conditions**, and that is how we implemented it.
> - No per-condition exception is written anywhere. Listing 2's "Any other generation parameters (min / max tokens, temp, etc)" is also a general statement.
>
> So the hypothesis "the paper generated short answers for no-CoT" becomes **an assumption that contradicts the original**.
>
> - A no-CoT experiment with the minimum removed is still meaningful as a **diagnostic ablation** of "does generation length drive success?".
> - But **it does not reproduce what the paper did**.
> - Even if it lands near 27.8 %, it cannot explain why the paper got 27.8 %, because the paper got that number with 32–48.
>
> **Re-correction, 2026-09-15 — the correction above went too far.** The generation length for no-CoT is written nowhere in the paper. Appendix C.2 PR2L 4 states 32–48 as **the generation for "our task-relevant prompt"**.
>
> > "4. For generating text in response to **our task-relevant prompt**, we use sample-based decoding with fixed random seed prior to the decoding with temperature 0.4 and 32 − 48 new tokens generated."
>
> And the prompt that main text §4.3 fixes is the CoT sentence.
>
> > "For Habitat, we choose the prompt "Would a [target object] be found here? Why or why not?""
>
> The paper uses this phrase to refer to "the prompt chosen" in each setting: Appendix D calls "What room is this?" "our task-relevant prompt". no-CoT appears only as **an ablation** that removes the second part of that prompt, and its generation settings are not written separately.
>
> So **both readings are possible**:
>
> - (a) 32–48 is a shared PR2L setting and applied to both conditions;
> - (b) 32–48 is the CoT prompt's setting, and no-CoT's generation length is unstated.
>
> The earlier verdict, "an assumption that contradicts the original", held only reading (a) to be right, and so was wrong. no-CoT's minimum length is **not stated in the paper**. A no-CoT experiment with the minimum removed is not a deviation from the specification; it follows reading (b).

### (4) A discriminating experiment (not run)

```
re-encode no-CoT with the minimum generation length removed (min_new_tokens 0, max 48 kept)
  → no-CoT ≈ 28–35 %   : the minimum length is the cause; the CoT effect is restored
  → no-CoT ≈ 46 %      : it is not the cause; look elsewhere
```

The cost is one no-CoT encoding (about 77 GPU-hours, less if answers are short) plus training and evaluation.

Before encoding, the hypothesis can be checked cheaply by **first sampling only the answer-length distribution on a few hundred frames**. If short answers are mostly at the level of "Yes."/"No.", it is worth going ahead.

### (5) The cheap check — the minimum length makes no-CoT answers four times longer (2026-09-14, job 16076)

We asked about the same 200 frames, 5 from each of 40 training trajectories, in four ways with the same per-frame seeds (`probe_answer_length.py`).

- It ran split over two rtx2080 cards in float16.
- Individual samples may differ from the encoding's bfloat16, but all four settings share the same setup.

| Setting | mean tokens | median | ≤10 | under 32 | reaches 48 | reason words | 2+ sentences |
|---|---|---|---|---|---|---|---|
| no-CoT, min 0 | **10.6** | 11 | 17 % | 100 % | 0 % | **0 %** | **0 %** |
| no-CoT, min 32 (as encoded) | 39.6 | 38 | 0 % | 0 % | 21 % | 13.5 % | **99.5 %** |
| CoT, min 0 | 19.0 | 16 | 15 % | 88.5 % | 1.5 % | 60.5 % | 1.5 % |
| CoT, min 32 (as encoded) | 43.4 | 46 | 0 % | 0 % | 47.5 % | 67 % | 90 % |

(Reason words: because · since · due to · typically · usually · common, etc. Sentences counted by `.!?`.)

**The hypothesis's premise holds.**

- Left to stop on its own, every one of no-CoT's 200 answers is **a single sentence, 10.6 tokens on average** ("No, it's not mentioned in the image."), with no reasons at all.
- Forcing 32 tokens makes 99.5 % of them two sentences or more.
- What gets added is scene description ("The image only describes a hardwood floor, furniture, and various objects in the room. There is no mention of a bed.") or degenerate output ("v.set(0, 0, 0)", "(3, 177) (100, 185)").

**But what is forced onto no-CoT is scene description, not causal reasoning.**

- Reason words appear in 13.5 %, far below CoT's 67 %.
- So C.7 (3)'s phrase that the minimum length "turns no-CoT into CoT" goes too far.
- More precisely, **it attaches scene description to the answer and pulls the representation's content toward CoT.**
- Read together with the equal success rates, this suggests that what helps the policy may be **a description of what is in the room**, not reasoning about "why". That differs from the paper's interpretation.

**fp16 comparison.** The answers of the two min-32 settings show the same style and the same degeneration as the bfloat16 samples stored in the manifest ("No, it's not mentioned in the image. Would a tv_monitor be found in..."). Precision did not change the character of the answers.

**The basis for the discriminating experiment (4) is established.**

- no-CoT encoded without the minimum would have about 11 generated tokens, a much thinner representation than the current ~40.
- Shorter generation also makes encoding faster. Generation takes most of the encoding time, so we estimate about 30 GPU-hours.
- Storage drops from about 72 to about 40 tokens per frame, an estimated 200 GB.

**The specification question (see the re-correction in (3) above).** The paper states 32–48 for "our task-relevant prompt", i.e. the CoT prompt. Whether the same length was used for no-CoT is not written. **no-CoT's minimum length is not stated in the paper**, and it is for the user to decide.

## C.8 Other candidate causes of the no-CoT gap (2026-09-14)

After the minimum-length hypothesis was put on hold for seeming to contradict the original (C.7 (3) correction), these are the facts that remain:

```
difference from paper after the recipe   image +2.0 %p (1.2σ)   CoT +5.5 %p (2.2σ)   no-CoT +18.8 %p (7.7σ)
CoT − no-CoT                             ours +0.8 %p            paper +14.1 %p
```

**By object, no-CoT's excess is general, not confined to one or two objects.**

- Ours − paper for no-CoT: toilet +20, bed +27, sofa +10, chair +19, tv +16, plant +21 (plant has 21 episodes).
- The same comparison for CoT: +7, +10, +5, +2, 0, +14.
- This points not to an artefact of particular scenes or objects but to **a systematic difference at the representation level**.

A candidate must act **asymmetrically** on no-CoT.

### (1) Sampling truncation (top-k 50) — the most likely

The paper's read-out examples (Listings 2 and 3) call HF's `model.generate(**inputs, output_hidden_states=True, return_dict_in_generate=True)`. For generation arguments they say only "Any other generation parameters (min / max tokens, temp, etc)".

- When `do_sample=True`, HF applies **the default `top_k=50`** (checked with `GenerationConfig()`: top_k 50, top_p 1.0).
- Prismatic builds its inference LLM with `_from_config`, so it never reads Llama-2's generation_config and this default stays in place (`base_llm.py:131-132`).
- Prismatic's own `generate` takes the same path via `super().generate(**kwargs)`.

**Our `_sample` draws from the whole vocabulary without truncation.** The paper does not state a top-k, but on the code path it shows, top-k 50 was probably in effect.

**Why it would be asymmetric for no-CoT.**

- Forcing 32 tokens where the model wants to stop flattens the next-token distribution.
- From that tail, our sampler picks new content (scene description) or garbage ("v.set(0, 0, 0)").
- Top-k 50 would likely cut the tail and push the model into **repetition** ("No, it's not mentioned in the image." over and over).
- Repetition carries no scene information, so the no-CoT representation thins out.
- CoT has something to say and is less affected.

**The required direction, and a weakness (made explicit at the user's prompting).**

- For this candidate to explain the gap, truncation must **lower** no-CoT's success: the paper (presumably truncated) is low and we (not truncated) are high.
- That direction is not guaranteed. The opposite argument is just as plausible: truncation could remove garbage like "v.set(0, 0, 0)" and leave **cleaner** description, in which case no-CoT should improve or stay the same.
- The asymmetry in forced tokens is also smaller than described above. Going from min 0 to min 32 adds about 29 tokens for no-CoT and about 24 for CoT, which are similar.
- The asymmetry would have to come not from the count but from **what is written in the forced stretch**.
- The paper's Table 4 CoT example ("… It has a red pillow on it. It is a large sectional couch.") is description with neither garbage nor repetition. That is evidence the paper's pipeline produced clean description in the forced stretch, although for the CoT prompt.

**Discriminating test.**

- Add top-k 50 to the probe (`probe_answer_length.py`) and compare repetition and scene-description rates, with and without truncation, in both min-32 conditions.
- **If only no-CoT collapses into repetition, the direction is right. If no-CoT still describes the scene after truncation, the candidate is rejected.**
- Two rtx2080 cards, about 1.5 hours.
- If only no-CoT collapses into repetition, re-encode with top-k 50. This time that moves **closer** to the paper's code path (needs the user's agreement; not stated in the paper).

### (2) The paper sharing one PCA basis

Appendix C.2 PR2L 2 describes the basis fit as one procedure, without distinguishing conditions.

- If the paper reused a basis fitted on CoT outputs for no-CoT, no-CoT would lose more information.
- **The prior probability is low.** Our per-condition bases explain 95.98 % (CoT) and 96.12 % (no-CoT); the geometry is almost the same, so cross-application should lose little.

**Discriminating test**: apply the CoT basis to the raw 4096-dimensional hidden states of the probe frames and measure the variance kept. It can go into the same job as (1).

### (3) Prompt wrapping

We wrap the prompt in Prismatic's "In: …\nOut: " format. The paper's Listing 3 passes a bare string, in an **example** for InstructBLIP.

- If the Habitat code also used a bare string, the pure Llama might continue the question instead of answering it.
- no-CoT, which lacks "Why or why not?", could collapse more.
- **The evidence is weak**: that code is an example for a different model.

**Discriminating test**: add an unwrapped setting to the probe in (1).

### (4) Seed variance — we have no noise floor on our side

There is no seed comparison for the PR2L conditions (only the image encoder's 0.4 %p).

- The variance of the paper's numbers is unknown, but interpreting CoT − no-CoT = +0.8 %p requires knowing our own noise first.
- Explaining 18.8 %p by seed is unlikely.

**Discriminating test**: train no-CoT with seed 1. The staging (661 GB) is still on compute02, so with no copying it takes about 13 hours on a 2080, plus about 6 hours of evaluation on a 3090.

### (5) An offset common to all conditions — not a no-CoT-specific cause

All three conditions sit slightly above the paper (+2.0, +5.5).

- A common cause, such as the 500-episode subset or checkpoint selection, would explain only a few %p of no-CoT's excess.
- The subset's representativeness was confirmed on the image encoder: 500 vs 2,000 differ by 1.0 %p.

Low priority.

### An unresolved confound in the interpretation — CoT's recipe effect

C.7 (1)'s "the recipe removes about 12 %p regardless of condition" is, on the CoT side, the difference between **before the BOS fix (60.2 %) and after the fix plus the recipe (47.4 %)**.

- A `cot_fixed` control without the recipe was dropped for lack of resources, so the BOS fix's share is mixed in.
- The epoch-7 checkpoint still exists, so it can be recovered in about 10 hours.

### C.8 probe results (2026-09-14, job 16117, `probe_decoding.py`)

Same 200 frames · same per-frame seeds · min 32 / max 48 / temperature 0.4. The two `*_full` settings are **identical, to the letter, on all 200 answers** to the min-32 answers of the earlier probe (16076), confirming that the harness reproduces.

| Setting | tokens | 4-gram repetition | repeated sentence | garbage | reason words | scene nouns after the first sentence |
|---|---|---|---|---|---|---|
| no-CoT, no truncation | 39.6 | 2.8 % | 3.0 % | 25.0 % | 11.5 % | 2.35 |
| no-CoT, top-k 50 | 39.4 | 2.8 % | 3.0 % | 25.5 % | 12.0 % | 2.34 |
| CoT, no truncation | 43.4 | 0.4 % | 0.5 % | 17.0 % | 65.0 % | 2.55 |
| CoT, top-k 50 | 43.4 | 0.4 % | 0.5 % | 16.5 % | 65.5 % | 2.53 |
| no-CoT, unwrapped | 43.5 | **27.3 %** | **40.5 %** | 16.5 % | 1.0 % | **1.44** |
| CoT, unwrapped | 41.3 | 13.3 % | 23.5 % | 19.0 % | 67.0 % | **1.46** |

**(1) top-k 50 — rejected.**

- With and without truncation, **95.5 % of answers are identical to the letter in both conditions**, and every measure agrees within error.
- no-CoT's 50 garbage answers are **all 50** still garbage after truncation.
- So output like "v.set(0, 0, 0)" is not tail sampling going off the rails. It is **the model's own high-probability output, within the top 50**.
- The earlier explanation of garbage as tail derailment was wrong. Temperature 0.4 already suppresses the tail, leaving top-k almost nothing to do.

**(2) Sharing the PCA basis — moderate evidence.** Variance kept when the same tokens are projected onto the two bases:

```
tokens   layer   own basis   other basis   loss
no-CoT   −2      97.03 %     95.18 %      −1.9 %p
no-CoT   −1      90.11 %     83.74 %      −6.4 %p   residual 9.9 % → 16.3 %
CoT      −2      96.83 %     94.50 %      −2.3 %p
CoT      −1      90.71 %     84.20 %      −6.5 %p
```

- The own-basis numbers are close to the bfloat16 fit logs (97.19 / 90.81), so float16 did not blur the comparison.
- The loss **concentrates in the last layer**, where the residual grows 1.65×.
- If the paper used one basis fitted on CoT for both conditions, this loss falls on no-CoT alone. Whether that alone explains 18.8 %p is unknown.

**Discriminating test (no re-encoding needed).**

- Take the stored no-CoT tokens, reconstruct them with their own basis, and project them again onto the CoT basis. This is an affine map, 1024 → 1024 per layer.
- Apply the same map to both training and evaluation inputs, then retrain and re-evaluate no-CoT.
- The residual outside the own subspace is already gone, so this approximates a true cross-projection. But it measures the effect of the subspace mismatch as it is.

**(3) Prompt wrapping — the direction is right; the evidence that the paper did this is weak.**

Unwrapping cuts scene nouns to about 1.4 in both conditions, but the collapse looks different.

- no-CoT: repeated sentences rise to 40.5 % ("a bed would be out of place." three times), reason words vanish to 1 %, and output like "[0.36, 0.54, 0.48, 0.74] executive order 13982" appears.
- CoT: about half as much repetition, and reason words stay at 67 %.

So without wrapping, **the difference in representational content between the two conditions grows**, which matches the direction of the paper's CoT ≫ no-CoT pattern.

But the only evidence that the paper's code called the model unwrapped is the InstructBLIP example (Listing 3). Testing it means re-encoding both conditions (tens of GPU-hours each), which is costly.

**Correction, 2026-09-14 — the "garbage" column in the table above.**

- The classifier pattern contained an underscore (`_`), so every answer mentioning the goal name `tv_monitor` was counted as garbage.
- With the goal name removed, the recount is: no-CoT without truncation 14.0 % / top-k 50 14.5 %, both CoT settings 0.0 %, both unwrapped conditions 6.0 %.
- (1)'s rejection stands: all 28 corrected no-CoT garbage answers remain garbage under top-k 50.

## C.9 Answer format — the paper's examples vs our encoding (2026-09-14)

**Material compared.**

- The paper prints 6 CoT answers in Table 4 and 1 in Figure 1 (apparently abridged). **It prints no no-CoT answers at all.**
- On our side we use not the probe but the `sample_answers` the actual encoding (bfloat16) left in the manifest: the first three frames of each trajectory, 23,472 per condition.
- Aggregated with `compare_answers.py`; tokens counted with the Llama-2 tokenizer.

| | paper Table 4 (6) | our CoT (23,472) | our no-CoT (23,472) |
|---|---|---|---|
| mean tokens · range | 43.7 · 33–49 | 42.6 · 32–48 | 40.0 · 19–48 |
| sentences | 2.33 | 2.56 | 3.14 |
| starts yes/no | 100 % | 99.8 % | 95.6 % |
| names a room | 100 % | 68.6 % | 36.1 % |
| reason words | 83 % | 80.8 % | 25.0 % |
| "describe/list/mention" words | 17 % | 15.0 % | **80.8 %** |
| "not mentioned in the image" | 0 % | 2.4 % | **77.6 %** |
| cut mid-sentence | 17 % | 42.2 % | 31.7 % |
| garbage (coordinates etc.) · repeated sentence | 0 % · 0 % | 0.1 % · 0.3 % | 9.2 % · 8.2 % |

**CoT has almost the same format as the paper.**

- Length (43.7 vs 42.6 tokens; the range also fits 32–48), sentence count, starting with yes/no, reason words (83 vs 81 %) and descriptive words (17 vs 15 %) are all close.
- One paper example is cut off at "rather than sleeping", showing that **the 48-token cap also applied in the paper's pipeline**.
- We do not interpret the differences in naming a room (100 vs 69 %) and in cut-offs (17 vs 42 %): the comparison is against 6 hand-picked examples.
- Our CoT's most common first sentence is "No, there is no <T> in the image." (11.2 %). That is more detection-like than the paper's examples, which all justify their answer by the room type.

**no-CoT is stuck in a template.**

- 74.1 % start with the identical sentence "No, it's not mentioned in the image."
- It is followed by things like "The objects listed are mostly related to lighting and walls. A chair is not mentioned. So, the instruction is misleading."
- It refers to a "list" and a "description" that do not exist, labels the question a "misleading instruction", and outputs region coordinates like "(154, 147, 1005, 105)".
- In CoT this template appears only 2.4 % of the time.

### New candidate (6) — the checkpoint: two models fit the same description

The installed Prismatic registry (`prismatic/models/registry.py`) has two 224px DINOSigLIP 7B models.

| Checkpoint | Training data | epochs |
|---|---|---|
| `prism-dinosiglip-224px+7b` (**ours**) | LLaVA v1.5 Instruct + LVIS-Instruct-4V + **LRV-Instruct** | 2 |
| `prism-dinosiglip-224px-controlled+7b` | LLaVA v1.5 Instruct only | 1 |

The paper's Appendix C.2, "Dino+SigLIP as a vision backbone and Llama2-7B-pure as the language backbone. We use the 224px version", **fits both**. Our specification table (§2.5) classified this as "paper", which was wrong. It is actually an unstated item where we made the choice (corrected in that table).

The original paper behind LRV-Instruct is titled "Mitigating hallucination in large multi-modal models via robust instruction tuning" (Liu et al., 2023a, in the Prismatic paper's references).

- Our no-CoT's "the instruction is misleading" and "not mentioned in the image" match the response format of **hallucination-suppression data that teaches the model to refuse instructions asking about objects that are not there**.
- We did not check this directly against the LRV data, so it is **an inference**.
- "Would a X be found here?" asks about an X that is usually not on screen, so it strongly invokes this template.
- With "Why or why not?" added, the question reads as a request for explanation, and the template nearly disappears.

**The asymmetry is clear, but its direction is unknown.**

- The template is concentrated in no-CoT (77.6 % vs 2.4 %).
- With the controlled checkpoint no-CoT's answers would differ, but whether that raises or lowers success cannot be said from format alone. Our no-CoT is stuck in a template and still matched CoT's success.
- The paper's examples are all CoT, so they cannot decide between the checkpoints. Example 4's "the room is described as a bedroom" shows the descriptive habit exists in the paper's model too, but not which checkpoint it is.

**Discriminating test.**

- The cheap one: download the controlled checkpoint (about 14 GB) and look at the no-CoT and CoT answer formats on the same 200 frames with the probe harness (two rtx2080 cards, about 2 hours).
- Seeing success rates as well would need re-encoding, training and evaluating both conditions.

### A side finding — the goal name

The Habitat category string goes into the prompt as is, giving "Would a tv_monitor be found here?".

- About half of the tv_monitor answers (CoT 47 %, no-CoT 53 %) repeat the underscored `tv_monitor` verbatim.
- The paper's text calls the goal "television", but does not say what string went into the prompt.
- It applies equally to both conditions and to only 14 % of evaluation episodes, so it is not the cause of the no-CoT gap. But it belongs in the specification table as an unstated choice.

### C.9 probe results — the controlled checkpoint (2026-09-14, job 16277, `compare_probe_models.py`)

We downloaded `prism-dinosiglip-224px-controlled+7b` (config `dataset_id: llava-v15`, finetuned for 1 epoch). It was asked about the same 200 frames, with the same seeds and the same float16 harness, as the earlier probe (16076).

- The two checkpoints have byte-identical file sizes (same architecture).
- But the md5 of a 64 MB slice from the middle of the weights differs.

**The refusal template is a property of our checkpoint.** no-CoT, min 32 (the encoding condition):

| | ours (prism) | controlled |
|---|---|---|
| "not mentioned in the image" | 59.0 % | **0.0 %** |
| "instruction / misleading" | 16.0 % | **0.0 %** |
| describe/list/mention words | 62.5 % | 5.5 % |
| garbage such as coordinates | 14.0 % | 0.0 % |
| names a room | 36.0 % | 64.0 % |
| most common first sentence | "No, it's not mentioned in the image." 56 % | "No, a <T> would not be found in this room." 14 % |

Without LRV and LVIS, the controlled checkpoint loses the refusal template entirely.

- It reads the question as "is this likely in this room?" and justifies its answer by the room.
- It is also **verbose**. Even without a minimum, no-CoT averages 34.7 tokens (40.5 % reach 48).
- For CoT, all 200 answers reach 48 tokens, so the min-0 and min-32 answers are 100 % identical.

**Yet the paper's examples look like our checkpoint, not the controlled one.** We compared the paper's 6 Table 4 CoT answers with both checkpoints' CoT (min 32) on the same measures. The paper's examples have 49, 49, 48, 47, 36 and 33 tokens (transcribed from the PDF, so ±1).

| Measure | paper Table 4 (6) | ours (prism) | controlled |
|---|---|---|---|
| starts yes/no | 100 % | 99.5 % | 61.5 % |
| stops by itself before 48 tokens | about 50 % (47·36·33) | 52.5 % | **0 %** |
| cut mid-sentence | 17 % | 44 % | 96.5 % |
| short "It is / It has" sentences | 33 % | 24.5 % | 1.5 % |
| "described" | 17 % | 6.5 % | 3.0 % |
| "Yes/No, a X would/is (not) found" template | 83 % | 38.5 % | 58.5 % |

Five of the six measures side with our checkpoint.

- Length is decisive. All 200 of the controlled checkpoint's CoT answers hit the 48-token cap, but the paper's examples include answers of 36 and 33 tokens.
- Even for hand-picked examples, it would be hard to pick such answers from a model that never stops before 48.
- The short detection-style sentences of the paper's example 6 ("Yes, there is a black leather sofa in the living room. It has a red pillow on it. It is a large sectional couch.") have the same style as our model's "Yes, there is a chair in the corner. It is gray and red."

**Verdict: candidate (6) weakened.** The paper most likely used the same `prism-dinosiglip-224px+7b` as we do. Then the no-CoT refusal template would have been present on the paper's side too, so it cannot explain the gap.

Limitations:

- the paper gives only 6 examples, on different frames, transcribed from a PDF;
- the generation settings might have differed. Even the controlled checkpoint could give short answers with a different maximum length, though the paper states 32–48.

## C.10 no-CoT with minimum length 0 — the discriminating experiment (submitted 2026-09-15)

**Rationale.**

- Appendix C.2 PR2L 4's "32 − 48 new tokens" is set for "our task-relevant prompt", i.e. the CoT prompt. The paper has no generation length for no-CoT (C.7 (3) re-correction).
- There is strong evidence that CoT's minimum of 32 was a deliberate setting.
  - Generating without a minimum on the same checkpoint, 88.5 % of CoT answers are under 32 tokens (median 16).
  - All 6 of the paper's examples are 33–49 tokens, and one is cut at 48. By chance that would happen with probability 0.115⁶ ≈ 2×10⁻⁶.
- For no-CoT there are no examples, so the same argument is not available.
- no-CoT answers without a minimum are a single sentence of 10.6 tokens on average ("No, it's not mentioned in the image.").
- A minimum of 32 adds a description listing visible things, making the content similar to CoT (scene nouns after the first sentence: 2.35 vs 2.55).

**Implementation.**

- A new condition, `nocot_min0`.
- `vlm_features.NO_MINIMUM_CONDITIONS` and `min_new_tokens_for()` apply the same minimum of 0 to encoding (`encode.py` fit/encode) and to evaluation (`evaluate.py` rollouts).
- Max 48, temperature 0.4, per-frame seeds, wrapping, checkpoint, BOS fix and PCA procedure are the same as `nocot`.
- **The basis is fitted anew**, since the token distribution changes.
- Existing conditions behave as before (default 32).

| Step | Job | Resources |
|---|---|---|
| PCA fit | 16381 | 3090/4090 bf16 |
| encoding, 12 shards | 16382 (`%4`) | 3090/4090 bf16 |
| staging + training | 16383, `stageB_nocotMin0C3` — clipping 0.2 · eps 1e-5 · fp32 · summary chunk 256 | rtx2080 |
| evaluation, 4 shards | 16384 (`%2`), 500 episodes | 3090/4090 |

The training settings are the same as the comparison run `stageB_nocotC3` (46.6 %), which also ran on a 2080 in fp32 with summary chunks of 256.

**Criteria fixed before running.** Standard error about ±2.2 %p at 500 episodes; the paper's 2,000 episodes give ±1.0 %p.

```
x ≤ 37 %        the minimum length explains the no-CoT gap; the paper's 27.8 % is reproduced by no-CoT without a minimum
                (report the difference from 27.8 in σ as well)
x ≥ 40 %        the minimum length is not the cause (indistinguishable from 46.6, or slightly lower)
37 < x < 40     undecided — a partial contribution. Not interpreted without the seed comparison (4)
```

### C.10 result — the minimum length is not the cause (2026-10-01)

**The jobs that actually ran.**

- 16381–16384 in the table above were cancelled and resubmitted because of a shared HF cache problem: every shard re-downloaded the 3.5 GB SigLIP and stalled.
- Encoding: 16809 (shards 1–11) and 19600 (shard 0 rerun).
- Training: 16810 (rtx2080, fp32, summary chunk 256, about 1,130 s per epoch, 3–5 s of reading).
- Evaluation: 16811 (4 shards, 3090/4090).

Outputs:

- the encoding is 7,824 trajectories and 193 GB (vs 356 GB for min 32);
- the PCA fit sample was 645,792 tokens (about 41 per frame = 16 visual + 13 question + about 12 generated), explaining 98.81 % of the variance;
- training's final epoch 40 had loss 1.1029 and accuracy 74.8 %.

| Run | success | SPL | self-stop |
|---|---|---|---|
| `stageB_nocotMin0C3` (min 0) | **46.0 %** | 0.254 | 55.2 % |
| `stageB_nocotC3` (min 32) | 46.6 % | 0.248 | 54.6 % |
| paper no-CoT | 27.8 % | | |

```
min 0 − min 32     −0.6 %p   ±3.15p   0.2σ     ← indistinguishable
min 0 − paper     +18.2 %p   ±2.44p   7.5σ
```

**Verdict: x = 46.0 % ≥ 40 % → the minimum length is not the cause of the no-CoT gap.** The generated answer shrank to a single sentence of about 12 tokens on average, and the representation changed a lot (46 % less storage), yet success did not move. The same holds by distance.

```
distance  2-4 m          4-6 m          6+ m
min 0     69 % (111)     58 % (133)     30 % (256)
min 32    72 % (111)     59 % (133)     29 % (256)
```

**What this means.**

- Our policy's success is nearly insensitive to the length and content of the generated answer: CoT (47.4 %), no-CoT min 32 (46.6 %) and min 0 (46.0 %) fall within 1.4 %p.
- The CoT effect the paper reports (+14.1 %p) means the answer's content affects the policy. In our reproduction, that path itself does not seem to operate.
- The remaining candidates for the no-CoT gap are C.8's (2) PCA basis, (3) prompt wrapping and (4) seed variance.

## C.11 Language-ablation evaluation — the policy uses the language span (finished 2026-10-02, aggregated 2026-10-06)

**Question.** CoT 47.4 %, no-CoT 46.6 % and no-CoT with minimum length 0 at 46.0 % fall within 1.4 %p.

- The success rate stays the same even when the generated answer changes from a 48-token explanation to a 12-token sentence.
- So we set up the hypothesis (H1) that the policy reads only the 16 visual tokens.
- The visual tokens come before the question, so with causal masking they are bit-for-bit identical in all three conditions.

**Method.** `stageB_cotFixC3` was rolled out again on the same 500 episodes.

- At every step the 16 visual tokens are built live.
- The question/answer span after them (62 tokens on average) is replaced with **that of a training frame that was looking for the same goal** (`build_language_pool.py`, about 1,450 frames per goal, `evaluate.py --ablate-language`).
- The donor frame is fixed by an episode and step seed, and answer generation is skipped.
- Job 20707: loaded in float16 split over two rtx2080 cards (`--split-gpus`), 4 shards in sequence, about 6.5 hours per shard.

| | success | SPL | self-stop | wrong stops | timeouts | mean steps |
|---|---|---|---|---|---|---|
| original (`stageB_cotFixC3`) | 47.4 % | 0.256 | 55.4 % | 40 | 223 | 291 |
| **language ablated** | **6.8 %** | 0.017 | 14.2 % | 37 | **429** | 463 |
| for reference: zero-token control (V.6) | 3.4 % | 0.015 | 23.2 % | | | |

```
ablated − original    −40.6 %p   16.2σ      same-episode pairs: both succeed 21, only original 216, only ablated 13
```

**Verdict: H1 rejected (but a precision confound is unresolved).** Replacing the language span with someone else's makes success collapse to near the zero-token floor.

- The way it collapses is **failing to stop**:
  - self-stops fall from 55 % to 14 %;
  - timeouts rise from 223 to 429;
  - wrong stops stay level, 40 vs 37.
- The policy seems to read the judgement "the goal is here" from the language span and stop on it.
- By object, only chair remains, at 22.4 %.

**The remaining confound.** This run used float16, while the original evaluation and the training representations used bfloat16.

- Ruling out precision as the cause of the drop needs either a non-ablated control in the same 2080 float16 setup, or an offline check of how often the policy acts the same on float16 and on stored representations of training frames (not run).
- Still, a drop of 40 %p down to near the floor is hard to produce from numerical precision alone.

**Read together with C.7–C.10.**

- The policy uses the language span, yet it is insensitive to CoT or answer length.
- What all three conditions have in common may be the information used: the state of the question tokens after seeing the image, or the answer's opening "Yes/No".
- Separating these requires splitting the ablated span into question tokens and generated tokens and replacing each separately.
