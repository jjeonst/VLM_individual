# VLM_individual — indoor object search from VLM representations

This repository reproduces PR2L ([arXiv:2402.02651](https://arxiv.org/abs/2402.02651)) on Habitat ObjectNav and builds follow-up research on top of it. PR2L feeds the hidden states of a frozen vision-language model (VLM) to a navigation policy as its input.

- **Reproduction:** on our fixed 500 evaluation episodes, success is 47.4 % with CoT and 46.0 % without CoT. The paper reports 41.9 % and 27.8 %.
- **Follow-up research:** we first tested TopoPrompt, which tells the VLM in a sentence about the space the agent has already walked through. The failure analysis then showed that most failures are not memory failures. They are the agent getting stuck in place: 192 of 224 timeouts.
- **Current direction:** we are moving to a model that predicts what an action will do (a world model) on top of the VLM representation, and to correcting that model with sentences.

Discussion and result reports live in the dated tabs of the design artifact (TopoPrompt design document).

## Folders

| Folder | Role |
|---|---|
| `pr2l/` | **The reproduction itself.** Get demonstrations → render frames → encode with the VLM → PCA → train the policy → evaluate. Every other folder imports from this one. |
| `analysis/` | **Analysis experiments.** Code that asks the trained policy or the VLM representation a question and measures the answer: TopoPrompt probes, failure analysis, reproduction-gap analyses, the representation figure. |
| `checks/` | **Reproduction checks.** Confirms that replay, the evaluation environment and the train/eval representations agree. Rerun these when a result looks wrong. |
| `tools/` | **Helpers.** Join sharded evaluations, pick evaluation subsets, watch slurm jobs. |
| `slurm/` | **Cluster job scripts.** `sbatch` scripts that run the code above on GPU nodes. The file name names the code it runs (`probe_lstm.slurm` → `analysis/probe_lstm.py`). |
| `worldmodel/` | **World model.** Predicts what an action will do (stage 1: will this forward step be blocked?), on top of the VLM representation. The current line of work. |
| `docs/` | **Documents.** Reproduction spec (`IMPLEMENTATION.md`), reproduction plan (`PLAN.md`), paper notes, VLM architecture, and the figures used in reports. Paper PDFs in `docs/papers/` are kept out of git. |

## Which file does what

| To do this | File | slurm |
|---|---|---|
| Download the human demonstrations and take the paper's subsample | `pr2l/subsample.py` | (CPU, run directly) |
| Replay demonstrations in the simulator into frames, actions and poses | `pr2l/render.py` | `render_all.slurm` |
| Ask the VLM about each frame and store its hidden states | `pr2l/vlm_features.py`, `pr2l/encode.py` | `encode_fit.slurm` → `encode_all.slurm` |
| Fit the 4096 → 1024 PCA basis | `pr2l/pca.py` | `encode_fit.slurm` |
| Convert stored representations into arrays for training | `pr2l/convert_npy.py` | `stage_convert.slurm` |
| Train the policy | `pr2l/policy.py`, `pr2l/dataset.py`, `pr2l/train.py` | `stage_train.slurm`, `train_condition.slurm` |
| Evaluate in unseen buildings (500 episodes) | `pr2l/evaluate.py` | `evaluate_val.slurm`, `evaluate_shard.slurm` |
| Evaluate and also save LSTM states and poses | `pr2l/evaluate.py --save-states` | `evaluate_states.slurm` |
| Language ablation (swap the question/answer positions) | `analysis/build_language_pool.py`, `pr2l/evaluate.py --ablate-language` | `evaluate_ablation.slurm` |
| Does the LSTM remember the walked path? (1-a) | `analysis/probe_lstm.py` | `probe_lstm.slurm` |
| Does a prefix sentence reach the question/answer positions? (1-c) | `analysis/probe_prefix.py`, `analysis/place_graph.py` | `probe_prefix.slurm` → `probe_prefix_fit.slurm` |
| How often does the VLM name the room correctly? (1-d a) | `analysis/probe_rooms.py` | `probe_rooms.slurm` |
| Does the VLM see a blocked doorway? (1-d b) | `analysis/probe_doors.py` | `probe_doors.slurm` |
| Classify timeout failures (stuck, wandering) | `analysis/probe_timeouts.py` | (CPU, run directly) |
| Join a sharded evaluation | `tools/merge_eval.py` | — |
| Watch submitted slurm jobs | `tools/watchdog.sh` | — |

## How to run

Run everything as a module from the repository root.

```bash
conda activate topovlm
python -m pr2l.evaluate --run-name stageB_nocotMin0C3 --condition nocot_min0 --split val --episodes 500
```

GPU work goes through slurm. First run the job briefly on bml-dev01 (two RTX 3090s) to check memory and speed. Then rsync the code to bml-head and submit.

```bash
rsync -a -c --exclude .git --exclude __pycache__ /home/jonghoon/Projects/VLM_individual/ 10.141.0.1:/home/jonghoon/Projects/VLM_individual/
ssh bml-head "cd /home/jonghoon/Projects/VLM_individual && RUN_NAME=... CONDITION=... sbatch slurm/evaluate_val.slurm"
```

dev01's `/home` is not shared with the compute nodes, so the rsync is needed before every submission.

- Use `-c` (compare checksums), not `--update`. The two machines' clocks differ, and `--update` once skipped a file that had just been edited.
- Do not use `--delete`.

## Where data and results live

Only code is in git. Data, checkpoints and logs are all under `/data/topovlm`.

| Path | Contents |
|---|---|
| `/data/topovlm/habitat/` | demonstration episodes, rendered frames, VLM representations (`embeddings/`) |
| `/data/topovlm/checkpoints/pr2l_phase4/` | trained policies (`*.pt`), training histories, evaluation results (`*_eval_val.json`) |
| `/data/topovlm/probes/` | analysis results (`lstm/`, `prefix/`, `rooms/`, `doors/`, `timeouts/`) |
| `/data/topovlm/slurm_logs/` | slurm job logs |
| `/data/topovlm/vlm_weights/` | Prismatic VLM weights |

The reference policy is `stageB_nocotMin0C3` (no CoT, minimum 0 generated tokens, 46.0 % success).

## Earlier code

The tag `archive/pre-cleanup-2026-12` keeps two things:

- the earlier attempts from June to August 2026 (initial scaffold, surveys, phases 1–3, `nav_baseline`);
- the `vlm_topology_test/phase4` layout as it was before the 2026-12 cleanup.

To restore a file from it:

```bash
git checkout archive/pre-cleanup-2026-12 -- <path>
```
