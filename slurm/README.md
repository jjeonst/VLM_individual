# slurm — cluster job scripts

Each file name names the code it runs. Every script runs `python -m <folder>.<file>` from the repository root. The code must be rsynced to bml-head before submission (see the top-level README). Logs go to `/data/topovlm/slurm_logs/`.

| Group | Scripts |
|---|---|
| Data | `render_all` |
| Encoding | `encode_fit` (PCA basis) → `encode_all`, `encode_vision` (image-encoder control) |
| Training | `stage_convert`, `convert_npy`, `stage_train` (convert and train in one job), `train_condition` |
| Evaluation | `evaluate_val`, `evaluate_shard`, `evaluate_states`, `evaluate_ablation` |
| World model | `blocked_probe` |
| Analysis | `probe_lstm`, `probe_prefix` → `probe_prefix_fit`, `probe_rooms`, `probe_doors`, `probe_answer_length`, `probe_decoding`, `attention`, `rollout` → `figure_encode` |
| Checks | `verify_replay`, `validate_env`, `validate_repr` |

The comment at the top of each script says what it does and why, and lists the environment variables it reads.
