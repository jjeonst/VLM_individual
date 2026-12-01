# analysis — analysis experiments

Code that asks the trained policy or the VLM representation a question and measures the answer. Results go to `/data/topovlm/probes/`.

**TopoPrompt step 1 (2026-11)**

| File | Question |
|---|---|
| `place_graph.py` | (shared) Builds the place graph from the walked path and writes the S1/S2 prefix sentences. |
| `probe_lstm.py` | 1-a. Does the policy's LSTM remember past positions and revisits? |
| `probe_prefix.py` | 1-c. Does a sentence placed before the question reach the question/answer positions the policy reads? |
| `probe_rooms.py` | 1-d a. Does the VLM name the room the agent is in? |
| `probe_doors.py` | 1-d b. Does the VLM see that a doorway is blocked? |
| `probe_timeouts.py` | Are timeout failures the agent stuck in place, or wandering? Writes the report figures to `docs/figures/`. |

**Reproduction-gap analyses (2026-08 to 10)**

| File | Question |
|---|---|
| `probe_answer_length.py` | Does the 32-token generation minimum turn no-CoT into CoT in effect? |
| `probe_decoding.py` | Measures three candidate causes of the no-CoT gap (top-k, PCA basis, prompt format) in one run. |
| `compare_answers.py` | Compares the paper's example VLM answers with the answers our encoding produced. |
| `compare_probe_models.py` | Asks two Prismatic checkpoints about the same frames and compares answer formats. |
| `build_language_pool.py` | Builds the pool of other frames' question/answer representations used by the language-ablation evaluation. |
| `attention.py` | Which tokens does the policy's frame summary attend to? |

**Representation figure (paper Appendix H.2)** — `rollout.py` walks shortest paths, `figure_encode.py` encodes them three ways, and `figure_plot.py` draws the figure.
