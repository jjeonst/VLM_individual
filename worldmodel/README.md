# worldmodel — predicting what an action will do

The 11/04b failure analysis found that most timeouts are the agent stuck pressing forward into an obstacle, even though the policy's LSTM knows it was just blocked. The diagnosis is that the policy has no model of what an action will do. This folder builds that model step by step, on top of the frozen VLM representation.

| File | What it does |
|---|---|
| `blocked_probe.py` | Stage 1. Predicts, before a forward step, whether it will be blocked, from five inputs: the raw VLM tokens, their visual part, the image encoder alone, the policy's frame summary and its LSTM state. Scored on unseen scenes and on the policy's own rollouts, including steps before the first contact with an obstacle. Modes: `features` (mean-pooled inputs), `spatial` (central 2x2 tokens and the full grid), `probe` (`--train-on demos` or `rollouts`). Results go to `/data/topovlm/probes/blocked/`. |
