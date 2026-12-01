# tools — helpers

| File | What it does |
|---|---|
| `merge_eval.py` | Joins an evaluation run in several shards and reports success and SPL as one run. |
| `merge_1a.py` | Joins the shards of check 1-A and compares them with our evaluation loop. |
| `merge_recipe.py` | Gathers and judges the training-recipe experiment (Appendix C). |
| `merge_campaign.py` | Reads out the 2026-09-10 CoT/no-CoT retraining runs. |
| `pick_subset.py` | Picks a subset of episodes from a finished evaluation so a cheaper run can be compared against it. |
| `watchdog.sh` | Reports start, finish and errors of submitted slurm jobs, and cancels jobs that are stuck. `tools/watchdog.sh JOBID...` |
