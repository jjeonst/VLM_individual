# checks — reproduction checks

Code that confirms the reproduction runs correctly. Rerun these when a result looks wrong or the environment changes. The numbers are experiment numbers from Appendix W of `docs/IMPLEMENTATION.md`.

| File | What it checks |
|---|---|
| `verify_replay.py` | Does replaying a demonstration put the agent where the person actually walked? |
| `validate_env.py` | (1-A) Does the same policy give the same result inside habitat-lab's official environment as in our evaluation loop? |
| `validate_representation.py` | (3-A) Is the representation built at evaluation time the same as the one stored for training? |
| `validate_conditions.py` | (5-A, 5-B) Are two compared conditions really identical apart from the representation? |
