"""Stage 1 recheck: does any input foresee a collision the agent has not had yet?

`blocked_probe.py` calls a step "first contact" when the *previous step* was not a blocked forward.
That still admits blocked forward -> turn -> forward at the same spot, where an input that merely
remembers the earlier collision can score well. Turning does not move the agent, so the clean test
is about the previous *forward* step, however many turns ago it was:

    new_contact    the last forward step moved (or this is the first forward of the episode)
    last_forward   baseline rule: predict "blocked" exactly when the last forward step was blocked.
                   It is 0.5 on new_contact by construction

Refits the 1 mm probes of `blocked_probe.py` with the regularisation its reports already chose (so
`first_contact` should reproduce the reported value) and scores them on the stricter subset too.
Reads the saved features and reports, writes `report_contact.json`. CPU is enough.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from analysis.probe_lstm import fit
from worldmodel.blocked_probe import (BLOCKED_M, OUT, ROLLOUT_TEST_SCENES, ROLLOUT_VAL_SCENES, Columns,
                                      score)


def last_forward_blocked(moved: np.ndarray, traj: np.ndarray) -> np.ndarray:
    """Rows are the forward steps in time order, so the previous row is the previous forward step."""
    out = np.zeros(len(moved), dtype=bool)
    out[1:] = (moved[:-1] < BLOCKED_M) & (traj[1:] == traj[:-1])
    return out


def main() -> int:
    demos = Columns(OUT / "demos.npz", OUT / "demos_spatial.npz")
    rollouts = Columns(OUT / "rollouts.npz")
    data = {}
    for name, source in (("demo", demos), ("rollout", rollouts)):
        moved, traj = source["moved"], source["traj"]
        data[name] = {"source": source, "traj": traj, "label": (moved < BLOCKED_M).astype(np.int64),
                      "prev": source["prev_blocked"], "last": last_forward_blocked(moved, traj)}
    role = demos["role"]
    scenes = rollouts["scene"]
    names = np.unique(scenes)
    order = np.random.default_rng(0).permutation(len(names))    # the split of blocked_probe.probe
    held_out = np.isin(scenes, names[order[:ROLLOUT_TEST_SCENES]])
    val = np.isin(scenes, names[order[ROLLOUT_TEST_SCENES:ROLLOUT_TEST_SCENES + ROLLOUT_VAL_SCENES]])
    kind = rollouts["kind"]
    everything = np.ones(len(scenes), dtype=bool)

    def subsets(name: str, mask: np.ndarray) -> dict[str, np.ndarray]:
        d = data[name]
        out = {"all": mask, "first_contact": mask & ~d["prev"], "new_contact": mask & ~d["last"]}
        if name == "rollout":
            out["stuck_episodes"] = mask & (kind == "stuck")
        return {k: np.flatnonzero(v) for k, v in out.items()}

    rng = np.random.default_rng(0)
    report = {"counts": {}, "last_forward": {}, "probes": {}}
    tests = {"demo": subsets("demo", role == "test"), "rollout_all": subsets("rollout", everything),
             "rollout_held_out": subsets("rollout", held_out)}
    for test, groups in tests.items():
        d = data[test.split("_")[0]]
        for group, idx in groups.items():
            key = f"{test}/{group}"
            report["counts"][key] = {"steps": len(idx), "blocked": int(d["label"][idx].sum()),
                                     "blocked_after_blocked_forward": int((d["label"][idx] * d["last"][idx]).sum())}
            value, sigma = score(d["last"][idx].astype(np.int64), d["label"][idx], d["traj"][idx], rng)
            report["last_forward"][key] = {"bacc": value, "sigma": sigma}
            print(f"[rule] {key:32s} {report['counts'][key]}  {value:.3f}±{sigma:.3f}", flush=True)

    for file, train_on in (("report.json", "demo"), ("report_spatial.json", "demo"),
                           ("report_rollouts.json", "rollout")):
        chosen = json.loads((OUT / file).read_text())["thresholds"][f"{BLOCKED_M:g}"]
        train = np.flatnonzero(role == "train") if train_on == "demo" else np.flatnonzero(~held_out & ~val)
        for name, old in chosen.items():
            column = data[train_on]["source"][name]
            x = column[train].astype(np.float32)
            mean, std = x.mean(0), x.std(0)
            std = np.where(std < 1e-3, 1.0, std)
            model = fit(torch.from_numpy((x - mean) / std),
                        torch.from_numpy(data[train_on]["label"][train]), 2, old["lambda"])
            del x
            result = {"lambda": old["lambda"]}
            for test, groups in tests.items():
                where = test.split("_")[0]
                if (train_on == "demo") == (test == "rollout_held_out") or name not in data[where]["source"]:
                    continue
                values = column if where == train_on else data[where]["source"][name]
                for group, idx in groups.items():
                    with torch.no_grad():
                        pred = model(torch.from_numpy((values[idx].astype(np.float32) - mean) / std)).argmax(1).numpy()
                    value, sigma = score(pred, data[where]["label"][idx], data[where]["traj"][idx], rng)
                    result[f"{test}/{group}"] = {"bacc": value, "sigma": sigma}
            report["probes"][f"{train_on}:{name}"] = result
            print(f"[probe] {train_on}:{name:12s} " + "  ".join(
                f"{k} {v['bacc']:.3f}±{v['sigma']:.3f}" for k, v in result.items() if k != "lambda"), flush=True)
    (OUT / "report_contact.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[probe] saved {OUT / 'report_contact.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
