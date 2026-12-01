"""Can the agent tell, before stepping forward, that the step will be blocked? (world model, stage 1)

The 11/04b failure analysis found that 192 of the policy's 224 timeouts are the agent stuck in
place, pressing forward into an obstacle: 79 % of its forward steps there move nothing, and a
free heading was always available. The LSTM state already reads "I was just blocked" at
balanced accuracy 0.87-0.88, so the policy knows about the past. What it lacks is a model of
what an action will do. This stage asks for the smallest such model: p(blocked | z_t, forward).

**features** (CPU). For every fourth demonstration, and for all 500 rollouts of the reference
policy saved by `evaluate.py --save-states`, keeps one row per forward step that has a next pose:

    vlm         mean over every token the policy reads (visual 16 + question + answer), from the
                stored no-CoT min-0 embeddings: the frozen VLM's own view, no policy training
    vlm_visual  mean over the 16 pooled visual tokens only
    image       mean over the 16 tokens of the image-encoder condition (vision backbone alone)
    summary     the policy's frame summary (first 1024 columns of the LSTM input `x`); trained
                to imitate actions, so it may already encode "people go forward here"
    lstm        the top LSTM layer's output `h`: everything the policy has accumulated
    prev        previous-step baseline: was the previous step a blocked forward, plus the
                previous action one-hot. A predictor that only learned "blocked again" scores here

Rollouts carry only `summary`, `lstm` and `prev` (the raw tokens are not saved during evaluation).

**probe** (GPU or CPU). Class-balanced logistic regression per feature set, trained on the
demonstrations of training scenes, regularisation chosen on validation scenes, scored by balanced
accuracy on unseen scenes and on the rollouts. Two test subsets matter most:

    all            every forward step
    first_contact  steps whose previous step was not a blocked forward: the obstacle has not
                   been hit yet, so "blocked again" cannot help and only foresight can

The label is "moved less than BLOCKED_M" (the 11/04b rule). It is recomputed at 0.05 m and
0.125 m (half a step) to show how much the result depends on that threshold.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from analysis.probe_lstm import BOOTSTRAP, LAMBDAS, MAX_TRAIN_STEPS, balanced_accuracy, fit
from pr2l import dataset

HABITAT_ROOT = Path("/data/topovlm/habitat")
EMBEDDINGS = HABITAT_ROOT / "embeddings"
VLM_ROOT = EMBEDDINGS / "pr2l_habitat_web_hd_nocot_min0"
IMAGE_ROOT = EMBEDDINGS / "pr2l_habitat_web_hd_image_encoder"
DEMO_STATES = Path("/data/topovlm/probes/lstm/stageB_nocotMin0C3")
ROLLOUT_STATES = Path("/data/topovlm/probes/lstm/stageB_nocotMin0C3_rollout")
TIMEOUT_EPISODES = Path("/data/topovlm/probes/timeouts/episodes.json")
OUT = Path("/data/topovlm/probes/blocked")

FORWARD = 1                  # pr2l.evaluate.MOVE_FORWARD
BLOCKED_M = 1e-3             # 11/04b rule: a forward step that moved less than this did not move
THRESHOLDS = (BLOCKED_M, 0.05, 0.125)
VISUAL_TOKENS = 16
SUMMARY_DIM = 1024           # x = [frame summary 1024 | side inputs 4 x 32]
DEMO_STRIDE = 4


def forward_rows(pose: np.ndarray, actions: np.ndarray) -> dict[str, np.ndarray]:
    """Forward steps with a next pose, how far each moved, and whether the previous one stuck."""
    moved = np.linalg.norm(np.diff(pose[:, :3].astype(np.float64), axis=0), axis=1)
    steps = np.flatnonzero(actions[:-1] == FORWARD)
    stuck = (actions[:-1] == FORWARD) & (moved < BLOCKED_M)
    prev_blocked = np.zeros(len(actions), dtype=bool)
    prev_blocked[1:len(stuck) + 1] = stuck
    prev_action = np.zeros((len(actions), 4), dtype=np.float32)
    prev_action[np.arange(1, len(actions)), actions[:-1]] = 1.0
    prev = np.concatenate([prev_blocked[:, None].astype(np.float32), prev_action], axis=1)
    return {"step": steps, "moved": moved[steps], "prev_blocked": prev_blocked[steps],
            "prev": prev[steps]}


def token_means(root: Path, record: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame mean over all tokens and over the first 16 (pooled visual) tokens."""
    tokens, offsets = dataset.read_tokens(dataset.trajectory_paths(record, root)[0])
    tokens = tokens.astype(np.float32)
    counts = np.diff(offsets)
    whole = np.add.reduceat(tokens, offsets[:-1], axis=0) / counts[:, None]
    starts = offsets[:-1]
    visual = np.stack([tokens[s:s + VISUAL_TOKENS].mean(0) for s in starts])
    return whole, visual


def demo_rows(record: dict) -> dict[str, np.ndarray] | None:
    state = np.load(DEMO_STATES / f"{record['episode_id']}.npz")
    rows = forward_rows(state["pose"], state["actions"])
    if len(rows["step"]) == 0:
        return None
    step = rows["step"]
    vlm, vlm_visual = token_means(VLM_ROOT, record)
    image, _ = token_means(IMAGE_ROOT, record)
    if not (len(vlm) == len(image) == len(state["actions"])):
        raise RuntimeError(f"{record['episode_id']}: frame counts disagree "
                           f"({len(vlm)}, {len(image)}, {len(state['actions'])})")
    return {**rows,
            "vlm": vlm[step].astype(np.float16), "vlm_visual": vlm_visual[step].astype(np.float16),
            "image": image[step].astype(np.float16),
            "summary": state["x"][step, :SUMMARY_DIM], "lstm": state["h"][step],
            "role": np.full(len(step), str(state["role"])), "scene": np.full(len(step), str(state["scene"]))}


def stack(parts: list[dict]) -> dict[str, np.ndarray]:
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["traj"] = np.concatenate([np.full(len(p["step"]), i) for i, p in enumerate(parts)])
    return out


def features(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    records = dataset.read_manifest(VLM_ROOT)[::DEMO_STRIDE]
    if args.limit:
        records = records[: args.limit]
    started = time.time()
    parts = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for number, rows in enumerate(pool.map(demo_rows, records), start=1):
            if rows is not None:
                parts.append(rows)
            if number % 100 == 0:
                print(f"[features] demos {number}/{len(records)}  {time.time() - started:.0f}s", flush=True)
    demos = stack(parts)
    np.savez(OUT / f"demos{args.suffix}.npz", **demos)
    print(f"[features] demos: {len(parts)} trajectories, {len(demos['step']):,} forward steps, "
          f"blocked {100 * np.mean(demos['moved'] < BLOCKED_M):.1f}%", flush=True)

    kinds = {r["episode"]: r["kind"] for r in json.loads(TIMEOUT_EPISODES.read_text())}
    parts = []
    for path in sorted(ROLLOUT_STATES.glob("*.npz")):
        state = np.load(path)
        rows = forward_rows(state["pose"], state["actions"])
        if len(rows["step"]) == 0:
            continue
        step = rows["step"]
        parts.append({**rows, "summary": state["x"][step, :SUMMARY_DIM], "lstm": state["h"][step],
                      "kind": np.full(len(step), kinds.get(path.stem, "unknown"))})
    rollouts = stack(parts)
    np.savez(OUT / f"rollouts{args.suffix}.npz", **rollouts)
    print(f"[features] rollouts: {len(parts)} episodes, {len(rollouts['step']):,} forward steps, "
          f"blocked {100 * np.mean(rollouts['moved'] < BLOCKED_M):.1f}%  ({time.time() - started:.0f}s)",
          flush=True)
    return 0


def score(pred: np.ndarray, true: np.ndarray, traj: np.ndarray, rng) -> tuple[float, float]:
    """Balanced accuracy and its bootstrap sigma over trajectories."""
    value = balanced_accuracy(pred, true, 2)
    groups = [np.flatnonzero(traj == k) for k in np.unique(traj)]
    boots = []
    for _ in range(BOOTSTRAP):
        take = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boots.append(balanced_accuracy(pred[take], true[take], 2))
    boots = np.asarray(boots)
    return value, float(np.nanstd(boots)) if np.isfinite(boots).any() else float("nan")


def probe(args) -> int:
    demos = dict(np.load(OUT / f"demos{args.suffix}.npz"))
    rollouts = dict(np.load(OUT / f"rollouts{args.suffix}.npz"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(0)
    split = {role: np.flatnonzero(demos["role"] == role) for role in ("train", "val", "test")}
    if len(split["train"]) > MAX_TRAIN_STEPS:
        split["train"] = np.sort(rng.choice(split["train"], MAX_TRAIN_STEPS, replace=False))
    print("[probe] forward steps: " + ", ".join(f"{r} {len(i):,}" for r, i in split.items())
          + f" | rollouts {len(rollouts['step']):,}", flush=True)

    feature_sets = ("vlm", "vlm_visual", "image", "summary", "lstm", "prev")
    report = {"thresholds": {}, "counts": {}}
    for threshold in THRESHOLDS:
        label = {"demo": (demos["moved"] < threshold).astype(np.int64),
                 "rollout": (rollouts["moved"] < threshold).astype(np.int64)}
        tests = {
            "demo/all": ("demo", split["test"]),
            "demo/first_contact": ("demo", split["test"][~demos["prev_blocked"][split["test"]]]),
            "rollout/all": ("rollout", np.arange(len(rollouts["step"]))),
            "rollout/first_contact": ("rollout", np.flatnonzero(~rollouts["prev_blocked"])),
            "rollout/stuck_episodes": ("rollout", np.flatnonzero(rollouts["kind"] == "stuck")),
        }
        report["counts"][f"{threshold:g}"] = {
            name: {"steps": int(len(idx)), "blocked": int(label[src][idx].sum())}
            for name, (src, idx) in tests.items()}
        results = {}
        for name in feature_sets:
            to_float = lambda a: a.astype(np.float32)
            train_x = to_float(demos[name][split["train"]])
            mean, std = train_x.mean(0), train_x.std(0)
            std = np.where(std < 1e-3, 1.0, std)
            to = lambda a: torch.from_numpy((to_float(a) - mean) / std).to(device)
            tx, ty = to(demos[name][split["train"]]), torch.from_numpy(label["demo"][split["train"]]).to(device)
            best = None
            for lam in LAMBDAS:
                model = fit(tx, ty, 2, lam)
                with torch.no_grad():
                    pred = model(to(demos[name][split["val"]])).argmax(1).cpu().numpy()
                value = balanced_accuracy(pred, label["demo"][split["val"]], 2)
                if best is None or (np.isfinite(value) and not value <= best[0]):
                    best = (value, lam, model)
            _, lam, model = best
            results[name] = {"lambda": lam}
            for test, (src, idx) in tests.items():
                data = demos if src == "demo" else rollouts
                if name not in data or len(idx) == 0:
                    continue
                with torch.no_grad():
                    pred = model(to(data[name][idx])).argmax(1).cpu().numpy()
                value, sigma = score(pred, label[src][idx], data["traj"][idx], rng)
                results[name][test] = {"bacc": value, "sigma": sigma}
            line = "  ".join(f"{t} {results[name][t]['bacc']:.3f}±{results[name][t]['sigma']:.3f}"
                             for t in tests if t in results[name])
            print(f"[probe] <{threshold:g} m  {name:10s} λ {lam:g}  {line}", flush=True)
        report["thresholds"][f"{threshold:g}"] = results
    target = OUT / f"report{args.suffix}.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[probe] saved {target}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["features", "probe"])
    parser.add_argument("--limit", type=int, default=None, help="demonstrations, for a smoke run")
    parser.add_argument("--suffix", default="", help="added to output names, e.g. _smoke")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    return features(args) if args.mode == "features" else probe(args)


if __name__ == "__main__":
    raise SystemExit(main())
