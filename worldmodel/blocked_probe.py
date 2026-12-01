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
CENTER = (5, 6, 9, 10)       # the central 2x2 of the 4x4 visual grid, row-major
GRID_DIM = 256               # per-token PCA width for the full-grid features
PCA_TRAJECTORIES = 150       # training trajectories the per-token basis is fitted on
ROLLOUT_TEST_SCENES = 7      # rollout buildings held out when training on rollouts (of 20)
ROLLOUT_VAL_SCENES = 3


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

    rollout_features(args.suffix, started)
    return 0


def rollout_features(suffix: str, started: float) -> None:
    kinds = {r["episode"]: r["kind"] for r in json.loads(TIMEOUT_EPISODES.read_text())}
    parts = []
    for path in sorted(ROLLOUT_STATES.glob("*.npz")):
        state = np.load(path)
        rows = forward_rows(state["pose"], state["actions"])
        if len(rows["step"]) == 0:
            continue
        step = rows["step"]
        parts.append({**rows, "summary": state["x"][step, :SUMMARY_DIM], "lstm": state["h"][step],
                      "kind": np.full(len(step), kinds.get(path.stem, "unknown")),
                      "scene": np.full(len(step), str(state["scene"]))})
    rollouts = stack(parts)
    np.savez(OUT / f"rollouts{suffix}.npz", **rollouts)
    print(f"[features] rollouts: {len(parts)} episodes, {len(rollouts['step']):,} forward steps, "
          f"blocked {100 * np.mean(rollouts['moved'] < BLOCKED_M):.1f}%  ({time.time() - started:.0f}s)",
          flush=True)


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


def spatial_tokens(root: Path, record: dict) -> np.ndarray:
    """The 16 pooled visual tokens of every frame, kept in their 4x4 layout: [T, 16, D]."""
    tokens, offsets = dataset.read_tokens(dataset.trajectory_paths(record, root)[0])
    return tokens[offsets[:-1, None] + np.arange(VISUAL_TOKENS)]


def fit_token_pca(root: Path, records: list[dict]) -> tuple[np.ndarray, np.ndarray, float]:
    """One basis shared by all 16 grid positions, from every visual token of `records`."""
    total, outer, count = None, None, 0
    for record in records:
        tokens = spatial_tokens(root, record)
        flat = tokens.reshape(-1, tokens.shape[-1]).astype(np.float64)
        total = flat.sum(0) if total is None else total + flat.sum(0)
        outer = flat.T @ flat if outer is None else outer + flat.T @ flat
        count += len(flat)
    mean = total / count
    covariance = outer / count - np.outer(mean, mean)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1][:GRID_DIM]
    kept = float(values[order].sum() / values.sum())
    return mean.astype(np.float32), vectors[:, order].astype(np.float32), kept


def spatial(args) -> int:
    """Features that keep where in the view things are, instead of averaging the tokens away."""
    started = time.time()
    records = dataset.read_manifest(VLM_ROOT)[::DEMO_STRIDE]
    if args.limit:
        records = records[: args.limit]
    role = {r["episode_id"]: str(np.load(DEMO_STATES / f"{r['episode_id']}.npz")["role"]) for r in records}
    train = [r for r in records if role[r["episode_id"]] == "train"]
    train = train[:: max(1, len(train) // PCA_TRAJECTORIES)][:PCA_TRAJECTORIES]
    bases = {}
    for name, root in (("vlm", VLM_ROOT), ("image", IMAGE_ROOT)):
        bases[name] = fit_token_pca(root, train)
        print(f"[spatial] {name}: per-token PCA to {GRID_DIM} from {len(train)} training trajectories "
              f"keeps {100 * bases[name][2]:.1f}% of the variance  ({time.time() - started:.0f}s)", flush=True)

    def rows_of(record: dict) -> dict[str, np.ndarray] | None:
        state = np.load(DEMO_STATES / f"{record['episode_id']}.npz")
        step = forward_rows(state["pose"], state["actions"])["step"]
        if len(step) == 0:
            return None
        out = {"step": step}
        for name, root in (("vlm", VLM_ROOT), ("image", IMAGE_ROOT)):
            tokens = spatial_tokens(root, record)[step]
            mean, basis, _ = bases[name]
            out[f"{name}_center"] = tokens[:, CENTER].reshape(len(step), -1).astype(np.float16)
            out[f"{name}_grid"] = ((tokens.astype(np.float32) - mean) @ basis).reshape(len(step), -1).astype(np.float16)
        return out

    parts = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for number, rows in enumerate(pool.map(rows_of, records), start=1):
            if rows is not None:
                parts.append(rows)
            if number % 100 == 0:
                print(f"[spatial] demos {number}/{len(records)}  {time.time() - started:.0f}s", flush=True)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez(OUT / f"demos_spatial{args.suffix}.npz", **out)
    print(f"[spatial] {len(parts)} trajectories, {len(out['step']):,} forward steps, "
          + ", ".join(f"{k} {v.shape[1]}" for k, v in out.items() if k != "step"), flush=True)
    rollout_features(args.suffix, started)
    return 0


class Columns:
    """Read named columns lazily from several aligned .npz files."""

    def __init__(self, *paths: Path):
        self.files = [np.load(p) for p in paths if p.exists()]

    def __contains__(self, key: str) -> bool:
        return any(key in f.files for f in self.files)

    def __getitem__(self, key: str) -> np.ndarray:
        for f in self.files:
            if key in f.files:
                return f[key]
        raise KeyError(key)


def probe(args) -> int:
    demos = Columns(OUT / f"demos{args.suffix}.npz", OUT / f"demos_spatial{args.suffix}.npz")
    rollouts = Columns(OUT / f"rollouts{args.suffix}.npz")
    if "vlm_center" in demos and not np.array_equal(demos["step"], demos.files[1]["step"]):
        raise RuntimeError("demos.npz and demos_spatial.npz rows are not aligned")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(0)
    roll_prev, roll_kind = rollouts["prev_blocked"], rollouts["kind"]

    if args.train_on == "demos":
        train_src, roles = demos, demos["role"]
        split = {role: np.flatnonzero(roles == role) for role in ("train", "val", "test")}
        test_roll = np.arange(len(rollouts["step"]))
        tests = {
            "demo/all": ("demo", split["test"]),
            "demo/first_contact": ("demo", split["test"][~demos["prev_blocked"][split["test"]]]),
        }
    else:
        # Rollout scenes, split once: a third of the buildings never seen in training.
        scenes = np.unique(rollouts["scene"])
        order = rng.permutation(len(scenes))
        test_scenes = set(scenes[order[:ROLLOUT_TEST_SCENES]])
        val_scenes = set(scenes[order[ROLLOUT_TEST_SCENES:ROLLOUT_TEST_SCENES + ROLLOUT_VAL_SCENES]])
        where = lambda chosen: np.flatnonzero(np.isin(rollouts["scene"], list(chosen)))
        train_src = rollouts
        split = {"test": where(test_scenes), "val": where(val_scenes),
                 "train": where(set(scenes) - test_scenes - val_scenes)}
        test_roll = split["test"]
        tests = {}
    tests.update({
        "rollout/all": ("rollout", test_roll),
        "rollout/first_contact": ("rollout", test_roll[~roll_prev[test_roll]]),
        "rollout/stuck_episodes": ("rollout", test_roll[roll_kind[test_roll] == "stuck"]),
    })
    if len(split["train"]) > MAX_TRAIN_STEPS:
        split["train"] = np.sort(rng.choice(split["train"], MAX_TRAIN_STEPS, replace=False))
    print(f"[probe] trained on {args.train_on}: " + ", ".join(f"{r} {len(i):,}" for r, i in split.items())
          + " | tests " + ", ".join(f"{t} {len(i):,}" for t, (_, i) in tests.items()), flush=True)

    sets = [s for s in args.sets.split(",") if s in train_src]
    report = {"train_on": args.train_on, "thresholds": {}, "counts": {}}
    for threshold in THRESHOLDS:
        label = {"demo": (demos["moved"] < threshold).astype(np.int64),
                 "rollout": (rollouts["moved"] < threshold).astype(np.int64)}
        source_label = label["demo"] if args.train_on == "demos" else label["rollout"]
        report["counts"][f"{threshold:g}"] = {
            name: {"steps": int(len(idx)), "blocked": int(label[src][idx].sum())}
            for name, (src, idx) in tests.items()}
        results = {}
        for name in sets:
            column = train_src[name]
            train_x = column[split["train"]].astype(np.float32)
            mean, std = train_x.mean(0), train_x.std(0)
            std = np.where(std < 1e-3, 1.0, std)
            to = lambda a: torch.from_numpy((a.astype(np.float32) - mean) / std).to(device)
            tx, ty = to(train_x), torch.from_numpy(source_label[split["train"]]).to(device)
            del train_x
            best = None
            for lam in LAMBDAS:
                model = fit(tx, ty, 2, lam)
                with torch.no_grad():
                    pred = model(to(column[split["val"]])).argmax(1).cpu().numpy()
                value = balanced_accuracy(pred, source_label[split["val"]], 2)
                if best is None or (np.isfinite(value) and not value <= best[0]):
                    best = (value, lam, model)
            _, lam, model = best
            del tx
            results[name] = {"lambda": lam}
            for test, (src, idx) in tests.items():
                data = demos if src == "demo" else rollouts
                if name not in data or len(idx) == 0:
                    continue
                values = data[name] if data is not train_src else column
                with torch.no_grad():
                    pred = model(to(values[idx])).argmax(1).cpu().numpy()
                value, sigma = score(pred, label[src][idx], data["traj"][idx], rng)
                results[name][test] = {"bacc": value, "sigma": sigma}
            line = "  ".join(f"{t} {results[name][t]['bacc']:.3f}±{results[name][t]['sigma']:.3f}"
                             for t in tests if t in results[name])
            print(f"[probe] <{threshold:g} m  {name:12s} λ {lam:g}  {line}", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        report["thresholds"][f"{threshold:g}"] = results
    target = OUT / f"report{args.suffix}{args.tag}.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[probe] saved {target}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["features", "spatial", "probe"])
    parser.add_argument("--limit", type=int, default=None, help="demonstrations, for a smoke run")
    parser.add_argument("--suffix", default="", help="added to input and output names, e.g. _smoke")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--train-on", choices=["demos", "rollouts"], default="demos")
    parser.add_argument("--sets", default="vlm,vlm_visual,image,summary,lstm,prev",
                        help="comma-separated feature columns to probe")
    parser.add_argument("--tag", default="", help="added to the report name")
    args = parser.parse_args()
    return {"features": features, "spatial": spatial, "probe": probe}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())
