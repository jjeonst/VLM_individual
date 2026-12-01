"""Judge Appendix C: does VC-1's training recipe account for the gap to the paper?

Two settings separate this reproduction from the recipe PR2L says it inherited -- a gradient-norm
cap of 0.2 and an AdamW epsilon of 1e-5, neither of which was here. C3 turns both on and lands at
13.6 %, which the paper's 11.6 % cannot be told apart from. What C3 alone cannot say is which of
the two did it, and whether either did anything a different random seed would not have.

So the runs are read in a fixed order, set before any of them started:

  3. |base - base'| against |base - C3|. If changing only the seed moves the number as much as
     changing the recipe does, nothing below can be read. Checked first for that reason.
  1. C3 near 11.6 %                     -> the recipe accounts for the gap.
  2. C1 alone falls / C2 alone falls     -> says which half.
  4. none of them move                   -> the recipe is not the cause.

The expectation written down before running was C3 >> C1: Adam divides the gradient by its own
running magnitude, so with eps at 1e-8 a clipped gradient produces nearly the same step as an
unclipped one. Only when eps is large enough to dominate the denominator does the step become
proportional to the gradient, and only then does a cap bite. C1 falling as far as C3 would mean
that reading is wrong.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from pr2l.evaluate import CHECKPOINT_ROOT

PAPER, PAPER_N = 11.6, 2000

RUNS = [("base   (none · 1e-8, seed 0)", "stageB_image", "base"),
        ("base′  (none · 1e-8, seed 1)", "stageB_imgBase2", "base2"),
        ("C1     (0.2  · 1e-8)", "stageB_imgC1", "c1"),
        ("C2     (none · 1e-5)", "stageB_imgC2", "c2"),
        ("C3     (0.2  · 1e-5)", "stageB_imgC3", "c3")]


def rate(name: str) -> tuple[float, int] | None:
    for candidate in (f"{name}_eval.json", f"{name}_eval_val.json"):
        path = CHECKPOINT_ROOT / candidate
        if path.exists():
            rows = json.loads(path.read_text())
            return 100 * float(np.mean([r["success"] for r in rows])), len(rows)
    return None


def se(p: float, n: int) -> float:
    return 100 * math.sqrt((p / 100) * (1 - p / 100) / n)


def gap(a: tuple[float, int], b: tuple[float, int], label: str) -> float:
    d = a[0] - b[0]
    s = math.sqrt(se(*a) ** 2 + se(*b) ** 2)
    print(f"  {label:30s} {d:+6.1f}%p  ±{s:.2f}p  {abs(d) / s:4.1f}σ")
    return abs(d)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tolerance", type=float, default=3.0)
    args = parser.parse_args()

    found: dict[str, tuple[float, int]] = {}
    print(f"{'run':30s} {'success':>8s} {'episodes':>8s} {'vs paper':>9s}")
    for label, name, key in RUNS:
        got = rate(name)
        if got is None:
            print(f"  {label:28s} {'missing':>8s}")
            continue
        found[key] = got
        print(f"  {label:28s} {got[0]:7.1f}% {got[1]:8d} {got[0] / PAPER:8.2f}x")
    print(f"  {'paper':28s} {PAPER:7.1f}% {PAPER_N:8d}")

    need = {"base", "base2", "c3"}
    if not need <= set(found):
        print(f"\n[C] cannot judge yet — {sorted(need - set(found))} missing")
        return 1

    print("\n=== Comparisons ===")
    seed_gap = gap(found["base"], found["base2"], "seed   |base - base′|")
    recipe_gap = gap(found["base"], found["c3"], "recipe |base - C3|")
    gap(found["c3"], (PAPER, PAPER_N), "C3 - paper")
    for key, label in (("c1", "clip only |base - C1|"), ("c2", "eps only  |base - C2|")):
        if key in found:
            gap(found["base"], found[key], label)

    print("\n=== Verdict ===")
    # Criterion 3 first: it decides whether the rest can be read at all.
    if seed_gap >= recipe_gap:
        print("  (3) underpowered — changing only the seed moves the result as much as the recipe.")
        print("     The rest cannot be read before more seeds are run.")
        return 1
    print(f"  (3) pass — the recipe effect is {recipe_gap / max(seed_gap, 1e-9):.1f}x the seed effect")

    near = abs(found["c3"][0] - PAPER) <= args.tolerance
    if near:
        covered = found["base"][0] - found["c3"][0]
        total = found["base"][0] - PAPER
        print(f"  (1) C3 is near the paper — the recipe covers {covered:.1f}%p of the {total:.1f}%p gap "
              f"({100 * covered / total:.0f}%).")
    else:
        print(f"  (4) C3 ({found['c3'][0]:.1f}%) is not near the paper. The recipe does not "
              "explain the gap.")

    if {"c1", "c2"} <= set(found):
        d1 = found["base"][0] - found["c1"][0]
        d2 = found["base"][0] - found["c2"][0]
        print(f"\n  (2) decomposition — clip only {d1:+.1f}%p | eps only {d2:+.1f}%p | "
              f"both {found['base'][0] - found['c3'][0]:+.1f}%p")
        # A sum well below the joint effect means the two are not independent -- which is what
        # the mechanism predicts, eps being what lets the cap take hold.
        joint = found["base"][0] - found["c3"][0]
        print(f"     sum of single effects {d1 + d2:+.1f}%p vs both together {joint:+.1f}%p")
        if d1 + d2 < joint - 2:
            print("     -> together is larger. The two settings interact, which fits the reading")
            print("        that clipping only bites once eps is large.")
        elif abs(d1) > abs(d2):
            print("     -> clipping carries most of it.")
        else:
            print("     -> eps carries most of it.")
    else:
        print("\n  (2) C1 and C2 are not in yet, so no decomposition.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
