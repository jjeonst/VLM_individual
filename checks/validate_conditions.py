"""Experiments 5-A and 5-B of Appendix W -- are the two conditions actually comparable?

The claim under test is not about navigation at all. It is that when we report "CoT 60.8 % vs
image encoder 25.5 %", the two numbers differ *only* in the representation fed to the policy.
Two ways that could quietly be false:

5-A  The conditions were trained on different trajectories. Step counts were checked after the
     duplicate-manifest incident, but matching totals are not matching sets -- one condition
     could have dropped trajectory X and picked up trajectory Y and still balance.

5-B  The policies differ by more than the input projection. Appendix C.2 item 5 makes holding
     the architecture fixed a stated control, so any second difference breaks the comparison.
     The widths differ by construction (2048 vs 2176), so the parameter counts must differ by
     exactly (2176 - 2048) * 1024 and by nothing else.

Neither needs a GPU or the embeddings themselves -- 5-A reads manifests, 5-B builds the two
policies on the meta device and counts. Both are falsifiers: they can only fail loudly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from pr2l.dataset import read_manifest
from pr2l.policy import NavigationPolicy

EMBEDDING_ROOT = Path("/data/topovlm/habitat/embeddings")
COT = "pr2l_habitat_web_hd_cot"
IMAGE = "pr2l_habitat_web_hd_image_encoder"


def experiment_5a(root: Path, cot: str, image: str) -> bool:
    """The two conditions must name the same trajectories, not merely the same number of them."""
    print("=" * 72)
    print("5-A  are the two conditions' training sets literally the same?")
    print("=" * 72)

    rows = {name: read_manifest(root / name) for name in (cot, image)}
    ids = {name: {r["episode_id"] for r in part} for name, part in rows.items()}
    steps = {name: sum(r["steps"] for r in part) for name, part in rows.items()}

    for name in (cot, image):
        print(f"  {name:40s} trajectories {len(rows[name]):6d} | unique {len(ids[name]):6d} | "
              f"steps {steps[name]:,}")
        if len(rows[name]) != len(ids[name]):
            print(f"    duplicates remain ({len(rows[name]) - len(ids[name])})")

    only_cot = ids[cot] - ids[image]
    only_image = ids[image] - ids[cot]
    print(f"\n  only in CoT {len(only_cot)} | only in image {len(only_image)}")
    for name in sorted(only_cot)[:5]:
        print(f"    CoT only:   {name}")
    for name in sorted(only_image)[:5]:
        print(f"    image only: {name}")

    # A trajectory present in both but at a different length means one of the two encodings ran
    # against a different replay, which would be a worse fault than a missing trajectory.
    length = {name: {r["episode_id"]: r["steps"] for r in part} for name, part in rows.items()}
    shared = ids[cot] & ids[image]
    mismatched = [e for e in shared if length[cot][e] != length[image][e]]
    print(f"  of {len(shared)} shared trajectories, {len(mismatched)} differ in length")
    for name in sorted(mismatched)[:5]:
        print(f"    {name}: CoT {length[cot][name]} vs image {length[image][name]}")

    passed = not only_cot and not only_image and not mismatched
    print(f"\n  verdict: {'pass' if passed else 'fail'}")
    return passed


def experiment_5b(cot_width: int, image_width: int) -> bool:
    """Every parameter outside the input projection must be shared between the conditions."""
    print()
    print("=" * 72)
    print("5-B  are the policy parameters the same apart from the input projection?")
    print("=" * 72)

    # The policies are only counted, never run, so no weights need to be allocated.
    with torch.device("meta"):
        built = {width: NavigationPolicy(token_dim=width) for width in (cot_width, image_width)}

    shapes = {width: {name: tuple(p.shape) for name, p in model.named_parameters()}
              for width, model in built.items()}
    totals = {width: sum(p.numel() for p in model.parameters())
              for width, model in built.items()}

    for width in (cot_width, image_width):
        print(f"  width {width:5d} | parameters {totals[width]:,}")

    names = {width: set(shape) for width, shape in shapes.items()}
    only_cot = names[cot_width] - names[image_width]
    only_image = names[image_width] - names[cot_width]
    differing = [n for n in names[cot_width] & names[image_width]
                 if shapes[cot_width][n] != shapes[image_width][n]]

    print(f"\n  parameters only in CoT {len(only_cot)} | only in image {len(only_image)}")
    print(f"  same name, different shape {len(differing)}")
    for name in sorted(differing):
        print(f"    {name}: {shapes[cot_width][name]} vs {shapes[image_width][name]}")

    expected = (image_width - cot_width) * 1024
    actual = totals[image_width] - totals[cot_width]
    print(f"\n  expected difference ({image_width} - {cot_width}) x 1024 = {expected:,}")
    print(f"  actual difference                            = {actual:,}")

    # One differing parameter is expected -- the projection weight. A bias difference or a second
    # differing tensor would mean the width leaked somewhere it should not have.
    passed = (not only_cot and not only_image and len(differing) == 1 and actual == expected)
    print(f"\n  verdict: {'pass' if passed else 'fail'}")
    return passed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=EMBEDDING_ROOT)
    parser.add_argument("--cot", default=COT)
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--cot-width", type=int, default=2048)
    parser.add_argument("--image-width", type=int, default=2176)
    args = parser.parse_args()

    a = experiment_5a(args.root, args.cot, args.image)
    b = experiment_5b(args.cot_width, args.image_width)

    print()
    print(f"5-A {'pass' if a else 'fail'} | 5-B {'pass' if b else 'fail'}")
    return 0 if (a and b) else 1


if __name__ == "__main__":
    raise SystemExit(main())
