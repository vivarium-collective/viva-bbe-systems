#!/usr/bin/env python
"""Acceptance-bar validation for the re-evolved forager: committed seed vs the
staged champion, on batteries drawn from a seed used NOWHERE in training/evolution
(truly held out). Prints a side-by-side and a pass/fail against the bar.

Acceptance bar (design doc): champion survives >= 14/16 held-out HARD layouts,
hunger-flip >= 0.80 (vs chance 0.5), motors engaged (motor_var clearly above the
baseline's ~0.008), and paired-hunger >= 0.80 on held-out placements.

  python scripts/validate_forager_nav.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.meta_path = [f for f in sys.meta_path if "viva_workspace" not in getattr(type(f), "__module__", "")]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from viva_bbe_systems.tasks import forager_naveval as nv  # noqa: E402
from viva_bbe_systems.tasks.evolve_forager import forager_spec, load_seed  # noqa: E402

SPEC = forager_spec(nv.MORPH)
STAGING = ROOT / "viva_bbe_systems" / "data" / "genomes" / "action_switching_M2_navevolved.npz"
VSEED = 424242          # used nowhere in training/evolution -> genuinely held out


def load_staging():
    with np.load(STAGING) as z:
        return np.array(z["best_genome"], float), {k: z[k].item() for k in z.files if k != "best_genome"}


def full_report(genome):
    hard = nv.sample_configs(np.random.default_rng(VSEED), 16, difficulty=1.0)
    gentle = nv.sample_configs(np.random.default_rng(VSEED + 1), 16, difficulty=0.0)
    pairs = nv.sample_pairs(np.random.default_rng(VSEED + 2), 12)
    return {
        "hard": nv.diagnostics(genome, SPEC, hard),
        "gentle": nv.diagnostics(genome, SPEC, gentle),
        "hunger_flip": nv.hunger_flip(genome, SPEC, seed=VSEED + 3),
        "paired_hunger": round(nv.hunger_pair_score(genome, SPEC, pairs), 3),
    }


def main():
    if not STAGING.exists():
        sys.exit(f"no staged genome at {STAGING} — run the evolution first")
    champ, meta = load_staging()
    print(f"staged champion meta: {meta}\n")
    base_r = full_report(load_seed())
    champ_r = full_report(champ)

    def row(name, b, c):
        print(f"  {name:22s} baseline={b!s:<34} champion={c!s}")
    print("=== committed seed vs staged champion (held-out, seed %d) ===" % VSEED)
    row("hard survival+nav", base_r["hard"], champ_r["hard"])
    row("gentle survival+nav", base_r["gentle"], champ_r["gentle"])
    row("hunger_flip (flip,n)", base_r["hunger_flip"], champ_r["hunger_flip"])
    row("paired_hunger", base_r["paired_hunger"], champ_r["paired_hunger"])

    ch = champ_r["hard"]; hf = champ_r["hunger_flip"][0]
    checks = {
        "hard survival >= 14/16": ch["alive"] >= 14,
        "hunger_flip >= 0.80": (hf == hf and hf >= 0.80),       # nan-safe
        "paired_hunger >= 0.80": champ_r["paired_hunger"] >= 0.80,
        "motors engaged (> 2x baseline var)": ch["motor_var"] > 2 * base_r["hard"]["motor_var"],
    }
    print("\n=== acceptance bar ===")
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("\nVERDICT:", "CLEARS the bar" if all(checks.values()) else "does NOT clear the bar")


if __name__ == "__main__":
    main()
