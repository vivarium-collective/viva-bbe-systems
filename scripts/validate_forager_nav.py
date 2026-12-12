#!/usr/bin/env python
"""Acceptance-bar validation for the re-evolved forager: a naive untrained genome
(floor) vs the staged champion, on batteries drawn from a seed used NOWHERE in
training/evolution (truly held out). Prints a side-by-side and a pass/fail.

Acceptance bar (revised for the 5000-step horizon; see design doc): at this horizon
the binary "N/16 alive" bar does not fit (even gentle tops out ~8/16, hard ~0/16),
so we score mean SURVIVAL FRACTION on a held-out mixed-difficulty battery:
  * champion mixed survival clearly beats baseline AND clears the paper's
    competence floor (>= 0.44 = two metabolism cycles; aspire toward ~0.83),
  * hunger-driven behaviour: hunger-flip and paired-hunger both > 0.5 (chance),
  * motors engaged (motor_var clearly above the baseline's ~0.008).

  python scripts/validate_forager_nav.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.meta_path = [f for f in sys.meta_path if "viva_workspace" not in getattr(type(f), "__module__", "")]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from viva_bbe_systems.tasks import forager_naveval as nv  # noqa: E402
from viva_bbe_systems.tasks.evolve_forager import forager_spec  # noqa: E402
from viva_bbe_systems.genome import _bounds_arrays  # noqa: E402

SPEC = forager_spec(nv.MORPH)
STAGING = ROOT / "viva_bbe_systems" / "data" / "genomes" / f"action_switching_{nv.MORPH}_navevolved.npz"
VSEED = 424242          # used nowhere in training/evolution -> genuinely held out


def naive_genome():
    """Untrained in-bounds genome — the floor the evolved champion must beat."""
    lo, hi = _bounds_arrays(SPEC)
    return lo + 0.5 * (hi - lo)


def load_staging():
    with np.load(STAGING) as z:
        return np.array(z["best_genome"], float), {k: z[k].item() for k in z.files if k != "best_genome"}


def full_report(genome):
    mixed = nv.sample_mixed(np.random.default_rng(VSEED), 4, (0.2, 0.4, 0.6, 0.8, 1.0))
    hard = nv.sample_configs(np.random.default_rng(VSEED + 1), 12, difficulty=1.0)
    gentle = nv.sample_configs(np.random.default_rng(VSEED + 4), 12, difficulty=0.0)
    pairs = nv.sample_pairs(np.random.default_rng(VSEED + 2), 12)
    return {
        "mixed": nv.diagnostics(genome, SPEC, mixed),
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
    base_r = full_report(naive_genome())
    champ_r = full_report(champ)

    def row(name, b, c):
        print(f"  {name:22s} baseline={b!s:<40} champion={c!s}")
    print("=== naive untrained genome vs staged champion (held-out mixed-difficulty, seed %d) ===" % VSEED)
    row("MIXED survival+nav", base_r["mixed"], champ_r["mixed"])
    row("hard survival+nav", base_r["hard"], champ_r["hard"])
    row("gentle survival+nav", base_r["gentle"], champ_r["gentle"])
    row("hunger_flip (flip,n)", base_r["hunger_flip"], champ_r["hunger_flip"])
    row("paired_hunger", base_r["paired_hunger"], champ_r["paired_hunger"])

    cm, bm = champ_r["mixed"], base_r["mixed"]
    hf = champ_r["hunger_flip"][0]
    checks = {
        "mixed survival beats baseline (+>=0.10)": cm["survival"] >= bm["survival"] + 0.10,
        "mixed survival >= 0.44 (paper floor)": cm["survival"] >= 0.44,
        "hunger_flip > 0.5 (hunger-driven)": (hf == hf and hf > 0.5),   # nan-safe
        "paired_hunger > 0.5": champ_r["paired_hunger"] > 0.5,
        "motors engaged (> 2x baseline var)": cm["motor_var"] > 2 * bm["motor_var"],
    }
    print("\n=== acceptance bar (5000-step horizon) ===")
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    core = checks["mixed survival beats baseline (+>=0.10)"] and checks["mixed survival >= 0.44 (paper floor)"]
    print("\nVERDICT:", "CLEARS the bar" if all(checks.values()) else
          ("PROMOTABLE (survival cleared; some hunger/motor nudges short)" if core else "does NOT clear the bar"))


if __name__ == "__main__":
    main()
