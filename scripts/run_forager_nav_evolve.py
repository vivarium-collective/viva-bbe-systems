#!/usr/bin/env python
"""Launch the IC-driven navigation re-evolution (see
viva_bbe_systems/tasks/evolve_forager_nav.py).

Runs the worktree's package code even when the editable install points at the
canonical checkout (strip the editable meta-path finder, prepend this repo), and
parallelises with a fork pool. Saves the champion to a STAGING genome file; it
does not overwrite the committed seed until validated and approved.

  python scripts/run_forager_nav_evolve.py --smoke        # tiny, ~minutes
  python scripts/run_forager_nav_evolve.py                # full, pop100 x gen180
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# use THIS checkout's package, not the editable-installed canonical one
sys.meta_path = [f for f in sys.meta_path if "viva_workspace" not in getattr(type(f), "__module__", "")]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import viva_bbe_systems  # noqa: E402
assert str(ROOT) in viva_bbe_systems.__file__, viva_bbe_systems.__file__

from viva_bbe_systems.tasks import forager_naveval as nv  # noqa: E402
from viva_bbe_systems.tasks.evolve_forager_nav import evolve_nav  # noqa: E402
from viva_bbe_systems.tasks.evolve_forager import forager_spec  # noqa: E402
from viva_bbe_systems.genome import _bounds_arrays  # noqa: E402

STAGING = ROOT / "viva_bbe_systems" / "data" / "genomes" / f"action_switching_{nv.MORPH}_navevolved.npz"


def naive_genome(spec):
    """An untrained in-bounds genome: the floor the evolved champion must beat."""
    lo, hi = _bounds_arrays(spec)
    return lo + 0.5 * (hi - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny budget to verify the pipeline")
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--generations", type=int, default=100)   # DAgger imitates; this polishes
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.smoke:
        args.pop, args.generations = 16, 20

    spec = forager_spec(nv.MORPH)
    hard = nv.sample_configs(np.random.default_rng(args.seed + 999), 16, difficulty=1.0)
    print("pkg:", viva_bbe_systems.__file__, "morphology:", nv.MORPH, flush=True)
    exp = [nv.reactive_rollout(c) for c in hard]
    print(f"EXPERT (hand-coded reactive seed) on hard held-out: alive "
          f"{sum(a for _, a in exp)}/{len(exp)}, mean_steps "
          f"{int(np.mean([s for s, _ in exp]))}/{nv.MAX_STEPS}", flush=True)
    print("BASELINE (naive untrained genome) on hard held-out:",
          nv.diagnostics(naive_genome(spec), spec, hard),
          "hunger_flip", nv.hunger_flip(naive_genome(spec), spec), flush=True)

    rep = evolve_nav(pop=args.pop, generations=args.generations,
                     processes=args.processes, seed=args.seed,
                     log=lambda *a: print(*a, flush=True))

    print("\n==== RESULT ====", flush=True)
    print("DAgger imitator diag_hard:", rep["diag_clone_hard"], flush=True)
    print("champion diag_hard  :", rep["diag_hard"], flush=True)
    print("champion diag_gentle:", rep["diag_gentle"], flush=True)
    print("champion hunger_flip:", rep["hunger_flip"], flush=True)
    print("champion val_score  :", round(rep["val_score"], 3), flush=True)

    STAGING.parent.mkdir(parents=True, exist_ok=True)
    np.savez(STAGING, best_genome=np.asarray(rep["champion"], float), morphology=nv.MORPH,
             size=spec.size, pop=rep["pop"], generations=rep["generations"], seed=rep["seed"],
             val_score=rep["val_score"])
    print("\nsaved staging genome ->", STAGING, flush=True)


if __name__ == "__main__":
    main()
