#!/usr/bin/env python
"""Launch Agmon & Beer-style PURE-longevity evolution (random init, multiple
restarts, no imitation seed) for the forager CTRNN — see
viva_bbe_systems/tasks/evolve_forager_nav.evolve_pure and the design doc's
"a CTRNN cannot clone a reactive controller" finding.

Runs the worktree's package even under an editable install, parallelises with a
fork pool, and saves the champion to a STAGING genome (never overwrites a
committed seed until validated).

  python scripts/run_forager_pure_evolve.py --smoke
  python scripts/run_forager_pure_evolve.py --restarts 4 --pop 100 --generations 80
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.meta_path = [f for f in sys.meta_path if "viva_workspace" not in getattr(type(f), "__module__", "")]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import viva_bbe_systems  # noqa: E402
assert str(ROOT) in viva_bbe_systems.__file__, viva_bbe_systems.__file__

from viva_bbe_systems.tasks import forager_naveval as nv  # noqa: E402
from viva_bbe_systems.tasks.evolve_forager_nav import evolve_pure  # noqa: E402
from viva_bbe_systems.tasks.evolve_forager import forager_spec  # noqa: E402

STAGING = ROOT / "viva_bbe_systems" / "data" / "genomes" / f"action_switching_{nv.MORPH}_pure.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--generations", type=int, default=80)
    ap.add_argument("--horizon", type=int, default=4000)
    ap.add_argument("--no-swap", action="store_true", help="drop the mid-trial drain swap (paper regime)")
    ap.add_argument("--sep-max", type=float, default=None, help="cap resource separation (CTRNN-reachable)")
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.smoke:
        args.restarts, args.pop, args.generations = 2, 24, 20

    spec = forager_spec(nv.MORPH)
    print("pkg:", viva_bbe_systems.__file__, "morphology:", nv.MORPH, flush=True)

    rep = evolve_pure(restarts=args.restarts, pop=args.pop, generations=args.generations,
                      horizon=args.horizon, swap=not args.no_swap, sep_max=args.sep_max,
                      processes=args.processes, seed=args.seed,
                      log=lambda *a: print(*a, flush=True))
    print("regime: swap=%s sep_max=%s horizon=%d" % (not args.no_swap, args.sep_max, args.horizon), flush=True)

    print("\n==== RESULT ====", flush=True)
    print("per-restart val scores:", rep["per_restart"], flush=True)
    print("champion diag_hard  :", rep["diag_hard"], flush=True)
    print("champion diag_gentle:", rep["diag_gentle"], flush=True)
    print("champion hunger_flip:", rep["hunger_flip"], flush=True)
    print("champion val_score  :", round(rep["val_score"], 3), flush=True)

    STAGING.parent.mkdir(parents=True, exist_ok=True)
    np.savez(STAGING, best_genome=np.asarray(rep["champion"], float), morphology=nv.MORPH,
             size=spec.size, pop=rep["pop"], generations=rep["generations"],
             restarts=rep["restarts"], seed=rep["seed"], val_score=rep["val_score"])
    print("\nsaved staging genome ->", STAGING, flush=True)


if __name__ == "__main__":
    main()
