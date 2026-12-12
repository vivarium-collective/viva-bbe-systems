#!/usr/bin/env python
"""Regenerate the committed M1 seed's EVOLUTION-HISTORY checkpoints.

The committed M1 switcher came from the 6-restart switching-objective run (seed 0;
restart 5 won). That run did not record per-generation checkpoints, so the
evolution-history figures (evolution_curves.png, evolution_progress.gif) could not
be rendered. Because evolve_pure is deterministic per restart, re-running ONLY
restart 5 (restart_ids=[5]) with checkpoint recording reproduces the SAME champion
along with its per-generation lineage. We verify the reproduced champion matches
the committed seed, then save the checkpoints for the viz.

  python scripts/regen_m1_evolution_checkpoints.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.meta_path = [f for f in sys.meta_path if "viva_workspace" not in getattr(type(f), "__module__", "")]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from viva_bbe_systems.tasks.evolve_forager_nav import evolve_pure  # noqa: E402
from viva_bbe_systems.tasks.evolve_forager import save_checkpoints, load_seed, DEFAULT_PATH, CHECKPOINT_PATH  # noqa: E402


def main():
    # Exact config of the committed run (scripts/run_forager_pure_evolve.py args), restart 5 only.
    rep = evolve_pure(restart_ids=[5], pop=220, generations=120, horizon=6000,
                      sep_max=38.0, swap=True, hunger_w=0.3, pairs_per=6,
                      record_ckpt_every=4, seed=0, processes=14,
                      log=lambda *a: print(*a, flush=True))
    champ = np.asarray(rep["champion"], float)
    committed = load_seed(DEFAULT_PATH)
    match = champ.shape == committed.shape and np.allclose(champ, committed, atol=1e-8)
    print(f"\nreproduced champion matches committed seed: {match} "
          f"(max abs diff {np.max(np.abs(champ - committed)):.2e})" if champ.shape == committed.shape
          else f"\nSHAPE MISMATCH champ {champ.shape} vs committed {committed.shape}")
    if not match:
        sys.exit("reproduced champion does NOT match the committed seed — aborting (would be inconsistent)")
    save_checkpoints({"checkpoints": rep["checkpoints"], "history": rep["history"]}, CHECKPOINT_PATH)
    print(f"saved {len(rep['checkpoints'])} checkpoints -> {CHECKPOINT_PATH.name}", flush=True)


if __name__ == "__main__":
    main()
