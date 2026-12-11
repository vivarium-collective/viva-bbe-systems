"""Driver: re-evolve the M2 forager for IC-driven navigation (see
forager_naveval for the recipe + the design doc for why).

behaviour-clone a reactive navigator -> seed; evolve with CMA-ES where every
genome is scored each generation on a RESAMPLED battery spanning many difficulties
(easy->hard together), fitness dominated by LONG-HORIZON survival (+ a small
balance/paired-hunger nudge); champion = best late-generation candidate re-scored
on a fixed, held-out mixed-difficulty validation battery.

Fitness is embarrassingly parallel over the population. We evaluate with a
multiprocessing `fork` pool so workers inherit the loaded package (which may be
a git worktree, not the editable-installed canonical checkout) and the constant
state (spec, expert data) set as module globals below — one genome per task.
"""
from __future__ import annotations

import multiprocessing as mp
import numpy as np
import cma

from . import forager_naveval as nv
from .evolve_forager import forager_spec
from ..genome import genome_length, _bounds_arrays, decode

# constant worker state (set before the pool is forked; workers inherit it)
_SPEC = None
_LO = None
_SPAN = None
_EXPERT: list = []
_WEIGHTS: dict = {}


def _norm_to_genome(x):
    return _LO + np.clip(np.asarray(x, float), 0.0, 1.0) * _SPAN


def _fit_worker(args):
    x, cfgs, pairs = args
    return nv.fitness(_norm_to_genome(x), _SPEC, cfgs, pairs, **_WEIGHTS)


def _bc_worker(x):
    net = decode(_norm_to_genome(x), _SPEC)
    tot = 0.0; cnt = 0
    for ins, acts in _EXPERT:
        net.reset(np.zeros(_SPEC.size))
        for inp, act in zip(ins, acts):
            full = np.zeros(_SPEC.size); full[:len(inp)] = inp   # sensors first (4 for M2, 6 for M1)
            o = net.step(full)
            tot += (o[-1] - act[0]) ** 2 + (o[-2] - act[1]) ** 2; cnt += 1
    return tot / max(cnt, 1)


def _val_worker(args):
    x, cfgs, pairs = args
    return nv.fitness(_norm_to_genome(x), _SPEC, cfgs, pairs, **_WEIGHTS)


def _collect_expert(rng, spec, per_level=3, bc_steps=1500) -> list:
    """Reactive-navigator demonstrations for behaviour cloning, truncated to the
    informative prefix: ~1500 steps already covers approach -> eat -> the first
    hunger-driven switch -> approach of the other resource, so cloning the full
    5000-step survival tail adds cost without teaching new behaviour."""
    expert = []
    for diff in (0.0, 0.0, 0.3, 0.3, 0.6, 1.0):
        for c in nv.sample_configs(rng, per_level, difficulty=diff):
            ins, acts = nv.reactive_rollout(c, record=True)
            if len(ins) > 30:
                expert.append((ins[:bc_steps], acts[:bc_steps]))
    return expert


def evolve_nav(*, pop=100, generations=180, per_level=2, k_pairs=6, bc_iters=70,
               difficulties=(0.2, 0.4, 0.6, 0.8, 1.0), late_frac=0.6,
               processes=None, seed=0, balance_w=0.2, hunger_w=0.3, log=print) -> dict:
    """Run the full pipeline and return the champion + reports. Deterministic
    given `seed` (CMA + all config/pair sampling are seeded).

    Each generation every genome is scored on `per_level` fresh configs at EACH
    difficulty in `difficulties` (so a varied easy->hard battery, resampled every
    generation); fitness is dominated by long-horizon survival."""
    global _SPEC, _LO, _SPAN, _EXPERT, _WEIGHTS
    spec = forager_spec(nv.MORPH)
    L = genome_length(spec)
    lo, hi = _bounds_arrays(spec)
    _SPEC, _LO, _SPAN = spec, lo, hi - lo
    _WEIGHTS = {"balance_w": balance_w, "hunger_w": hunger_w}
    _EXPERT = _collect_expert(np.random.default_rng(seed + 3), spec)
    log(f"[expert] {len(_EXPERT)} reactive-navigator rollouts for cloning")

    ctx = mp.get_context("fork")
    nproc = processes or mp.cpu_count()
    with ctx.Pool(processes=nproc) as pool:
        # (1) behaviour-clone the reactive navigator -> navigating seed
        es = cma.CMAEvolutionStrategy(0.5 * np.ones(L), 0.25,
                                      {"bounds": [0, 1], "popsize": 20, "seed": seed + 2, "verbose": -9})
        for it in range(bc_iters):
            xs = es.ask()
            es.tell(xs, pool.map(_bc_worker, xs))
            if it % 20 == 0 or it == bc_iters - 1:
                log(f"[clone] iter {it:3d} action-MSE={es.result.fbest:.4f}")
        clone_x = np.clip(es.result.xbest, 0, 1)

        # (2) evolve from the clone; each generation every genome is scored on a
        #     fresh battery spanning all difficulties (robustness, not a specialist)
        es = cma.CMAEvolutionStrategy(clone_x, 0.12,
                                      {"bounds": [0, 1], "popsize": pop, "seed": seed + 5, "verbose": -9})
        grng = np.random.default_rng(seed + 11)
        late_start = int(generations * late_frac)
        candidates = []
        for it in range(generations):
            cfgs = nv.sample_mixed(grng, per_level, difficulties)       # RESAMPLED, varied difficulty
            pairs = nv.sample_pairs(grng, k_pairs)                      # RESAMPLED each generation
            xs = es.ask()
            fx = pool.map(_fit_worker, [(x, cfgs, pairs) for x in xs])
            es.tell(xs, [-f for f in fx])                              # CMA minimises
            if it >= late_start:
                candidates.append(np.array(xs[int(np.argmax(fx))]))
            if it % 20 == 0 or it == generations - 1:
                log(f"[evolve] gen {it:3d} gen_best={max(fx):.3f}")
        candidates.append(np.clip(es.result.xfavorite, 0, 1))

        # (3) champion = best candidate on a FIXED, held-out mixed-difficulty battery
        vrng = np.random.default_rng(seed + 1234)
        val_cfgs = nv.sample_mixed(vrng, 4, difficulties)              # 4 per level, held-out
        val_pairs = nv.sample_pairs(vrng, 8)
        scores = pool.map(_val_worker, [(x, val_cfgs, val_pairs) for x in candidates])
        best_i = int(np.argmax(scores))
        champ_x = np.clip(candidates[best_i], 0, 1)
        champion = _norm_to_genome(champ_x)

    log(f"[champion] {len(candidates)} candidates; best validation score={scores[best_i]:.3f}")
    hard = nv.sample_configs(np.random.default_rng(seed + 999), 16, difficulty=1.0)
    gentle = nv.sample_configs(np.random.default_rng(seed + 998), 16, difficulty=0.0)
    report = {
        "champion": champion,
        "clone": _norm_to_genome(clone_x),
        "val_score": float(scores[best_i]),
        "diag_hard": nv.diagnostics(champion, spec, hard),
        "diag_gentle": nv.diagnostics(champion, spec, gentle),
        "hunger_flip": nv.hunger_flip(champion, spec),
        "pop": pop, "generations": generations, "seed": seed,
    }
    return report
