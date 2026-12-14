"""Driver: re-evolve the M2 forager for IC-driven navigation (see
forager_naveval for the recipe + the design doc for why).

Imitate a reactive navigator with BC + DAgger (relabel the states the learner
actually visits with the expert's stateless tropotaxis action, so closed-loop
survival matches the expert — plain BC leaves a distribution-shift gap), then a
PROTECTED CMA-ES polish (survival + hunger, mixed difficulty, small sigma) that
keeps the imitator as a fallback candidate so the champion never regresses below
it. Champion = best candidate on a fixed, held-out mixed-difficulty battery.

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
from ..bodies.chemotactic_forager import ChemotacticForager
from ..genome import genome_length, _bounds_arrays, decode

# constant worker state (set before the pool is forked; workers inherit it)
_SPEC = None
_LO = None
_SPAN = None
_EXPERT: list = []          # BC/DAgger demos (grows across DAgger rounds)
_WEIGHTS: dict = {}
_NCHEMO = 0                 # n_chemo for the active morphology (DAgger labelling)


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


def _ocs_worker(args):
    x, cfgs = args
    ms = _WEIGHTS.get("max_steps", nv.MAX_STEPS)
    return nv.ongoing_control_score(_norm_to_genome(x), _SPEC, cfgs, max_steps=ms)


def _collect_expert(rng, spec, per_level=3, bc_steps=1500, strategic_n=8,
                    far_range=(32.0, 46.0)) -> list:
    """Reactive-navigator demonstrations for behaviour cloning, truncated to the
    informative prefix: ~1500 steps already covers approach -> eat -> the first
    hunger-driven switch -> approach of the other resource, so cloning the full
    5000-step survival tail adds cost without teaching new behaviour. Includes the
    strategic ICs (near one resource, hungry for the far one) so the clone sees the
    expert OVERRIDE a near gradient to go feed the starved resource."""
    expert = []
    cfgs = []
    for diff in (0.0, 0.0, 0.3, 0.3, 0.6, 1.0):
        cfgs += nv.sample_configs(rng, per_level, difficulty=diff, n_swaps=4)
    cfgs += nv.sample_strategic(rng, strategic_n, n_swaps=4, far_range=far_range)
    for c in cfgs:
        ins, acts = nv.reactive_rollout(c, record=True)
        if len(ins) > 30:
            expert.append((ins[:bc_steps], acts[:bc_steps]))
    return expert


def _bc_round(ctx, nproc, x0, sigma, iters, cma_seed):
    """One CMA behaviour-cloning fit against the CURRENT global _EXPERT dataset,
    in its own fork pool (so workers inherit the dataset as it stands). Returns
    (best_x, best_mse)."""
    with ctx.Pool(processes=nproc) as pool:
        es = cma.CMAEvolutionStrategy(x0, sigma,
                                      {"bounds": [0, 1], "popsize": 20, "seed": cma_seed, "verbose": -9})
        for _ in range(iters):
            xs = es.ask()
            es.tell(xs, pool.map(_bc_worker, xs))
    return np.clip(es.result.xbest, 0, 1), float(es.result.fbest)


def evolve_nav(*, pop=100, generations=100, per_level=2, k_pairs=6, bc_iters=90,
               dagger_rounds=4, dagger_cfgs=20, dagger_iters=55, polish_sigma=0.06,
               difficulties=(0.2, 0.4, 0.6, 0.8, 1.0), late_frac=0.6,
               horizon=5000, n_swaps=6, sep_min=None, sep_max=45.0, strategic_per=4,
               weight_bound=6.0, bias_bound=4.0, center_crossing=False,
               tau_range=(1.0, 10.0), n_inter=None,
               far_range=(32.0, 46.0), use_hard_battery=False, drain_fast=0.008,
               drain_slow=0.003, ongoing_beta=1.5,
               processes=None, seed=0, balance_w=0.2, hunger_w=0.3, log=print) -> dict:
    """Run the full pipeline and return the champion + reports. Deterministic
    given `seed`. BC + DAgger imitate the reactive navigator closed-loop, then a
    protected CMA polish tunes it without regressing below the imitator.

    Polish + validation run on the NON-GAMEABLE well-posed battery (repeated random
    drain-swaps + strategic near/far-hunger ICs), so survival REQUIRES continuous
    internal-state tracking — an open-loop fixed orbit scores ~0 and cannot win.
    The CTRNN uses a responsive spec (bounded weights + optional center-crossing)
    so neurons stay on the sigmoid's steep band instead of saturating open-loop."""
    global _SPEC, _LO, _SPAN, _EXPERT, _WEIGHTS, _NCHEMO
    spec = nv.evo_spec(nv.MORPH, weight_bound=weight_bound, bias_bound=bias_bound,
                       center_crossing=center_crossing, tau_range=tau_range, n_inter=n_inter)
    L = genome_length(spec)
    lo, hi = _bounds_arrays(spec)
    _SPEC, _LO, _SPAN = spec, lo, hi - lo
    _WEIGHTS = {"balance_w": balance_w, "hunger_w": hunger_w, "max_steps": int(horizon)}
    _NCHEMO = ChemotacticForager(nv.MORPH).n_chemo
    _EXPERT = _collect_expert(np.random.default_rng(seed + 3), spec, far_range=far_range)
    log(f"[expert] {len(_EXPERT)} reactive-navigator seed demos")

    n_hard = per_level * len(difficulties) + strategic_per   # keep battery size comparable

    def gen_battery(rng):
        if use_hard_battery:   # every config needs CONTINUOUS control; open-loop scores ~0
            return nv.hard_battery(rng, n_hard, horizon=horizon, n_swaps=n_swaps,
                                   far_range=far_range, drain_fast=drain_fast, drain_slow=drain_slow)
        return nv.well_posed_battery(rng, per_level, difficulties, strategic_per,
                                     horizon=horizon, n_swaps=n_swaps,
                                     sep_min=sep_min, sep_max=sep_max, far_range=far_range)

    ctx = mp.get_context("fork")
    nproc = processes or mp.cpu_count()
    drng = np.random.default_rng(seed + 7)

    # (1) BC + DAgger: imitate the expert on the LEARNER'S OWN state distribution.
    #     Each round re-fits in a fresh pool (to see the grown dataset), then rolls
    #     the fitted policy out and relabels its visited states with the expert.
    probe = gen_battery(np.random.default_rng(seed + 555))  # closed-loop survival check
    x = 0.5 * np.ones(L)
    for rnd in range(dagger_rounds + 1):
        x, mse = _bc_round(ctx, nproc, x, 0.25 if rnd == 0 else 0.12,
                           bc_iters if rnd == 0 else dagger_iters, seed + 2 + rnd)
        d = nv.diagnostics(_norm_to_genome(x), spec, probe, max_steps=horizon)  # SURVIVE closed-loop?
        log(f"[imitate r{rnd}] BC-MSE={mse:.4f}  demos={len(_EXPERT)}  "
            f"closed-loop hard survival={d['survival']} alive={d['alive']}/{d['n']}")
        if rnd < dagger_rounds:
            genome = _norm_to_genome(x); added = 0
            for c in gen_battery(drng):
                st = nv.policy_rollout_states(genome, spec, c)
                if len(st) > 20:
                    ins = np.array(st)
                    acts = np.array([nv.expert_action(v, _NCHEMO) for v in st])
                    _EXPERT.append((ins, acts)); added += 1
            log(f"[dagger r{rnd}] +{added} on-policy demos relabelled by the expert")
    clone_x = x                                                        # closed-loop imitator

    # (2) protected CMA polish: survival + hunger, mixed difficulty, small sigma.
    with ctx.Pool(processes=nproc) as pool:
        es = cma.CMAEvolutionStrategy(clone_x, polish_sigma,
                                      {"bounds": [0, 1], "popsize": pop, "seed": seed + 5, "verbose": -9})
        grng = np.random.default_rng(seed + 11)
        late_start = int(generations * late_frac)
        candidates = []
        for it in range(generations):
            cfgs = gen_battery(grng)                                    # RESAMPLED well-posed battery
            pairs = nv.sample_pairs(grng, k_pairs)                      # RESAMPLED each generation
            xs = es.ask()
            fx = pool.map(_fit_worker, [(x, cfgs, pairs) for x in xs])
            es.tell(xs, [-f for f in fx])                              # CMA minimises
            if it >= late_start:
                candidates.append(np.array(xs[int(np.argmax(fx))]))
            if it % 20 == 0 or it == generations - 1:
                log(f"[polish] gen {it:3d} gen_best={max(fx):.3f}")
        candidates.append(np.clip(es.result.xfavorite, 0, 1))
        candidates.append(clone_x)                                     # imitator = regression floor

        # (3) champion = best candidate on a FIXED, held-out battery. With the hard
        #     battery, selection is ONGOING-CONTROL-AWARE: survival + ongoing_beta *
        #     (how much survival depends on sensing metabolic state AFTER the
        #     transient), so a startup-sensitive open-loop orbit cannot win.
        vrng = np.random.default_rng(seed + 1234)
        if use_hard_battery:
            val_cfgs = nv.hard_battery(vrng, 2 * n_hard, horizon=horizon, n_swaps=n_swaps,
                                       far_range=far_range, drain_fast=drain_fast, drain_slow=drain_slow)
        else:
            val_cfgs = nv.well_posed_battery(vrng, 4, difficulties, 2 * strategic_per,
                                             horizon=horizon, n_swaps=n_swaps,
                                             sep_min=sep_min, sep_max=sep_max, far_range=far_range)
        val_pairs = nv.sample_pairs(vrng, 8)
        scores = pool.map(_val_worker, [(x, val_cfgs, val_pairs) for x in candidates])
        if use_hard_battery and ongoing_beta:
            ocs = pool.map(_ocs_worker, [(x, val_cfgs) for x in candidates])
            scores = [s + ongoing_beta * o for s, o in zip(scores, ocs)]
        best_i = int(np.argmax(scores))
        champ_x = np.clip(candidates[best_i], 0, 1)
        champion = _norm_to_genome(champ_x)

    log(f"[champion] {len(candidates)} candidates; best score={scores[best_i]:.3f}; "
        f"imitator_was_best={best_i == len(candidates) - 1}")
    if use_hard_battery:
        hard = nv.hard_battery(np.random.default_rng(seed + 999), 3 * n_hard, horizon=horizon,
                               n_swaps=n_swaps, far_range=far_range, drain_fast=drain_fast, drain_slow=drain_slow)
    else:
        hard = nv.well_posed_battery(np.random.default_rng(seed + 999), 3, difficulties, 6,
                                     horizon=horizon, n_swaps=n_swaps, sep_min=sep_min,
                                     sep_max=sep_max, far_range=far_range)
    gentle = nv.sample_configs(np.random.default_rng(seed + 998), 16, difficulty=0.0)
    report = {
        "champion": champion,
        "clone": _norm_to_genome(clone_x),
        "val_score": float(scores[best_i]),
        "diag_clone_hard": nv.diagnostics(_norm_to_genome(clone_x), spec, hard, max_steps=horizon),
        "diag_hard": nv.diagnostics(champion, spec, hard, max_steps=horizon),
        "diag_gentle": nv.diagnostics(champion, spec, gentle, max_steps=horizon),
        "ongoing_control": round(nv.ongoing_control_score(champion, spec, hard, max_steps=horizon), 4),
        "hunger_flip": nv.hunger_flip(champion, spec),
        "pop": pop, "generations": generations, "seed": seed,
    }
    return report


def evolve_pure(*, restarts=4, pop=100, generations=80, per_level=2,
                difficulties=(0.2, 0.4, 0.6, 0.8, 1.0), horizon=4000, balance_w=0.15,
                hunger_w=0.0, pairs_per=0, swap=True, sep_max=None,
                late_frac=0.6, record_ckpt_every=0, restart_ids=None,
                use_hard_battery=False, far_range=(30.0, 42.0), drain_fast=0.006,
                drain_slow=0.003, n_swaps=6, strategic_per=4, weight_bound=6.0,
                bias_bound=4.0, center_crossing=False, tau_range=(1.0, 10.0), n_inter=None,
                ongoing_beta=1.5, processes=None, seed=0, log=print) -> dict:
    """Longevity-driven evolution from RANDOM init with MULTIPLE restarts (a CTRNN
    must evolve its own dynamical foraging strategy; see design doc). Each restart
    is an independent CMA run; the champion is the best across restarts on a fixed
    held-out battery.

    `horizon` is the trial length (keep it above the orbit's ~4000-step ceiling to
    select against the degenerate circler). The regime matters for WHAT evolves:
    `sep_max` caps separation so navigation is physically reachable, while `swap`
    + asymmetric drain (difficulty) make survival REQUIRE sensing internal state —
    without them, survival-alone evolves a state-BLIND navigator (ablation-
    insensitive). `hunger_w`/`pairs_per` add an explicit paired-hunger switching
    term (head to the starved resource first) so selection favours genuine state-
    dependent switching, not just survival. Final diagnostics use full MAX_STEPS."""
    global _SPEC, _LO, _SPAN, _WEIGHTS
    spec = nv.evo_spec(nv.MORPH, weight_bound=weight_bound, bias_bound=bias_bound,
                       center_crossing=center_crossing, tau_range=tau_range,
                       n_inter=n_inter)  # responsive band (bounded weights) + timescale/capacity knobs
    L = genome_length(spec)
    lo, hi = _bounds_arrays(spec)
    _SPEC, _LO, _SPAN = spec, lo, hi - lo
    _WEIGHTS = {"balance_w": balance_w, "hunger_w": hunger_w, "max_steps": int(horizon)}
    reg = {"swap": swap, "sep_max": sep_max}
    use_pairs = bool(hunger_w) and pairs_per > 0
    n_hard = per_level * len(difficulties) + strategic_per

    def gen_battery(rng):
        if use_hard_battery:   # every config needs CONTINUOUS control (open-loop ~0)
            return nv.hard_battery(rng, n_hard, horizon=horizon, n_swaps=n_swaps,
                                   far_range=far_range, drain_fast=drain_fast, drain_slow=drain_slow)
        return nv.sample_mixed(rng, per_level, difficulties, **reg)

    ctx = mp.get_context("fork")
    nproc = processes or mp.cpu_count()
    vrng = np.random.default_rng(seed + 1234)
    val_cfgs = (nv.hard_battery(vrng, 2 * n_hard, horizon=horizon, n_swaps=n_swaps,
                                far_range=far_range, drain_fast=drain_fast, drain_slow=drain_slow)
                if use_hard_battery else nv.sample_mixed(vrng, 4, difficulties, **reg))
    val_pairs = nv.sample_pairs(vrng, 8) if use_pairs else []
    best_x, best_score, per_restart = None, -np.inf, []
    best_hist, best_cks = [], []
    rids = list(restart_ids) if restart_ids is not None else list(range(restarts))
    with ctx.Pool(processes=nproc) as pool:
        for r in rids:
            mean = np.random.default_rng(seed + 100 + r).uniform(0, 1, L)   # RANDOM init
            es = cma.CMAEvolutionStrategy(mean, 0.3,
                                          {"bounds": [0, 1], "popsize": pop, "seed": seed + 200 + r, "verbose": -9})
            grng = np.random.default_rng(seed + 300 + r)
            late = int(generations * late_frac); cands = []
            hist, cks = [], []                                            # per-gen fitness + checkpoints
            for it in range(generations):
                cfgs = gen_battery(grng)                                      # RESAMPLED battery
                pairs = nv.sample_pairs(grng, pairs_per) if use_pairs else []  # hunger-switching probe
                xs = es.ask()
                fx = pool.map(_fit_worker, [(x, cfgs, pairs) for x in xs])   # survival + balance + hunger
                es.tell(xs, [-f for f in fx])
                gb = int(np.argmax(fx)); hist.append(float(fx[gb]))
                if it >= late:
                    cands.append(np.array(xs[gb]))
                if record_ckpt_every and (it % record_ckpt_every == 0 or it == generations - 1):
                    cks.append({"gen": it, "genome": _norm_to_genome(np.array(xs[gb])),
                                "fitness": float(fx[gb])})
                if it % 30 == 0 or it == generations - 1:
                    log(f"[pure r{r} gen{it:3d}] gen_best={max(fx):.3f}")
            cands.append(np.clip(es.result.xfavorite, 0, 1))
            scores = pool.map(_val_worker, [(x, val_cfgs, val_pairs) for x in cands])
            if use_hard_battery and ongoing_beta:   # reward ONGOING (post-transient) state use
                ocs = pool.map(_ocs_worker, [(x, val_cfgs) for x in cands])
                scores = [s + ongoing_beta * o for s, o in zip(scores, ocs)]
            bi = int(np.argmax(scores))
            if scores[bi] > best_score:
                best_score, best_x = scores[bi], np.clip(cands[bi], 0, 1)
                best_hist, best_cks = hist, cks
            per_restart.append(round(float(scores[bi]), 3))
            log(f"[pure r{r}] best val_score={scores[bi]:.3f}  (global best {best_score:.3f})")
    champion = _norm_to_genome(best_x)

    if use_hard_battery:
        hard = nv.hard_battery(np.random.default_rng(seed + 999), 3 * n_hard, horizon=horizon,
                               n_swaps=n_swaps, far_range=far_range, drain_fast=drain_fast, drain_slow=drain_slow)
    else:
        hard = nv.sample_configs(np.random.default_rng(seed + 999), 16, difficulty=1.0, **reg)
    gentle = nv.sample_configs(np.random.default_rng(seed + 998), 16, difficulty=0.0, **reg)
    return {
        "champion": champion, "val_score": float(best_score), "per_restart": per_restart,
        "diag_hard": nv.diagnostics(champion, spec, hard, max_steps=horizon),
        "diag_gentle": nv.diagnostics(champion, spec, gentle, max_steps=horizon),
        "ongoing_control": round(nv.ongoing_control_score(champion, spec, hard, max_steps=horizon), 4),
        "hunger_flip": nv.hunger_flip(champion, spec),
        "pop": pop, "generations": generations, "restarts": restarts,
        "seed": seed, "horizon": horizon, "swap": swap, "sep_max": sep_max,
        "history": best_hist, "checkpoints": best_cks,   # winning restart's lineage
    }
