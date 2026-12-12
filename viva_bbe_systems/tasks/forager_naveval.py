"""IC-driven navigation re-evolution for the M2 action-switching forager.

The committed forager overfits a fixed 16-config battery: it survives by a
near-constant-motor orbit that ignores initial placement and hunger. This module
re-evolves it so behaviour is a genuine function of initial conditions — the
agent must navigate to resources in varied, trickier positions AND let its
internal hunger decide which resource to engage, using both motors under control.

How (see docs/superpowers/specs/2026-12-10-forager-ic-driven-navigation-design.md):
  * a NON-CIRCLE-ABLE, resampled task — far resources, asymmetric high drain, and
    a mid-trial swap of which nutrient drains fast, so a fixed orbit starves;
  * a SEED from an M2-observable reactive navigator, behaviour-cloned into the
    CTRNN (a navigating start, not random);
  * fitness DOMINATED BY LONG-HORIZON SURVIVAL (Agmon & Beer 2014 §2.2: survive
    the full 5000-step trial => must have approached and eaten each resource many
    times), evaluated each generation across a RESAMPLED battery spanning many
    difficulties, evolved with CMA-ES. A small balance + paired-hunger term only
    nudges toward clean hunger-driven choice; it cannot trade away survival.

All evaluation functions are top-level and picklable so a driver can parallelise
them (one genome per worker). Nothing here depends on the workbench.
"""
from __future__ import annotations

import numpy as np

from viva_bbe_systems.agents.forager_agent import ForagerAgent
from viva_bbe_systems.bodies.chemotactic_forager import ChemotacticForager
from viva_bbe_systems.environments.chemotaxis_resources import ChemotaxisEnv, Resource
from viva_bbe_systems.genome import decode, genome_length, _bounds_arrays
from viva_bbe_systems.metabolism import Metabolism
from viva_bbe_systems.tasks.evolve_forager import forager_spec

MORPH = "M1"          # Agmon & Beer 2014's showcase morphology (two side stalks ->
                      #   spatial comparison / tropotaxis; easier to evolve than M2's
                      #   single front stalk, and the one analysed in depth in §4)
CAP = 10.0
# Long horizon (Agmon & Beer 2014 §2.2 use 5000): to live the full trial the
# agent must approach and eat BOTH resources many times, so longevity itself
# forces the hunger-driven back-and-forth — no separate "switching" term needed.
MAX_STEPS = 5000
PAIR_STEPS = 700


# --------------------------------------------------------------------------- #
# task distribution (resampled curriculum, non-circle-able)
# --------------------------------------------------------------------------- #
def sample_configs(rng: np.random.Generator, n: int, difficulty: float = 1.0,
                   *, swap: bool = True, sep_max: float | None = None) -> list[dict]:
    """A battery of `n` trickier environments at `difficulty` in [0, 1].

    0 = gentle-near (even weak agents get gradient signal; feasible), 1 = hard
    (far resources, high asymmetric drain; a fixed circler survives ~2/16, a
    perfect navigator ~16/16). By default every config carries a mid-trial `swap`
    of which nutrient drains fast, so no fixed time-allocation suffices.

    `swap=False` drops the mid-trial swap (the paper's regime, and kinder to a
    slow-integrator CTRNN than the adversarial swap). `sep_max` caps the
    resource separation (even the paper's best M1 fails very-far configs, so a
    CTRNN-reachable regime caps separation rather than chasing sep ~56).
    """
    d = float(np.clip(difficulty, 0.0, 1.0))
    drain_base = 0.003 + 0.004 * d                      # 0.003 gentle -> 0.007 harsh
    sep_lo, sep_hi = 20.0 + 18.0 * d, 30.0 + 26.0 * d   # 20-30 close -> 38-56 far
    if sep_max is not None:                             # CTRNN-reachable cap
        sep_lo, sep_hi = min(sep_lo, sep_max), min(sep_hi, sep_max)
    h_lo, h_hi = 7.0 - 2.5 * d, 10.0 - 1.0 * d          # start fuller when gentle
    ratio_hi = 1.6 + 0.6 * d                            # drain asymmetry grows with d
    cfgs = []
    for i in range(n):
        ra, rb = float(rng.uniform(5.0, 9.0)), float(rng.uniform(5.0, 9.0))
        m = max(ra, rb) + 4.0
        lo, hi = m, 100.0 - m
        a = np.array([m, m]); b = np.array([hi, hi])
        for _ in range(120):
            a = rng.uniform(lo, hi, 2)
            th = rng.uniform(0.0, 2.0 * np.pi)
            b = a + rng.uniform(sep_lo, sep_hi) * np.array([np.cos(th), np.sin(th)])
            if lo <= b[0] <= hi and lo <= b[1] <= hi:
                break
        t = rng.uniform(0.2, 0.8)
        start = np.clip(a + t * (b - a) + rng.uniform(-10.0, 10.0, 2) * d, 2.0, 98.0)
        levels = (float(rng.uniform(h_lo, h_hi)), float(rng.uniform(h_lo, h_hi)))
        k = np.sqrt(rng.uniform(1.6, ratio_hi))
        fast_a = (i % 2 == 0)
        drain = (drain_base * k, drain_base / k) if fast_a else (drain_base / k, drain_base * k)
        cfgs.append({
            "resource_a": tuple(map(float, a)), "resource_b": tuple(map(float, b)),
            "start_pos": tuple(map(float, start)), "start_angle": float(rng.uniform(0, 2 * np.pi)),
            "init_levels": levels, "radius_a": ra, "radius_b": rb,
            "drain": (float(drain[0]), float(drain[1])),
            "swap": int(MAX_STEPS * rng.uniform(0.4, 0.6)) if swap else None,
        })
    return cfgs


def sample_mixed(rng: np.random.Generator, per_level: int, difficulties,
                 *, swap: bool = True, sep_max: float | None = None) -> list[dict]:
    """A per-generation battery spanning difficulty: `per_level` configs at each
    difficulty in `difficulties`, resampled from `rng`. Scoring every agent across
    easy->hard each generation selects robustness over the whole difficulty range
    (not a single-difficulty specialist) and keeps gradient for weak agents.
    `swap`/`sep_max` forward to sample_configs (see there)."""
    cfgs: list[dict] = []
    for d in difficulties:
        cfgs.extend(sample_configs(rng, per_level, difficulty=float(d), swap=swap, sep_max=sep_max))
    return cfgs


def sample_pairs(rng: np.random.Generator, n: int) -> list[dict]:
    """`n` placements for the paired-hunger probe: reachable, ~equidistant start,
    so the choice of which resource to visit first is driven by hunger, not
    geometry. Drain is gentle + symmetric (set at eval time)."""
    pairs = []
    for _ in range(n):
        a = rng.uniform(25.0, 50.0, 2)
        th = rng.uniform(0.0, 2.0 * np.pi)
        b = np.clip(a + 40.0 * np.array([np.cos(th), np.sin(th)]), 6.0, 94.0)
        pairs.append({
            "resource_a": tuple(map(float, a)), "resource_b": tuple(map(float, b)),
            "start_pos": tuple(map(float, (a + b) / 2.0)),
            "start_angle": float(rng.uniform(0, 2 * np.pi)), "radius_a": 7.0, "radius_b": 7.0,
        })
    return pairs


def env_from(c: dict) -> ChemotaxisEnv:
    return ChemotaxisEnv(Resource(np.array(c["resource_a"]), c["radius_a"], "A"),
                         Resource(np.array(c["resource_b"]), c["radius_b"], "B"))


def _agent(genome, spec) -> ForagerAgent:
    return ForagerAgent(decode(genome, spec), ChemotacticForager(MORPH))


def run_trial(genome, spec, c, *, max_steps=MAX_STEPS, record=False) -> dict:
    return _agent(genome, spec).run_trial(
        env_from(c), c["init_levels"], start_pos=c["start_pos"], start_angle=c["start_angle"],
        max_steps=max_steps, record=record, drain_rate=c.get("drain"),
        drain_swap_step=c.get("swap"))


def first_entered(path, c):
    env = env_from(c)
    for p in path:
        if env.inside(p, "A"):
            return 0
        if env.inside(p, "B"):
            return 1
    return None


# --------------------------------------------------------------------------- #
# reactive navigator (expert for behaviour cloning / DAgger)
# --------------------------------------------------------------------------- #
def expert_action(vals, nchemo, *, gain=2.0):
    """Stateless tropotaxis action for a side-stalk morphology (M1/M3): target the
    LOW nutrient's signal and steer toward whichever side reads it more strongly.
    Returns (o_right, o_left). Stateless -> usable as a DAgger labeller on any
    state the learner visits (M2's klinotaxis needs memory, so DAgger is M1/M3)."""
    tg = 0 if vals[nchemo] <= vals[nchemo + 1] else 1
    left = vals[0] if tg == 0 else vals[1]
    right = vals[2] if tg == 0 else vals[3]
    turn = float(np.clip(gain * (left - right), -1.0, 1.0))
    return float(np.clip(0.5 + 0.5 * turn, 0, 1)), float(np.clip(0.5 - 0.5 * turn, 0, 1))


def policy_rollout_states(genome, spec, c, *, max_steps=1500):
    """Run the CTRNN policy closed-loop and return the sensor vectors it VISITS
    (its own state distribution) — the inputs DAgger relabels with the expert."""
    body = ChemotacticForager(MORPH)
    body.pos = np.array(c["start_pos"], float); body.angle = float(c["start_angle"]); body.velocity = 0.0
    env = env_from(c); net = decode(genome, spec); net.reset(np.zeros(spec.size))
    metab = Metabolism(c["init_levels"], drain_rate=c.get("drain")) if c.get("drain") else Metabolism(c["init_levels"])
    swap = c.get("swap"); ns = body.n_sensors; states = []
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for t in range(max_steps):
                if swap is not None and t == swap:
                    metab.drain_rate = np.asarray(metab.drain_rate, float)[::-1].copy()
                vals = body.sense(env, metab); states.append(vals.copy())
                full = np.zeros(spec.size); full[:ns] = vals
                o = net.step(full)
                body.act(o[-1], o[-2], env)
                ia, ib = body.inside(env); metab.step(ia, ib)
                if not metab.alive:
                    break
    except (FloatingPointError, OverflowError):
        pass
    return states


def reactive_rollout(c, *, record=False, turn_sign=1.0, gain=2.0):
    """Reactive navigator using only the morphology's OWN sensors: target the LOW
    nutrient's resource and steer toward it. M1/M3 (two side stalks) use
    TROPOTAXIS — turn toward whichever side reads the target signal more strongly
    (a left-vs-right difference); M2 (one front stalk) falls back to KLINOTAXIS —
    the temporal change of its single front reading. This is the behaviour-cloning
    SEED (a navigating start, not a long-horizon survivor — that is evolved).
    Returns (inputs, actions) if record else (steps, alive)."""
    body = ChemotacticForager(MORPH)
    body.pos = np.array(c["start_pos"], float); body.angle = float(c["start_angle"]); body.velocity = 0.0
    env = env_from(c)
    metab = Metabolism(c["init_levels"], drain_rate=c.get("drain")) if c.get("drain") else Metabolism(c["init_levels"])
    swap = c.get("swap")
    nchemo = body.n_chemo
    side = (nchemo == 4)                                     # M1/M3: [L-A, L-B, R-A, R-B, ...]
    prev_tc = prev_tg = None
    ins, acts = [], []
    t = 0
    for t in range(MAX_STEPS):
        if swap is not None and t == swap:
            metab.drain_rate = np.asarray(metab.drain_rate, float)[::-1].copy()
        vals = body.sense(env, metab)
        tg = 0 if vals[nchemo] <= vals[nchemo + 1] else 1   # low nutrient -> target signal A/B
        if side:
            left = vals[0] if tg == 0 else vals[1]           # +pi/2 stalk, target signal
            right = vals[2] if tg == 0 else vals[3]          # -pi/2 stalk, target signal
            turn = float(np.clip(gain * (left - right), -1.0, 1.0))   # toward the stronger side
        else:
            tc = vals[tg]
            dc = 0.0 if (prev_tc is None or tg != prev_tg) else (tc - prev_tc)
            prev_tc, prev_tg = tc, tg
            turn = turn_sign if dc < 1e-4 else 0.0
        o_r = float(np.clip(0.5 + 0.5 * turn, 0, 1)); o_l = float(np.clip(0.5 - 0.5 * turn, 0, 1))
        if record:
            ins.append(vals.copy()); acts.append([o_r, o_l])
        body.act(o_r, o_l, env)
        ia, ib = body.inside(env); metab.step(ia, ib)
        if not metab.alive:
            break
    return (np.array(ins), np.array(acts)) if record else (t, bool(metab.alive))


# --------------------------------------------------------------------------- #
# objectives
# --------------------------------------------------------------------------- #
def hunger_pair_score(genome, spec, pairs) -> float:
    """Fraction of paired trials whose FIRST resource entered is the starved one.
    A fixed / hunger-blind policy scores ~0.5 by construction."""
    ok = n = 0
    for pl in pairs:
        for low in (0, 1):
            lv = [7.0, 7.0]; lv[low] = 2.0
            c = {**pl, "init_levels": tuple(lv), "drain": (0.004, 0.004)}
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    r = run_trial(genome, spec, c, max_steps=PAIR_STEPS)
                fe = first_entered(r["path"], c)
            except (FloatingPointError, OverflowError):
                fe = None
            n += 1; ok += int(fe == low)
    return ok / n if n else 0.0


def fitness(genome, spec, cfgs, pairs, *, balance_w=0.2, hunger_w=0.3, max_steps=None) -> float:
    """survival (longevity, DOMINANT) + balance_w * time-avg-min-nutrient
    + hunger_w * paired-hunger.

    Survival over the long horizon is the main driver: to live the full trial the
    agent must keep returning to BOTH resources, so longevity already forces the
    hunger-driven back-and-forth (Agmon & Beer 2014 §2.2). The small balance +
    paired-hunger terms only *nudge* toward clean state-dependent choice; at this
    weighting they cannot outweigh survival, so they do not trade it away (the
    failure mode of the earlier short-horizon, hunger-heavy weighting).
    """
    ms = int(max_steps or MAX_STEPS)
    tot = 0.0
    for c in cfgs:
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                r = run_trial(genome, spec, c, max_steps=ms)
            base = r["survival"] / ms
            balance = float((r["levels_hist"].min(axis=1) / CAP).sum()) / ms
            tot += base + balance_w * balance
        except (FloatingPointError, OverflowError):
            pass
    surv_balance = tot / len(cfgs)
    if not hunger_w or not pairs:                   # pure longevity -> skip the hunger probe
        return surv_balance
    return surv_balance + hunger_w * hunger_pair_score(genome, spec, pairs)


# --------------------------------------------------------------------------- #
# diagnostics (validation only — never in the fitness)
# --------------------------------------------------------------------------- #
def _nav_terms(r, c):
    path, lh, outs = r["path"], r["levels_hist"], r["outputs"]
    if len(path) < 3:
        return 0.0, 0.0
    A = np.array(c["resource_a"]); B = np.array(c["resource_b"])
    tgt = np.where((lh[:, 0] <= lh[:, 1])[:, None], A, B); to = tgt - path
    dist = np.linalg.norm(to, axis=1); appr = float(np.mean(dist[1:] < dist[:-1]))
    h = np.diff(path, axis=0); cr = h[:, 0] * to[:-1, 1] - h[:, 1] * to[:-1, 0]
    tq = (outs[:, -1] - outs[:, -2])[:-1]
    m = (np.abs(cr) > 1e-6) & (np.abs(tq) > 1e-6)
    ctrl = float(np.mean(np.sign(tq[m]) * np.sign(cr[m]))) if m.any() else 0.0
    return appr, ctrl


def diagnostics(genome, spec, battery) -> dict:
    surv, alive, appr, ctrl, mvar = [], 0, [], [], []
    for c in battery:
        r = run_trial(genome, spec, c, record=True)
        surv.append(r["survival"] / MAX_STEPS); alive += int(r["alive_at_end"])
        a, cc = _nav_terms(r, c); appr.append(a); ctrl.append(cc)
        mvar.append(float(np.var(r["outputs"][:, -2:])))
    return {"survival": round(float(np.mean(surv)), 3), "alive": alive, "n": len(battery),
            "approach": round(float(np.mean(appr)), 3), "control": round(float(np.mean(ctrl)), 3),
            "motor_var": round(float(np.mean(mvar)), 4)}


def hunger_flip(genome, spec, *, trials=12, seed=321) -> tuple[float, int]:
    """Independent hunger-response probe (held-out placements, not the training
    pairs): fix placement, vary which nutrient starts low, does the first-entered
    resource track the low one?"""
    rng = np.random.default_rng(seed); ok = n = 0
    for _ in range(trials):
        a = rng.uniform(20.0, 42.0, 2); b = np.clip(a + 40.0 * np.array([1.0, 0.2]), 5.0, 95.0)
        start = (a + b) / 2.0; ang = float(rng.uniform(0, 2 * np.pi))
        for low in (0, 1):
            lv = [7.0, 7.0]; lv[low] = 2.0
            c = {"resource_a": tuple(a), "resource_b": tuple(b), "start_pos": tuple(start),
                 "start_angle": ang, "init_levels": tuple(lv), "radius_a": 7.0, "radius_b": 7.0,
                 "drain": (0.005, 0.005)}
            fe = first_entered(run_trial(genome, spec, c, max_steps=1500)["path"], c)
            if fe is not None:
                n += 1; ok += int(fe == low)
    return (ok / n if n else float("nan")), n
