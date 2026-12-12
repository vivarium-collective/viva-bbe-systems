"""The committed forager seed: what it DOES and DOES NOT reproduce (Agmon & Beer 2014).

The analyzed agent is MORPHOLOGY M1 (two side chemosensory stalks at +-90 deg +
internal nutrient sensors), evolved by the workspace's own GA/CMA for longevity.

HONEST SCOPE (see the investigation verdict). Two things are real and pinned here:
the agent NAVIGATES to both resources and sustains both nutrients on its reachable
envelope (sep <= 38), outliving a non-mover; and it uses its INITIAL metabolic
state to set its opening trajectory. One thing is NOT reproduced and is pinned as a
negative: continuous, state-dependent action switching. The decisive test is
ablation TIMING — silencing the internal nutrient sensors from the start costs real
survival (startup state-use), but silencing them only AFTER the agent settles costs
essentially nothing. The brain locks into a fixed open-loop orbit; the anti-phase /
sawtooth "switching signature" is the footprint of that orbit over two
near-equidistant resources, not of ongoing internally-driven switching.
"""
import numpy as np

from viva_bbe_systems.tasks.evolve_forager import load_seed, DEFAULT_PATH, forager_spec
from viva_bbe_systems.tasks import forager_naveval as nv
from viva_bbe_systems.bodies.chemotactic_forager import ChemotacticForager
from viva_bbe_systems.agents.forager_agent import ForagerAgent
from viva_bbe_systems.genome import decode
from viva_bbe_systems.tasks.forager_fitness import run_config

MORPH = "M1"
MAX_STEPS = 2000
BATTERY_SEED = 20241211            # pins a fixed reachable battery (held out of evolution)
TRANSIENT = 300                    # steps after which the brain has settled into its orbit


def _battery():
    """Fixed reachable battery (sep <= 38, swap + asymmetric drain)."""
    return nv.sample_configs(np.random.default_rng(BATTERY_SEED), 16,
                             difficulty=0.6, swap=True, sep_max=38.0)


def _survival(genome, *, ablate_after=None):
    """Mean survival over the battery, optionally zeroing the INTERNAL nutrient
    sensors from step `ablate_after` on (None = never)."""
    spec = forager_spec(MORPH)
    return float(np.mean([
        nv.run_trial(genome, spec, c, max_steps=MAX_STEPS, ablate_internal_after=ablate_after)["survival"]
        for c in _battery()]))


def _run_all(genome):
    """(forages-both count, mean survival) over the battery, no ablation."""
    spec = forager_spec(MORPH)
    agent = ForagerAgent(decode(np.asarray(genome, float), spec), ChemotacticForager(MORPH))
    both, survs = 0, []
    for c in _battery():
        r = run_config(agent, c, max_steps=MAX_STEPS)
        lh = r["levels_hist"]
        if float(np.diff(lh[:, 0]).max()) > 0 and float(np.diff(lh[:, 1]).max()) > 0:
            both += 1
        survs.append(r["survival"])
    return both, float(np.mean(survs))


def test_seed_forages_both_and_outlives_nonmover():
    """REAL: the agent navigates to both resources and outlives a passive non-mover."""
    assert DEFAULT_PATH.exists(), "committed forager seed missing"
    g = load_seed(DEFAULT_PATH)
    both, mean_surv = _run_all(g)
    n = len(_battery())
    assert both >= 13, f"only forages both in {both}/{n} reachable configs"
    nm = np.zeros(len(g)); nm[:forager_spec(MORPH).size] = 1.0
    _, nm_surv = _run_all(nm)
    assert mean_surv > 1.25 * nm_surv, f"mean survival {mean_surv:.0f} not >> non-mover {nm_surv:.0f}"


def test_seed_uses_initial_metabolic_state_at_startup():
    """REAL: the agent uses its INITIAL metabolic state to set its opening trajectory.
    Ablating the internal nutrient sensors from t=0 measurably hurts (~225 on this
    battery) — initial-condition / startup-driven behaviour."""
    g = load_seed(DEFAULT_PATH)
    start_drop = _survival(g) - _survival(g, ablate_after=0)
    assert start_drop > 80, (
        f"ablating internal sensors from the start barely changed survival "
        f"(drop {start_drop:.0f}) => no startup state-use")


def test_seed_is_open_loop_after_transient():
    """NEGATIVE (the paper's claim is NOT reproduced): after the agent settles, its
    behaviour no longer depends on metabolic state. Ablating the internal nutrient
    sensors only AFTER the transient (t >= TRANSIENT) costs essentially nothing and
    far less than ablating from the start — the brain has locked into a fixed
    open-loop orbit, not ongoing state-dependent switching. Observed: startup drop
    ~225 vs post-transient drop ~2."""
    g = load_seed(DEFAULT_PATH)
    intact = _survival(g)
    start_drop = intact - _survival(g, ablate_after=0)
    late_drop = intact - _survival(g, ablate_after=TRANSIENT)
    assert late_drop < 60, (
        f"post-transient ablation cost {late_drop:.0f} — expected ~0 (open-loop)")
    assert late_drop < 0.3 * start_drop, (
        f"post-transient drop {late_drop:.0f} is not << startup drop {start_drop:.0f}; "
        f"this test pins the OPEN-LOOP (startup-only) nature of the committed seed")


def test_seed_is_deterministic():
    g = load_seed(DEFAULT_PATH)
    assert _run_all(g) == _run_all(g)
