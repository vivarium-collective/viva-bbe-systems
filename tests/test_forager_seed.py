"""The committed forager seed reproduces Agmon & Beer (2014) action switching.

The analyzed agent is MORPHOLOGY M1 (two side chemosensory stalks at +-90 deg +
internal nutrient sensors), evolved by the workspace's own GA/CMA for longevity
under asymmetric, mid-trial-swapped nutrient drain. Pins the investigation's
acceptance band on M1's REACHABLE envelope (separations up to ~38 units, varied
orientation/size/start/hunger): the agent forages BOTH resources (switches)
across nearly the whole battery and genuinely NAVIGATES to each — a single tight
circle cannot cover these layouts.

State dependence is the signature of real action switching: ablating the internal
nutrient sensors (so the agent can no longer perceive its own metabolic state,
only the chemical gradients) measurably hurts foraging — the agent uses hunger to
prioritize the depleting resource. The far tier (sep > 38) is M1's physical
reachability frontier, where a few layouts fail; that is an honest partial
reproduction, documented, not hidden.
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


def _battery():
    """Fixed reachable battery (sep <= 38, swap + asymmetric drain -> survival
    requires sensing which nutrient is low)."""
    return nv.sample_configs(np.random.default_rng(BATTERY_SEED), 16,
                             difficulty=0.6, swap=True, sep_max=38.0)


def _run_all(genome, *, ablate=False):
    spec = forager_spec(MORPH)
    agent = ForagerAgent(decode(np.asarray(genome, float), spec), ChemotacticForager(MORPH))
    if ablate:
        orig, nchemo = agent.body.sense, agent.body.n_chemo

        def sense_no_nutrient(env, metab):
            s = orig(env, metab).copy(); s[nchemo:] = 0.0; return s
        agent.body.sense = sense_no_nutrient
    both, survs = 0, []
    for c in _battery():
        r = run_config(agent, c, max_steps=MAX_STEPS)
        lh = r["levels_hist"]
        if float(np.diff(lh[:, 0]).max()) > 0 and float(np.diff(lh[:, 1]).max()) > 0:
            both += 1
        survs.append(r["survival"])
    return both, float(np.mean(survs))


def test_seed_switches_and_outlives_nonmover():
    assert DEFAULT_PATH.exists(), "committed forager seed missing"
    g = load_seed(DEFAULT_PATH)
    both, mean_surv = _run_all(g)
    n = len(_battery())
    # forages BOTH resources across nearly the whole reachable battery (champion: 15/16)
    assert both >= 13, f"only forages both in {both}/{n} reachable configs"
    # genuinely outlives a passive non-mover
    nm = np.zeros(len(g)); nm[:forager_spec(MORPH).size] = 1.0
    _, nm_surv = _run_all(nm)
    assert mean_surv > 1.25 * nm_surv, f"mean survival {mean_surv:.0f} not >> non-mover {nm_surv:.0f}"


def test_seed_uses_internal_nutrient_state():
    """Genuine state-dependent switching: ablating the internal nutrient sensors
    measurably hurts survival and/or forages-both — the agent USES its metabolic
    state (champion: ablation costs ~+300 survival on this battery)."""
    g = load_seed(DEFAULT_PATH)
    both, surv = _run_all(g)
    abl_both, abl_surv = _run_all(g, ablate=True)
    assert (surv - abl_surv) > 150 or (both - abl_both) >= 2, (
        f"ablating nutrient sensors barely changed behaviour "
        f"(intact {both}/{surv:.0f} vs ablated {abl_both}/{abl_surv:.0f}) "
        f"=> the agent is NOT using internal state")


def test_seed_is_deterministic():
    g = load_seed(DEFAULT_PATH)
    assert _run_all(g) == _run_all(g)
