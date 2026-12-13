"""Apparatus for the timescale-and-capability study (Agmon & Beer 2014 forager).

Pins the knobs and certifications that study depends on:
  * `evo_spec(tau_range=...)` -- the decisive TIMESCALE knob (native (1,10) = the
    open-loop trap; compressed (0.25,2.5) = the responsive band);
  * `evo_spec(n_inter=...)` -- the network-CAPACITY knob;
  * `expert_ceiling` / `open_loop_survival` -- the non-gameability certification: on
    the hard battery a reactive closed-loop policy survives (near) all configs while a
    metabolic-state-blind policy dies, so an open-loop orbit cannot win.
"""
import numpy as np

from viva_bbe_systems.tasks import forager_naveval as nv
from viva_bbe_systems.agents.forager_agent import N_INTER, MORPHOLOGY_SIZE
from viva_bbe_systems.genome import _bounds_arrays, genome_length, decode, random_genome
from viva_bbe_systems.tasks.evolve_forager import load_seed, DEFAULT_PATH, forager_spec

MORPH = "M1"


def _hard(n=8, horizon=2000, seed=7):
    return nv.hard_battery(np.random.default_rng(seed), n, horizon=horizon, n_swaps=6)


def test_tau_range_sets_the_searched_time_constant_band():
    """evo_spec's tau_range is the timescale knob: it sets the GA's tau bounds."""
    n = nv.evo_spec(MORPH).size
    lo, hi = _bounds_arrays(nv.evo_spec(MORPH, tau_range=(0.25, 2.5)))
    assert np.allclose(lo[:n], 0.25) and np.allclose(hi[:n], 2.5)
    # default stays Beer's native range (backward compatible)
    lo0, hi0 = _bounds_arrays(nv.evo_spec(MORPH))
    assert np.allclose(lo0[:n], 1.0) and np.allclose(hi0[:n], 10.0)


def test_n_inter_overrides_capacity_and_still_decodes():
    """n_inter changes only the interneuron count (sensors + motors unchanged)."""
    base = nv.evo_spec(MORPH).size
    assert base == MORPHOLOGY_SIZE[MORPH]
    big = nv.evo_spec(MORPH, n_inter=8)
    assert big.size == base - N_INTER + 8          # 6 sensors + 8 inter + 2 motors = 16
    net = decode(random_genome(big, np.random.default_rng(0)), big)
    assert net.size == big.size


def test_hard_battery_is_non_gameable_expert_lives_blind_dies():
    """Certification: on the hard battery the reactive closed-loop expert survives
    (near) all configs, while a competent navigator with its internal nutrient sensors
    zeroed from the start dies far sooner -- an open-loop policy cannot win."""
    bat = _hard()
    ceil = nv.expert_ceiling(bat, max_steps=2000)
    assert ceil["alive"] == ceil["n"], f"expert only survived {ceil['alive']}/{ceil['n']}"
    assert ceil["survival"] >= 0.95, ceil
    blind = nv.open_loop_survival(load_seed(DEFAULT_PATH), forager_spec(MORPH), bat, max_steps=2000)
    assert ceil["survival"] - blind > 0.3, (
        f"expert ceiling {ceil['survival']} not >> blind floor {blind} "
        f"=> battery is gameable open-loop")
