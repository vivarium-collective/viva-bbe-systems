"""Fast checks for the IC-driven navigation recipe (forager_naveval).

These guard the task/objective machinery, not the full evolution (which is a
heavy offline run). Kept small so CI stays quick.
"""
import numpy as np
import pytest

from viva_bbe_systems.tasks import forager_naveval as nv
from viva_bbe_systems.tasks.evolve_forager import forager_spec
from viva_bbe_systems.genome import _bounds_arrays

SPEC = forager_spec(nv.MORPH)
_REQUIRED = {"resource_a", "resource_b", "start_pos", "start_angle", "init_levels",
             "radius_a", "radius_b", "drain", "swap"}


def _genome():
    """A valid in-bounds genome for the active morphology (machinery tests don't
    need an evolved one)."""
    lo, hi = _bounds_arrays(SPEC)
    return lo + 0.5 * (hi - lo)


def test_sample_configs_shape_and_keys():
    cfgs = nv.sample_configs(np.random.default_rng(0), 8, difficulty=1.0)
    assert len(cfgs) == 8
    for c in cfgs:
        assert _REQUIRED <= set(c)
        assert 0 < c["swap"] < nv.MAX_STEPS
        assert c["drain"][0] > 0 and c["drain"][1] > 0


def test_difficulty_widens_separation():
    def mean_sep(d):
        cfgs = nv.sample_configs(np.random.default_rng(1), 24, difficulty=d)
        return np.mean([np.linalg.norm(np.subtract(c["resource_a"], c["resource_b"])) for c in cfgs])
    assert mean_sep(1.0) > mean_sep(0.0)        # harder -> resources further apart


def test_sample_pairs_equidistant_start():
    for pl in nv.sample_pairs(np.random.default_rng(2), 5):
        a, b, s = map(np.array, (pl["resource_a"], pl["resource_b"], pl["start_pos"]))
        assert np.linalg.norm(s - a) == pytest.approx(np.linalg.norm(s - b), abs=1e-6)


def test_reactive_navigator_forages_gentle():
    # On gentle, reachable configs the M2-observable seed expert should FORAGE:
    # survive well past one metabolism cycle (~1750 steps), which it can only do
    # by reaching and eating a resource. (Surviving the full long horizon is an
    # evolved skill, not expected of the hand-coded seed — Agmon & Beer 2014.)
    cfgs = nv.sample_configs(np.random.default_rng(3), 6, difficulty=0.0)
    steps = [nv.reactive_rollout(c)[0] for c in cfgs]
    assert np.mean(steps) > 1800


def test_sample_mixed_spans_difficulties():
    cfgs = nv.sample_mixed(np.random.default_rng(8), 2, (0.0, 1.0))
    assert len(cfgs) == 4
    seps = [np.linalg.norm(np.subtract(c["resource_a"], c["resource_b"])) for c in cfgs]
    assert max(seps) > min(seps)        # the battery mixes near and far


def test_fitness_finite_and_scored():
    cfgs = nv.sample_configs(np.random.default_rng(4), 3, difficulty=0.5)
    pairs = nv.sample_pairs(np.random.default_rng(5), 3)
    f = nv.fitness(_genome(), SPEC, cfgs, pairs)
    assert np.isfinite(f) and f >= 0.0


def test_hunger_pair_score_in_unit_interval():
    pairs = nv.sample_pairs(np.random.default_rng(6), 3)
    s = nv.hunger_pair_score(_genome(), SPEC, pairs)
    assert 0.0 <= s <= 1.0


def test_diagnostics_keys():
    batt = nv.sample_configs(np.random.default_rng(7), 2, difficulty=1.0)
    d = nv.diagnostics(_genome(), SPEC, batt)
    assert {"survival", "alive", "approach", "control", "motor_var"} <= set(d)
