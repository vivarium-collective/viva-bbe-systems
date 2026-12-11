"""Fast checks for the IC-driven navigation recipe (forager_naveval).

These guard the task/objective machinery, not the full evolution (which is a
heavy offline run). Kept small so CI stays quick.
"""
import numpy as np
import pytest

from viva_bbe_systems.tasks import forager_naveval as nv
from viva_bbe_systems.tasks.evolve_forager import forager_spec, load_seed

SPEC = forager_spec("M2")
_REQUIRED = {"resource_a", "resource_b", "start_pos", "start_angle", "init_levels",
             "radius_a", "radius_b", "drain", "swap"}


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


def test_reactive_navigator_survives_gentle():
    # a gentle, reachable config: a competent M2-observable policy should survive
    c = nv.sample_configs(np.random.default_rng(3), 1, difficulty=0.0)[0]
    steps, alive = nv.reactive_rollout(c)
    assert alive and steps == nv.MAX_STEPS - 1 or steps >= nv.MAX_STEPS - 1


def test_fitness_finite_and_scored():
    cfgs = nv.sample_configs(np.random.default_rng(4), 3, difficulty=0.5)
    pairs = nv.sample_pairs(np.random.default_rng(5), 3)
    f = nv.fitness(load_seed(), SPEC, cfgs, pairs)
    assert np.isfinite(f) and f >= 0.0


def test_hunger_pair_score_in_unit_interval():
    pairs = nv.sample_pairs(np.random.default_rng(6), 3)
    s = nv.hunger_pair_score(load_seed(), SPEC, pairs)
    assert 0.0 <= s <= 1.0


def test_diagnostics_keys():
    batt = nv.sample_configs(np.random.default_rng(7), 2, difficulty=1.0)
    d = nv.diagnostics(load_seed(), SPEC, batt)
    assert {"survival", "alive", "approach", "control", "motor_var"} <= set(d)
