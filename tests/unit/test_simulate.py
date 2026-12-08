import numpy as np
import pytest

from iondiff.simulate import simulate


def test_shapes_and_start_at_origin():
    t, x = simulate(n_particles=8, dim=3, dt=0.05, n_steps=20)
    assert x.shape == (21, 8, 3)
    assert t.shape == (21,)
    assert np.isclose(t[-1], 1.0)
    assert np.all(x[0] == 0.0)

def test_zero_nois_gives_straight_line():
    # D = 0 removes randomness, so x(t) = v t exactly
    t, x = simulate(n_particles=3, dim=2, D=0.0, drift=(0.5, -0.2), dt=0.1, n_steps=20)
    assert np.allclose(x, t[:, None, None]*np.array([0.5, -0.2]))

def test_seed_controls_reproducibility():
    _, a = simulate(n_particles=20, n_steps=10, seed=1)
    _, b = simulate(n_particles=20, n_steps=10, seed=1)
    _, c = simulate(n_particles=20, n_steps=10, seed=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)

def test_bad_input_raises():
    with pytest.raises(ValueError):
        simulate(D=-1.0)
    with pytest.raises(ValueError):
        simulate(dim=2, drift=(1.0, )) # wrong length would otherwise broadcast silently