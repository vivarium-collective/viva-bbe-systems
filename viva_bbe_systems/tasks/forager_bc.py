"""Gradient-based behaviour cloning for the forager CTRNN.

Black-box optimisers (CMA-ES) cannot fit the 143-parameter CTRNN to a reference
controller as a regression — the action-MSE plateaus and the clone fails
closed-loop. Behaviour cloning IS a supervised problem, so we fit it with
gradient descent: exact backprop-through-time through the CTRNN's Euler update

    a_t   = y_t + theta;      sa_t = sigma(a_t)
    d_t   = (-y_t + W @ sa_t + I_t) / tau
    y_t+1 = y_t + dt * d_t
    o_t   = sigma(y_t+1 + theta)        # the step() output used to drive the motors

matching ForagerAgent.run_trial exactly (motors = o_t[-1] (right), o_t[-2] (left),
sensors fill I_t[:ns]). Loss is MSE of the two motor outputs vs the expert action.
Params (tau, theta, W) are optimised with Adam and projected to the genome bounds.
No autodiff dependency — pure numpy.
"""
from __future__ import annotations

import numpy as np

from ..ctrnn import sigmoid, center_crossing_biases
from ..genome import genome_length, _bounds_arrays, GenomeSpec


def _bptt_demo(tau, theta, W, ins, acts, dt, ns):
    """Forward + backward over one demo. Returns (loss, count, gtau, gtheta, gW).
    ins[t] = sensor vector (len ns); acts[t] = (o_right, o_left) target."""
    n = tau.shape[0]
    T = len(ins)
    y = np.zeros(n)
    Ys = np.empty((T, n)); sas = np.empty((T, n)); ds = np.empty((T, n)); outs = np.empty((T, n))
    for t in range(T):
        I = np.zeros(n); I[:ns] = ins[t]
        sa = sigmoid(y + theta)
        d = (-y + W @ sa + I) / tau
        Ys[t] = y; sas[t] = sa; ds[t] = d
        y = y + dt * d
        outs[t] = sigmoid(y + theta)
    acts = np.asarray(acts, float)
    # loss: motor outputs o[-1] (right) vs act[:,0], o[-2] (left) vs act[:,1]
    er = outs[:, -1] - acts[:, 0]; el = outs[:, -2] - acts[:, 1]
    loss = float(np.sum(er * er + el * el)); count = 2 * T

    gtau = np.zeros(n); gtheta = np.zeros(n); gW = np.zeros((n, n))
    gnext = np.zeros(n)                                  # grad wrt Y_{t+1} from later steps
    for t in range(T - 1, -1, -1):
        out = outs[t]
        dout = np.zeros(n)
        dout[-1] = 2.0 * er[t]; dout[-2] = 2.0 * el[t]
        db = dout * out * (1.0 - out)                    # grad wrt b_t = Y_{t+1}+theta
        gtheta += db
        gY1 = gnext + db                                 # total grad wrt Y_{t+1}
        sa = sas[t]; sp = sa * (1.0 - sa)
        gtau_vec = gY1 / tau
        Wt_gtau = W.T @ gtau_vec
        gW += dt * np.outer(gtau_vec, sa)
        gtau += -dt * gtau_vec * ds[t]
        gtheta += dt * sp * Wt_gtau
        gnext = gY1 + dt * (-gtau_vec + sp * Wt_gtau)     # grad wrt Y_t
    return loss, count, gtau, gtheta, gW


def fit_bc(demos, spec: GenomeSpec, *, iters=400, lr=0.02, seed=0,
           init_genome=None, log=None):
    """Fit the CTRNN to the (ins, acts) demos by BPTT + Adam, projected to bounds.
    Returns a genome (encoded, clipped). `demos` = list of (ins, acts)."""
    n = spec.size
    lo, hi = _bounds_arrays(spec)
    rng = np.random.default_rng(seed)
    if init_genome is not None:
        g = np.clip(np.asarray(init_genome, float), lo, hi)
        tau = g[:n].copy(); theta = g[n:2 * n].copy(); W = g[2 * n:].reshape(n, n).copy()
    else:
        tau = np.ones(n)
        W = 0.5 * rng.standard_normal((n, n))
        theta = center_crossing_biases(W)
    tlo, thi = spec.tau_range; blo, bhi = spec.bias_range; wlo, whi = spec.weight_range
    dt = 0.01

    params = [tau, theta, W]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    best_g, best_mse = None, np.inf
    for it in range(1, iters + 1):
        gtau = np.zeros(n); gtheta = np.zeros(n); gW = np.zeros((n, n))
        tot = 0.0; cnt = 0
        for ins, acts in demos:
            l, c, ga, gt, gw = _bptt_demo(tau, theta, W, ins, acts, dt, _ns(ins))
            gtau += ga; gtheta += gt; gW += gw; tot += l; cnt += c
        mse = tot / max(cnt, 1)
        grads = [gtau / max(cnt, 1), gtheta / max(cnt, 1), gW / max(cnt, 1)]
        for i, (p, gr) in enumerate(zip(params, grads)):
            m[i] = b1 * m[i] + (1 - b1) * gr
            v[i] = b2 * v[i] + (1 - b2) * gr * gr
            mh = m[i] / (1 - b1 ** it); vh = v[i] / (1 - b2 ** it)
            p -= lr * mh / (np.sqrt(vh) + eps)
        np.clip(tau, tlo, thi, out=tau); np.clip(theta, blo, bhi, out=theta); np.clip(W, wlo, whi, out=W)
        g = np.concatenate([tau, theta, W.reshape(-1)])
        if mse < best_mse:
            best_mse, best_g = mse, g.copy()
        if log and (it % 50 == 0 or it == 1 or it == iters):
            log(f"    [grad-bc] iter {it:4d} action-MSE={mse:.4f}")
    assert best_g.size == genome_length(spec)
    return best_g, float(best_mse)


def _ns(ins):
    a = np.asarray(ins[0]) if len(ins) else np.zeros(0)
    return a.shape[0]
