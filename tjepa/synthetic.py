"""Generador sintético de un grafo de conceptos que evoluciona año a año.

Sirve para validar la mecánica del JEPA antes de usar datos reales.
Se "plantan" convergencias entre campos lejanos (el análogo de imprenta -> 3D):
dos campos que no se tocan empiezan a acercarse en un espacio latente oculto
y, con rezago, aparecen co-ocurrencias entre conceptos de ambos.

Salida: npz con
  W      (T, N, N)  co-ocurrencias por año (simétrica, diagonal 0)
  years  (T,)
  field  (N,)       campo de cada concepto (solo para análisis)
  names  (N,)
"""
from __future__ import annotations

import numpy as np


def generate(n_nodes=300, n_fields=10, dim=8, years=(1990, 2025), n_converge=5,
             seed=0):
    rng = np.random.default_rng(seed)
    y0, y1 = years
    T = y1 - y0 + 1
    field = np.repeat(np.arange(n_fields), n_nodes // n_fields)
    N = len(field)

    centers = rng.normal(0, 3.0, size=(n_fields, dim))
    offsets = rng.normal(0, 0.8, size=(N, dim))
    slow_drift = rng.normal(0, 0.03, size=(n_fields, dim))

    # Convergencias plantadas: (campo a, campo b, año inicio, duración)
    pairs = set()
    conv = []
    while len(conv) < n_converge:
        a, b = rng.choice(n_fields, 2, replace=False)
        if (min(a, b), max(a, b)) in pairs:
            continue
        pairs.add((min(a, b), max(a, b)))
        start = int(rng.integers(T - 18, T - 6))
        dur = int(rng.integers(8, 14))
        conv.append((int(a), int(b), start, dur))

    activity = rng.lognormal(0, 0.6, size=N)  # productividad propia del concepto
    W = np.zeros((T, N, N), dtype=np.float32)
    cum = np.zeros((N, N), dtype=np.float32)

    for t in range(T):
        c_t = centers + slow_drift * t
        for a, b, s, d in conv:
            if t >= s:
                frac = min(1.0, (t - s) / d)
                mid = (centers[a] + centers[b]) / 2
                # a y b se mueven hacia el punto medio (hasta 85% del camino)
                c_t[a] = c_t[a] + 0.85 * frac * (mid - centers[a])
                c_t[b] = c_t[b] + 0.85 * frac * (mid - centers[b])
        x = c_t[field] + offsets
        d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
        volume = 1.0 + 0.06 * t  # la ciencia crece
        act = np.sqrt(np.outer(activity, activity)) * volume
        # cierre triádico sobre lo acumulado
        A = (cum > 0).astype(np.float32)
        common = A @ A
        logit = -4.2 - 0.32 * d2 + np.log(act) + 0.12 * np.log1p(common)
        lam = np.exp(logit) * 6.0
        counts = rng.poisson(np.clip(lam, 0, 50))
        counts = np.triu(counts, 1)
        counts = counts + counts.T
        W[t] = counts
        cum += counts

    names = np.array([f"F{f}_C{i}" for i, f in enumerate(field)])
    yrs = np.arange(y0, y1 + 1)
    return dict(W=W, years=yrs, field=field, names=names,
                convergences=np.array(conv))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic_s0.npz")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    d = generate(seed=a.seed)
    np.savez_compressed(a.out, **d)
    W = d["W"]
    print("snapshots", W.shape, "co-ocurrencias totales", int(W.sum() / 2))
    print("convergencias plantadas (a, b, inicio, duración):")
    for c in d["convergences"]:
        print("  ", c.tolist(), "-> año", d["years"][c[2]])
