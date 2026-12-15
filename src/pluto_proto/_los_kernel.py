"""Optional parallel line integrator for channels sharing a response grid."""

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def integrate(temperature, ne, nh, weights, logne, logt, tables, fills, minimum, out):
    nx, ny, nz = temperature.shape
    channels = out.shape[0]
    for ray in prange(nx * ny):
        i, j = ray % nx, ray // nx
        for k in range(nz):
            t, e, h = temperature[i, j, k], ne[i, j, k], nh[i, j, k]
            if not (np.isfinite(t) and np.isfinite(e) and np.isfinite(h)):
                continue
            if t <= 0.0 or t < minimum or e <= 0.0 or h <= 0.0 or weights[k] == 0.0:
                continue
            lt, le = np.log10(t), np.log10(e)
            measure = e * h * weights[k]
            if lt < logt[0] or lt > logt[-1] or le < logne[0] or le > logne[-1]:
                for channel in range(channels):
                    out[channel, i, j] += measure * fills[channel]
                continue
            a = min(np.searchsorted(logne, le, side="right") - 1, logne.size - 2)
            b = min(np.searchsorted(logt, lt, side="right") - 1, logt.size - 2)
            f = (le - logne[a]) / (logne[a + 1] - logne[a])
            g = (lt - logt[b]) / (logt[b + 1] - logt[b])
            for channel in range(channels):
                low = (1.0 - g) * tables[channel, a, b] + g * tables[channel, a, b + 1]
                high = (1.0 - g) * tables[channel, a + 1, b] + g * tables[
                    channel, a + 1, b + 1
                ]
                out[channel, i, j] += measure * ((1.0 - f) * low + f * high)
