"""Natural strong masculine eyelashes & sculpted eyebrows for Lu (05 · 陆同学, NO glasses)."""
from surface import *
from numpy import pi


def build(d):
    col = '02  睫毛与眉毛'
    lashmat = hair_material('睫毛 / 乌黑', .970, .10, .44)
    browmat = hair_material('眉毛 / 浓黑', .955, .13, .44)
    v = d['v']
    t = d['tags']
    q = d['q']
    ed = np.intersect1d(q[t == 0], q[t == 7])
    rng = np.random.default_rng(6205)

    for s in [-1, 1]:
        points = v[ed[(v[ed, 0] - 5.) * s > 0]]
        center = points.mean(0)
        for upper in [True, False]:
            take = points[(points[:, 1] > center[1]) == upper]
            take = take[np.argsort(take[:, 0] * s)]
            u = np.linspace(0, 1, 14)[None, :]
            count = 96 if upper else 52
            dist = np.linspace(.05, .97, count) + rng.normal(0, .004, count)
            arc = np.linalg.norm(np.diff(take, axis=0), axis=1).cumsum()
            arc = np.r_[0, arc / arc[-1]]
            P = np.column_stack([np.interp(dist, arc, take[:, k]) for k in range(3)])
            P[:, 2] += .55
            P[:, 1] += .16 if upper else -.10
            length = rng.uniform(.70, .98, count) * np.maximum(np.sin(dist * 2.55), 0.) ** .58 * (5.6 if upper else 2.8)
            length = length[:, None]
            dx = (dist[:, None] - .20 + .10 * rng.normal(size=(count, 1))) * s * length * u * .52
            dy = length * (u ** 1.65 * .78 - .05 * u) if upper else -.50 * u * length
            dz = length * (1.12 * u - .38 * u ** 2)
            paths = P[:, None, :] + np.stack([dx, dy, dz], -1)
            radii = rng.uniform(.040, .066, (count, 1)) * (1. - .95 * u ** 1.12)
            curves('顶睫毛' if upper else '下睫毛', paths, radii, lashmat, col)

        # Crisp strong horizontal-arched masculine eyebrows aligned directly ON Lu's natural brow ridge (y ~ 1654..1659)
        count = 720
        t0 = rng.uniform(.01, .98, count)
        x = 5.2 + s * (12.0 + 44.0 * t0)
        y = 1654.8 + 3.4 * np.sin(t0 * 2.35) - 2.0 * t0 ** 5 + rng.normal(0, 1.9, count)
        face = np.unique(q[t == 0])
        fp = v[face]
        fp = fp[(fp[:, 2] > 60) & (fp[:, 1] > 1640) & (fp[:, 1] < 1690)]

        def surf(xx, yy):
            d2 = np.square(xx[..., None] - fp[:, 0]) + np.square(yy[..., None] - fp[:, 1])
            w = np.exp(-d2 / 24.)
            return (w @ fp[:, 2]) / (1e-7 + w.sum(-1))

        u = np.linspace(0, 1, 8)[None, :]
        x = x[:, None] + s * u * rng.uniform(3.2, 6.0, (count, 1)) * (.48 + .46 * t0[:, None])
        y = y[:, None] + u * rng.uniform(1.8, 3.4, (count, 1)) * (1. - t0[:, None] * 1.25) - .75 * u ** 2
        z = surf(x, y) + .82 + .28 * np.sin(u * pi)
        curve = np.stack([x, y, z], -1)
        curves('眉弓 · 单根毛发', curve, rng.uniform(.035, .062, (count, 1)) * (1 - .90 * u), browmat, col)
