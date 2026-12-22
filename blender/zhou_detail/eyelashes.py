"""Natural 3D eyelashes & softly arched brows for Zhou (02 · 周同学, eye at y ~ 1512 mm)."""
from surface import *
from numpy import sin, cos, pi


def build(d):
    col = '03  睫毛与眉毛'
    lashmat = hair_material('睫毛 / 乌黑', .96, .12, .44)
    browmat = hair_material('眉毛 / 深黑棕', .90, .18, .44)
    v = d['v']
    t = d['tags']
    q = d['q']
    ed = np.intersect1d(q[t == 0], q[t == 7])
    rng = np.random.default_rng(4219)

    for s in [-1, 1]:
        points = v[ed[(v[ed, 0] - 5.) * s > 0]]
        center = points.mean(0)
        for upper in [True, False]:
            take = points[(points[:, 1] > center[1]) == upper]
            take = take[np.argsort(take[:, 0] * s)]
            u = np.linspace(0, 1, 16)[None, :]
            count = 108 if upper else 64
            dist = np.linspace(.05, .975, count) + rng.normal(0, .004, count)
            arc = np.linalg.norm(np.diff(take, axis=0), axis=1).cumsum()
            arc = np.r_[0, arc / arc[-1]]
            P = np.column_stack([np.interp(dist, arc, take[:, k]) for k in range(3)])
            P[:, 2] += .60
            P[:, 1] += .18 if upper else -.10
            length = rng.uniform(.74, 1.04, count) * np.maximum(np.sin(dist * 2.55), 0.) ** .58 * (7.2 if upper else 3.5)
            length = length[:, None]
            dx = (dist[:, None] - .20 + .10 * rng.normal(size=(count, 1))) * s * length * u * .56
            dy = length * (u ** 1.65 * .86 - .05 * u) if upper else -.54 * u * length
            dz = length * (1.16 * u - .40 * u ** 2)
            paths = P[:, None, :] + np.stack([dx, dy, dz], -1)
            radii = rng.uniform(.040, .068, (count, 1)) * (1. - .96 * u ** 1.12)
            curves('顶睫毛' if upper else '下睫毛', paths, radii, lashmat, col)

        # Natural gentle arched eyebrows aligned over Zhou's photographed brows (y ~ 1530..1535)
        count = 520
        t0 = rng.uniform(.01, .97, count)
        x = 5. + s * (12.0 + 41.5 * t0)
        y = 1530.5 + 4.5 * np.sin(t0 * 2.50) - 2.6 * t0 ** 5 + rng.normal(0, 1.35, count)
        face = np.unique(q[t == 0])
        fp = v[face]
        fp = fp[(fp[:, 2] > 60) & (fp[:, 1] > 1516) & (fp[:, 1] < 1566)]

        def surf(xx, yy):
            d2 = np.square(xx[..., None] - fp[:, 0]) + np.square(yy[..., None] - fp[:, 1])
            w = np.exp(-d2 / 24.)
            return (w @ fp[:, 2]) / (1e-7 + w.sum(-1))

        u = np.linspace(0, 1, 8)[None, :]
        x = x[:, None] + s * u * rng.uniform(3.0, 5.4, (count, 1)) * (.48 + .46 * t0[:, None])
        y = y[:, None] + u * rng.uniform(2.0, 3.5, (count, 1)) * (1. - t0[:, None] * 1.28) - .75 * u ** 2
        z = surf(x, y) + .85 + .30 * np.sin(u * pi)
        curve = np.stack([x, y, z], -1)
        curves('眉弓 · 单根毛发', curve, rng.uniform(.028, .052, (count, 1)) * (1 - .90 * u), browmat, col)
