"""Sleek thin brushed-silver soft-rectangular wire-frame glasses + natural masculine eyelashes & brows for Xu (06 · 许同学)."""
from surface import *
from numpy import sin, cos, pi


def sp(v, k):
    return np.sign(v) * np.abs(v) ** k


def path(points, n=42):
    pts = np.array(points)
    from mathutils import Vector
    from mathutils.geometry import interpolate_bezier
    result = []
    T = np.gradient(pts, axis=0)
    for i, (s, t) in enumerate(zip(pts[:-1], pts[1:])):
        q = interpolate_bezier(Vector(s), Vector(s + T[i] / 3), Vector(t - T[i + 1] / 3), Vector(t), max(4, int(n / (len(pts) - 1))) + 1)
        result.extend(q[:-1])
    return np.vstack([np.asarray(result), pts[-1]])


def frame():
    col = '02  眼镜 · 银丝细方框'
    metal = material('镜框 / 拉丝淡银钛金属', [.66, .68, .70], r=.20, spec=.68, metal=.96, coat=.14)
    lens = corneal_surface()
    lens.name = '镜片 / 防蓝光镀膜'
    gloss = next(n for n in lens.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfAnisotropic')
    gloss.inputs[0].default_value = (.16, .22, .26, 1)
    gloss.inputs['Roughness'].default_value = .042
    pad_mat = material('硅胶鼻托 / 透明哑光', [.92, .91, .89], r=.18, spec=.42)
    next(n for n in pad_mat.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled').inputs['Transmission Weight'].default_value = .78
    tip = material('耳套 / 雾灰醋酸', [.36, .38, .40], r=.26, coat=.20)

    # Eye height = 1592 mm, interpupillary ~65.4 mm, soft rectangular rim matching stu-paper-start.png!
    def coords(x, y, z):
        x = x + 5.0
        return np.stack([x, y, 137.4 - .00265 * (x - 5.0) ** 2 + .05 * (x - 5.0) - .045 * (1587. - y) + z], -1)

    for s in [-1, 1]:
        tag = 'R' if s == 1 else 'L'

        def contour(a):
            # Sleek soft-square / rectangular scholarly rim (slightly wider horizontally, flat crisp top bar!)
            x = 34.4 + 27.0 * sp(cos(a), .62) + .8 * sin(a)
            y = 1587.2 + 19.6 * sp(sin(a), .64) + .9 * cos(a) + .35 * sin(2 * a)
            return x * s, y

        t, theta = np.meshgrid(np.arange(160) * 2 * pi / 160, np.arange(16) * 2 * pi / 16, indexing='ij')
        x, y = contour(t)
        w = 0.85 + .16 * np.exp(-((t - .32) / .20) ** 2)
        rho = cos(theta) * w
        z = sin(theta) * 1.12
        P = coords(x + rho * cos(t) * s, y + rho * sin(t), z)
        P = np.concatenate([P, P[:1]], 0)
        mesh('WireRim ' + tag, P, grid(len(P), 16, True, flip=s < 0), metal, col, 1)

        t, alpha = np.meshgrid(np.arange(128) * 2 * pi / 128, np.linspace(.0002, 1., 20))
        a, c = contour(t)
        X = s * 34.4 + alpha * (a - s * 34.4)
        Y = 1587.2 + alpha * (c - 1587.2)
        Z = 1.05 * (1 - alpha * alpha)
        glass = mesh('Lens · AR ' + tag, coords(X, Y, Z), grid(len(X), 128, True, flip=s > 0), lens, col, 1)
        glass.visible_shadow = False

        end_track = path([
            coords(s * 61.0, 1594.8, 0.0),
            coords(s * 67.2, 1595.4, -1.8),
            [5.0 + s * 73.0, 1594.5, 113.],
            [5.0 + s * 77.6, 1593.5, 85.],
            [5.0 + s * 81.2, 1590.0, 44.],
            [5.0 + s * 84.0, 1585.5, 22.],
            [5.0 + s * 83.6, 1573.5, 1.],
            [5.0 + s * 81.6, 1556.5, -10.],
        ], 86)
        tubes('Temple · silver ' + tag, [end_track[:64]], .78, metal, col)
        tubes('Ear tip ' + tag, [end_track[60:]], 1.32, tip, col)

        pad_c = coords(s * 9.5, 1584.5, -5.8)
        ellipsoid('Silicone pad ' + tag, pad_c, [1.25, 4.5, 2.2], pad_mat, col, 22, 14)
        arm = path([coords(s * 8.8, 1590.5, -.5), coords(s * 10.2, 1587.5, -3.5), pad_c], 14)
        tubes('Pad arm ' + tag, [arm], .40, metal, col)

    bridge = np.array([coords(t * 8.6, 1594.0 + 2.4 * (1 - t * t), 0.9 * (1 - t * t)) for t in np.linspace(-1, 1, 40)])
    tubes('Bridge · silver', [bridge], .76, metal, col)


def build(d):
    frame()
    col = '03  睫毛与眉毛'
    lashmat = hair_material('睫毛 / 乌黑', .965, .10, .44)
    browmat = hair_material('眉毛 / 自然黑棕', .935, .14, .44)
    v = d['v']
    t = d['tags']
    q = d['q']
    ed = np.intersect1d(q[t == 0], q[t == 7])
    rng = np.random.default_rng(6123)

    for s in [-1, 1]:
        points = v[ed[(v[ed, 0] - 5.) * s > 0]]
        center = points.mean(0)
        for upper in [True, False]:
            take = points[(points[:, 1] > center[1]) == upper]
            take = take[np.argsort(take[:, 0] * s)]
            u = np.linspace(0, 1, 14)[None, :]
            count = 95 if upper else 52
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

        count = 620
        t0 = rng.uniform(.01, .98, count)
        x = 5.0 + s * (11.8 + 43.0 * t0)
        y = 1611.0 + 4.2 * np.sin(t0 * 2.45) - 2.2 * t0 ** 5 + rng.normal(0, 1.80, count)
        face = np.unique(q[t == 0])
        fp = v[face]
        fp = fp[(fp[:, 2] > 60) & (fp[:, 1] > 1596) & (fp[:, 1] < 1646)]

        def surf(xx, yy):
            d2 = np.square(xx[..., None] - fp[:, 0]) + np.square(yy[..., None] - fp[:, 1])
            w = np.exp(-d2 / 24.)
            return (w @ fp[:, 2]) / (1e-7 + w.sum(-1))

        u = np.linspace(0, 1, 8)[None, :]
        x = x[:, None] + s * u * rng.uniform(3.2, 5.6, (count, 1)) * (.48 + .46 * t0[:, None])
        y = y[:, None] + u * rng.uniform(2.0, 3.5, (count, 1)) * (1. - t0[:, None] * 1.25) - .75 * u ** 2
        z = surf(x, y) + .82 + .28 * np.sin(u * pi)
        curve = np.stack([x, y, z], -1)
        curves('眉弓 · 单根毛发', curve, rng.uniform(.032, .056, (count, 1)) * (1 - .90 * u), browmat, col)
