"""Sleek geometric polygonal champagne-gold wire-frame glasses + natural graceful female eyelashes & brows for Teacher Lin (07 · 林老师)."""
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
    col = '02  眼镜 · 浅金几何细框'
    metal = material('镜框 / 哑光浅香槟金', [.76, .66, .52], r=.20, spec=.68, metal=.95, coat=.14)
    lens = corneal_surface()
    lens.name = '镜片 / 防蓝光镀膜'
    gloss = next(n for n in lens.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfAnisotropic')
    gloss.inputs[0].default_value = (.16, .22, .26, 1)
    gloss.inputs['Roughness'].default_value = .042
    pad_mat = material('硅胶鼻托 / 透明哑光', [.92, .91, .89], r=.18, spec=.42)
    next(n for n in pad_mat.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled').inputs['Transmission Weight'].default_value = .78
    tip = material('耳套 / 暖棕玳瑁', [.28, .20, .15], r=.24, coat=.22)

    # Eye height = 1518 mm, interpupillary ~62.5 mm, geometric soft-hexagonal gold wire rim matching T01_positioning.png!
    def coords(x, y, z):
        x = x + 5.0
        return np.stack([x, y, 132.0 - .00265 * (x - 5.0) ** 2 + .05 * (x - 5.0) - .045 * (1513. - y) + z], -1)

    for s in [-1, 1]:
        tag = 'R' if s == 1 else 'L'

        def contour(a):
            # Chic geometric soft-hexagonal crown-panto rim (subtle beveled top corners, softly rounded bottom)
            hex_mod = 1.0 + 0.042 * cos(6 * a - 0.35)
            x = 33.4 + 26.2 * sp(cos(a), .76) * hex_mod + .8 * sin(a)
            y = 1512.5 + 21.6 * sp(sin(a), .78) * hex_mod + 1.0 * cos(a) + .45 * sin(2 * a)
            return x * s, y

        t, theta = np.meshgrid(np.arange(160) * 2 * pi / 160, np.arange(16) * 2 * pi / 16, indexing='ij')
        x, y = contour(t)
        w = 0.80 + .16 * np.exp(-((t - .34) / .20) ** 2)
        rho = cos(theta) * w
        z = sin(theta) * 1.08
        P = coords(x + rho * cos(t) * s, y + rho * sin(t), z)
        P = np.concatenate([P, P[:1]], 0)
        mesh('WireRim ' + tag, P, grid(len(P), 16, True, flip=s < 0), metal, col, 1)

        t, alpha = np.meshgrid(np.arange(128) * 2 * pi / 128, np.linspace(.0002, 1., 20))
        a, c = contour(t)
        X = s * 33.4 + alpha * (a - s * 33.4)
        Y = 1512.5 + alpha * (c - 1512.5)
        Z = 1.05 * (1 - alpha * alpha)
        glass = mesh('Lens · AR ' + tag, coords(X, Y, Z), grid(len(X), 128, True, flip=s > 0), lens, col, 1)
        glass.visible_shadow = False

        end_track = path([
            coords(s * 59.6, 1519.2, 0.0),
            coords(s * 65.5, 1519.8, -1.8),
            [5.0 + s * 71.0, 1518.8, 108.],
            [5.0 + s * 75.5, 1517.8, 82.],
            [5.0 + s * 79.0, 1514.5, 42.],
            [5.0 + s * 81.5, 1510.2, 20.],
            [5.0 + s * 81.2, 1498.5, 1.],
            [5.0 + s * 79.2, 1482.0, -10.],
        ], 86)
        tubes('Temple · gold ' + tag, [end_track[:64]], .74, metal, col)
        tubes('Ear tip ' + tag, [end_track[60:]], 1.28, tip, col)

        pad_c = coords(s * 9.2, 1510.0, -5.6)
        ellipsoid('Silicone pad ' + tag, pad_c, [1.20, 4.4, 2.2], pad_mat, col, 22, 14)
        arm = path([coords(s * 8.6, 1515.5, -.5), coords(s * 10.0, 1512.8, -3.4), pad_c], 14)
        tubes('Pad arm ' + tag, [arm], .38, metal, col)

    bridge = np.array([coords(t * 8.4, 1519.2 + 2.5 * (1 - t * t), 0.9 * (1 - t * t)) for t in np.linspace(-1, 1, 40)])
    tubes('Bridge · gold', [bridge], .72, metal, col)


def build(d):
    frame()
    col = '03  睫毛与眉毛'
    lashmat = hair_material('睫毛 / 深棕黑', .955, .10, .44)
    browmat = hair_material('眉毛 / 温润棕黑', .885, .16, .42)
    v = d['v']
    t = d['tags']
    q = d['q']
    ed = np.intersect1d(q[t == 0], q[t == 7])
    rng = np.random.default_rng(7013)

    for s in [-1, 1]:
        points = v[ed[(v[ed, 0] - 5.) * s > 0]]
        center = points.mean(0)
        for upper in [True, False]:
            take = points[(points[:, 1] > center[1]) == upper]
            take = take[np.argsort(take[:, 0] * s)]
            u = np.linspace(0, 1, 14)[None, :]
            count = 104 if upper else 54
            dist = np.linspace(.05, .97, count) + rng.normal(0, .004, count)
            arc = np.linalg.norm(np.diff(take, axis=0), axis=1).cumsum()
            arc = np.r_[0, arc / arc[-1]]
            P = np.column_stack([np.interp(dist, arc, take[:, k]) for k in range(3)])
            P[:, 2] += .55
            P[:, 1] += .16 if upper else -.10
            length = rng.uniform(.72, 1.02, count) * np.maximum(np.sin(dist * 2.55), 0.) ** .58 * (6.2 if upper else 3.0)
            length = length[:, None]
            dx = (dist[:, None] - .20 + .10 * rng.normal(size=(count, 1))) * s * length * u * .52
            dy = length * (u ** 1.65 * .84 - .05 * u) if upper else -.50 * u * length
            dz = length * (1.14 * u - .38 * u ** 2)
            paths = P[:, None, :] + np.stack([dx, dy, dz], -1)
            radii = rng.uniform(.036, .060, (count, 1)) * (1. - .95 * u ** 1.12)
            curves('顶睫毛' if upper else '下睫毛', paths, radii, lashmat, col)

        # Refined graceful arched female eyebrows matching T01_positioning.png (eye at y=1518 -> brow ~1536..1542)
        count = 540
        t0 = rng.uniform(.01, .98, count)
        x = 5.0 + s * (11.5 + 41.0 * t0)
        y = 1535.5 + 5.2 * np.sin(t0 * 2.55) - 2.4 * t0 ** 5 + rng.normal(0, 1.35, count)
        face = np.unique(q[t == 0])
        fp = v[face]
        fp = fp[(fp[:, 2] > 60) & (fp[:, 1] > 1522) & (fp[:, 1] < 1572)]

        def surf(xx, yy):
            d2 = np.square(xx[..., None] - fp[:, 0]) + np.square(yy[..., None] - fp[:, 1])
            w = np.exp(-d2 / 24.)
            return (w @ fp[:, 2]) / (1e-7 + w.sum(-1))

        u = np.linspace(0, 1, 8)[None, :]
        x = x[:, None] + s * u * rng.uniform(3.0, 5.2, (count, 1)) * (.48 + .46 * t0[:, None])
        y = y[:, None] + u * rng.uniform(1.6, 3.0, (count, 1)) * (1. - t0[:, None] * 1.25) - .75 * u ** 2
        z = surf(x, y) + .80 + .25 * np.sin(u * pi)
        curve = np.stack([x, y, z], -1)
        curves('眉弓 · 单根毛发', curve, rng.uniform(.026, .048, (count, 1)) * (1 - .90 * u), browmat, col)
