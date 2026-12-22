"""Sleek thin gunmetal-titanium round wire-frame glasses + natural masculine eyelashes & brows for Lin (01 · 林同学)."""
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
    col = '02  眼镜 · 钛金属细圆框'
    metal = material('镜框 / 枪灰拉丝钛金属', [.24, .25, .26], r=.22, spec=.64, metal=.95, coat=.14)
    lens = corneal_surface()
    lens.name = '镜片 / 防蓝光镀膜'
    gloss = next(n for n in lens.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfAnisotropic')
    gloss.inputs[0].default_value = (.16, .22, .26, 1)
    gloss.inputs['Roughness'].default_value = .042
    pad_mat = material('硅胶鼻托 / 透明哑光', [.92, .91, .89], r=.18, spec=.42)
    next(n for n in pad_mat.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled').inputs['Transmission Weight'].default_value = .78
    tip = material('耳套 / 枪黑醋酸', [.14, .14, .15], r=.26, coat=.22)

    # Eye height = 1614 mm, interpupillary ~66.0 mm, lens center at y = 1609 mm, z ~ 138 mm
    def coords(x, y, z):
        x = x + 5.2
        return np.stack([x, y, 138.8 - .00265 * (x - 5.2) ** 2 + .06 * (x - 5.2) - .045 * (1609. - y) + z], -1)

    for s in [-1, 1]:
        tag = 'R' if s == 1 else 'L'

        def contour(a):
            x = 34.5 + 26.2 * sp(cos(a), .88) + .9 * sin(a)
            y = 1608.5 + 21.8 * sp(sin(a), .90) + 1.1 * cos(a) + .35 * sin(2 * a)
            return x * s, y

        # Ultra-sleek 1.05mm thin round gunmetal titanium wire rim
        t, theta = np.meshgrid(np.arange(160) * 2 * pi / 160, np.arange(16) * 2 * pi / 16, indexing='ij')
        x, y = contour(t)
        w = 0.88 + .18 * np.exp(-((t - .34) / .20) ** 2)
        rho = cos(theta) * w
        z = sin(theta) * 1.15
        P = coords(x + rho * cos(t) * s, y + rho * sin(t), z)
        P = np.concatenate([P, P[:1]], 0)
        mesh('WireRim ' + tag, P, grid(len(P), 16, True, flip=s < 0), metal, col, 1)

        # Anti-reflective curved optical lens
        t, alpha = np.meshgrid(np.arange(128) * 2 * pi / 128, np.linspace(.0002, 1., 20))
        a, c = contour(t)
        X = s * 34.5 + alpha * (a - s * 34.5)
        Y = 1608.5 + alpha * (c - 1608.5)
        Z = 1.05 * (1 - alpha * alpha)
        glass = mesh('Lens · AR ' + tag, coords(X, Y, Z), grid(len(X), 128, True, flip=s > 0), lens, col, 1)
        glass.visible_shadow = False

        # Slender metallic endpiece hinge + titanium wire temple curving cleanly over Lin's ear
        end_track = path([
            coords(s * 60.4, 1614.2, 0.0),
            coords(s * 67.2, 1615.0, -1.8),
            [5.2 + s * 73.5, 1614.5, 114.],
            [5.2 + s * 78.2, 1613.5, 86.],
            [5.2 + s * 82.0, 1610.0, 44.],
            [5.2 + s * 84.8, 1606.0, 22.],
            [5.2 + s * 84.5, 1594.0, 1.],
            [5.2 + s * 82.5, 1577.0, -10.],
        ], 86)
        tubes('Temple · titanium ' + tag, [end_track[:64]], .82, metal, col)
        tubes('Ear tip ' + tag, [end_track[60:]], 1.38, tip, col)

        # Delicate titanium nose-pad arm + clear silicone oval nose pad
        pad_c = coords(s * 9.8, 1605.5, -5.8)
        ellipsoid('Silicone pad ' + tag, pad_c, [1.25, 4.6, 2.3], pad_mat, col, 22, 14)
        arm = path([coords(s * 9.2, 1611.2, -.5), coords(s * 10.6, 1608.2, -3.5), pad_c], 14)
        tubes('Pad arm ' + tag, [arm], .42, metal, col)

    # Classic slender arched titanium nose bridge
    bridge = np.array([coords(t * 9.0, 1614.8 + 2.6 * (1 - t * t), 0.9 * (1 - t * t)) for t in np.linspace(-1, 1, 40)])
    tubes('Bridge · titanium', [bridge], .78, metal, col)


def build(d):
    frame()
    col = '03  睫毛与眉毛'
    lashmat = hair_material('睫毛 / 乌黑', .965, .10, .44)
    browmat = hair_material('眉毛 / 浓黑棕', .935, .14, .44)
    v = d['v']
    t = d['tags']
    q = d['q']
    ed = np.intersect1d(q[t == 0], q[t == 7])
    rng = np.random.default_rng(5123)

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

        # Full natural masculine eyebrows aligned cleanly over Lin's brows (y ~ 1633..1639)
        count = 640
        t0 = rng.uniform(.01, .98, count)
        x = 5.2 + s * (12.0 + 44.0 * t0)
        y = 1633.5 + 4.4 * np.sin(t0 * 2.45) - 2.4 * t0 ** 5 + rng.normal(0, 1.85, count)
        face = np.unique(q[t == 0])
        fp = v[face]
        fp = fp[(fp[:, 2] > 60) & (fp[:, 1] > 1618) & (fp[:, 1] < 1668)]

        def surf(xx, yy):
            d2 = np.square(xx[..., None] - fp[:, 0]) + np.square(yy[..., None] - fp[:, 1])
            w = np.exp(-d2 / 24.)
            return (w @ fp[:, 2]) / (1e-7 + w.sum(-1))

        u = np.linspace(0, 1, 8)[None, :]
        x = x[:, None] + s * u * rng.uniform(3.2, 5.8, (count, 1)) * (.48 + .46 * t0[:, None])
        y = y[:, None] + u * rng.uniform(2.0, 3.6, (count, 1)) * (1. - t0[:, None] * 1.25) - .75 * u ** 2
        z = surf(x, y) + .82 + .28 * np.sin(u * pi)
        curve = np.stack([x, y, z], -1)
        curves('眉弓 · 单根毛发', curve, rng.uniform(.032, .058, (count, 1)) * (1 - .90 * u), browmat, col)
