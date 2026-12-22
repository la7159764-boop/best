"""Deep navy tailored slim-fit women's blazer (notched lapels, flap pockets, chest welt pocket, structured shoulders)
layered over an ivory-white matte silk crew-neck blouse for Teacher Lin (07 · 林老师)."""
from surface import *
from numpy import sin, cos, pi


def bell(x, s):
    return np.exp(-(x / s) ** 2)


def smooth(t):
    h = np.clip(t, 0, 1)
    return h * h * (3 - 2 * h)


def sp(x, k):
    return np.sign(x) * np.abs(x) ** k


def xyz(*a):
    return np.stack(np.broadcast_arrays(*a), -1)


def spline(knots, x):
    a = np.array(knots, float)
    t = np.clip(x, a[0, 0], a[-1, 0])
    ix = np.searchsorted(a[:, 0], t, side='right').clip(1, len(a) - 1)
    h = a[ix, 0] - a[ix - 1, 0]
    u = ((t - a[ix - 1, 0]) / h)[..., None]
    slope = np.gradient(a[:, 1:], a[:, 0], axis=0)
    b = (1 - 3 * u * u + 2 * u ** 3) * a[ix - 1, 1:] + (3 * u * u - 2 * u ** 3) * a[ix, 1:]
    b += ((u ** 3 - 2 * u * u + u) * slope[ix - 1] + (u ** 3 - u * u) * slope[ix]) * h[..., None]
    return np.moveaxis(b, -1, 0)


def wave(g, vec, scale, x, y, axis='X', dist=0.0):
    w = g.node('TexWave', x, y)
    w.wave_type = 'BANDS'
    w.bands_direction = axis
    g.link(vec, w, 0)
    w.inputs['Scale'].default_value = scale
    w.inputs['Distortion'].default_value = dist
    return w.outputs[0]


def grid_normals(V):
    du = np.gradient(V, axis=1)
    dv = np.gradient(V, axis=0)
    n = np.cross(dv, du)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    center = V.mean(axis=1, keepdims=True)
    if np.sum(n * (V - center), axis=-1).mean() < 0:
        n = -n
    return n


def worsted_navy_mat(name='深藏蓝精纺西装羊毛'):
    """Refined deep navy worsted suiting wool (#1B273A) with subtle matte diagonal weave & crisp AO fold shadows."""
    g = Graph(name)
    uv = g.node('UVMap', -1440, 440)
    uv.uv_map = 'Cut'
    obj = g.node('TexCoord', -1440, -180).outputs['Object']

    rot = g.node('VectorRotate', -1160, 460)
    rot.rotation_type = 'AXIS_ANGLE'
    g.link(uv.outputs[0], rot, 0)
    rot.inputs['Axis'].default_value = (0., 0., 1.)
    rot.inputs['Angle'].default_value = .78
    twill = wave(g, rot.outputs[0], 780., -860, 460, 'X', dist=0.10)
    mottle = g.noise(obj, 22., -960, 180, 3.6)
    fuzz = g.noise(obj, 2600., -960, -280, 4.2)

    ao = g.node('AmbientOcclusion', -700, 920)
    ao.samples = 12
    ao.inputs['Distance'].default_value = .038
    ao_fac = g.ramp(ao.outputs['AO'], [(.15, (.40, .43, .50, 1)), (.86, (1., 1., 1., 1))], -420, 920)

    c_tw = g.ramp(twill, [(.18, lin([.078, .112, .178])), (.84, lin([.118, .165, .248]))], -620, 560)
    c_m = g.ramp(mottle, [(.15, (.88, .89, .92, 1)), (.85, (1.12, 1.12, 1.10, 1))], -620, 260)
    c1 = g.mix(c_tw, c_m, .38, -260, 480, 'MULTIPLY')
    color = g.mix(c1, ao_fac, .86, 120, 560, 'MULTIPLY')

    b1 = g.bump(twill, .00028, .62, -120, -340)
    h = g.bump(fuzz, .00016, .36, 200, -240, b1)
    bs = g.bs(color, .62, spec=.34, coat=0.0, sheen=.58, bump=h)
    bs.inputs['Sheen Roughness'].default_value = .44
    bs.inputs['Sheen Tint'].default_value = (.76, .82, .94, 1.)
    g.mat.diffuse_color = lin([.10, .14, .21])
    return g.mat


def ivory_silk_mat(name='象牙白真丝圆领上衣'):
    """Lustrous ivory-white matte crepe-de-chine silk (#F1EDE4) with soft pearlescent drape sheen."""
    g = Graph(name)
    uv = g.node('UVMap', -1440, 440)
    uv.uv_map = 'Cut'
    obj = g.node('TexCoord', -1440, -180).outputs['Object']

    fine = g.noise(obj, 1800., -960, -180, 4.0)
    crepe = g.noise(obj, 260., -960, 140, 3.8)
    ao = g.node('AmbientOcclusion', -700, 920)
    ao.samples = 12
    ao.inputs['Distance'].default_value = .030
    ao_fac = g.ramp(ao.outputs['AO'], [(.15, (.66, .64, .61, 1)), (.86, (1., 1., 1., 1))], -420, 920)

    c0 = g.ramp(crepe, [(.15, lin([.905, .886, .845])), (.85, lin([.968, .954, .922]))], -520, 420)
    color = g.mix(c0, ao_fac, .78, 120, 520, 'MULTIPLY')

    h = g.bump(fine, .00010, .28, 180, -220)
    bs = g.bs(color, .36, spec=.46, coat=.06, sheen=.68, bump=h)
    bs.inputs['Sheen Roughness'].default_value = .32
    bs.inputs['Sheen Tint'].default_value = (1.0, .98, .94, 1.)
    g.mat.diffuse_color = lin([.93, .91, .88])
    return g.mat


def panel(name, V, mat, sub=1, col='05  深藏蓝修身西装外套', thickness=1.55, across=False, flip=False, uv=None, ring=False):
    uv_full = uv
    if ring:
        V_use = V[:, :-1]
        h, w = V_use.shape[:2]
        ob = mesh(name, V_use, grid(h, w, True, flip), mat, col, sub)
        if uv_full is None:
            ux = np.cumsum(np.linalg.norm(np.diff(V, axis=1, prepend=V[:, :1]), axis=2), axis=1)
            uy = np.cumsum(np.linalg.norm(np.diff(V, axis=0, prepend=V[:1]), axis=2), axis=0)
            ux = ux / np.maximum(ux[:, -1:], 1e-4) * np.median(ux[:, -1])
            uv_full = xyz(uy, ux) if across else xyz(ux, uy)
        ii, jj = np.meshgrid(np.arange(h - 1), np.arange(w), indexing='ij')
        c = np.stack([
            uv_full[ii, jj],
            uv_full[ii, jj + 1],
            uv_full[ii + 1, jj + 1],
            uv_full[ii + 1, jj],
        ], axis=2)
        if flip:
            c = c[:, :, ::-1, :]
        u_lay = ob.data.uv_layers.new(name='Cut', do_init=False)
        u_lay.data.foreach_set('uv', (c.reshape(-1, 2) * .001).astype('f4').ravel())
    else:
        h, w = V.shape[:2]
        ob = mesh(name, V, grid(h, w, False, flip), mat, col, sub)
        if uv_full is None:
            ux = np.cumsum(np.linalg.norm(np.diff(V, axis=1, prepend=V[:, :1]), axis=2), axis=1)
            uy = np.cumsum(np.linalg.norm(np.diff(V, axis=0, prepend=V[:1]), axis=2), axis=0)
            ux = ux / np.maximum(ux[:, -1:], 1e-4) * np.median(ux[:, -1])
            uv_full = xyz(uy, ux) if across else xyz(ux, uy)
        uvmap(ob.data, 'Cut', uv_full.reshape(-1, 2) * .001)
    if thickness:
        mod = ob.modifiers.new('缝边厚度', 'SOLIDIFY')
        mod.thickness = thickness * .001
        mod.offset = -.42
        mod.use_rim = True
    return ob


def running(name, chain, mat, r=.17, pitch=3.0, col='06  西装驳领与袋盖'):
    lines = []
    for v in chain:
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
        if length[-1] <= pitch:
            continue
        s = np.arange(0, length[-1] - pitch, pitch)[:, None] + np.linspace(.0, .78 * pitch, 4)[None, :]
        pts = xyz(*[np.interp(s, length, v[:, j]) for j in range(3)])
        lines.extend(pts)
    if lines:
        return tubes(name, lines, r, mat, col)


class ExecutiveBlazerEnsemble:
    def __init__(self):
        self.wool = worsted_navy_mat('深藏蓝精纺西装羊毛')
        self.silk = ivory_silk_mat('象牙白真丝圆领上衣')
        self.yarn = material('西装珠边压线 · 深藏蓝', [.15, .20, .30], .68, sheen=.35)
        self.btn = material('西装袖扣 · 深海蓝贝壳', [.10, .14, .22], .22, coat=.28, spec=.52)

        self.sim = dict(np.load(W / 'cloth_sim_result.npz'))
        self.blouse_V = self.sim['blouse_V']
        self.blazer_V = self.sim['blazer_V']
        self.blazer_N = grid_normals(self.blazer_V)

    def silk_blouse(self):
        V = self.blouse_V
        col = '05  象牙白真丝内搭'
        half = V.shape[1] // 2
        V_roll = np.roll(V[:, :-1], half, axis=1)
        V_closed = np.concatenate([V_roll, V_roll[:, :1]], axis=1)
        y_roll = np.roll(self.sim['blouse_y'][:, :-1], half, axis=1)
        y_closed = np.concatenate([y_roll, y_roll[:, :1]], axis=1)
        uv_b = xyz(np.broadcast_to(np.linspace(0., 860., V_closed.shape[1])[None, :], V_closed.shape[:2]), y_closed)
        panel('象牙白真丝圆领衣身', V_closed, self.silk, 2, col, thickness=0.95, uv=uv_b, ring=True)
        # Delicate bound silk crew neckline binding
        top = V[-1]
        _, ub = np.meshgrid(np.linspace(0., 1., len(top)), np.linspace(0., 1., 8))
        Vb = top[None, :, :] + np.array([0., 6.0, 0.]) * ub[:, :, None]
        Vb_roll = np.roll(Vb[:, :-1], half, axis=1)
        panel('真丝领口细滚边', np.concatenate([Vb_roll, Vb_roll[:, :1]], axis=1), self.silk, 2, col, thickness=1.4, ring=True)

    def navy_blazer(self):
        V = self.blazer_V
        N = self.blazer_N
        t_eff = self.sim['blazer_t']
        y_rest = self.sim['blazer_y']
        col = '05  深藏蓝修身西装外套'
        uv = xyz(t_eff * 175., y_rest)
        panel('深藏蓝修身西装衣身', V, self.wool, 2, col, thickness=2.1, uv=uv, ring=False)

        # Tailored stand-and-fold blazer back neck collar connecting smoothly into notched lapels!
        top_ring = V[-1]
        t_top = t_eff[-1]
        _, uc = np.meshgrid(np.linspace(0., 1., len(top_ring)), np.linspace(0., 1., 16))
        back_w = smooth((-cos(t_top) + 0.55) / 0.85)[None, :]
        rise = (24.0 * sin(uc * pi * 0.52) - 24.0 * smooth((uc - 0.42) / 0.58)) * (0.45 + 0.55 * back_w)
        out_r = 1.0 + 0.22 * smooth((uc - 0.34) / 0.66) * (0.55 + 0.45 * back_w)
        Vc = np.empty((16, len(top_ring), 3), float)
        Vc[..., 0] = 5.0 + (top_ring[None, :, 0] - 5.0) * out_r
        Vc[..., 1] = top_ring[None, :, 1] + rise
        Vc[..., 2] = top_ring[None, :, 2] * out_r
        panel('西装后领座与翻领', Vc, self.wool, 2, '06  西装驳领与袋盖', thickness=2.2)

        # Sculpted flat-lying tailored NOTCHED LAPELS (平驳领) on both front edges from collar down to waist (rows 55..167)!
        for edge_idx, side_lbl, sgn in [(0, '右', 1.0), (-1, '左', -1.0)]:
            r_lo, r_hi = 56, V.shape[0] - 1
            e_pts = V[r_lo:r_hi + 1, edge_idx]
            e_nrm = N[r_lo:r_hi + 1, edge_idx]
            hl = len(e_pts)
            ul, vl = np.meshgrid(np.linspace(0., 1., 14), np.linspace(0., 1., hl))
            # Classic notched lapel width profile: tapers to 0 at waist button (vl=0), widens cleanly to 54mm at lapel peak (vl=0.72),
            # notches sharply inward at vl=0.82, then joins the upper collar at vl=1.0!
            w_lap = (54.0 * smooth(vl / 0.72) * (1.0 - 0.38 * smooth((vl - 0.76) / 0.08)) +
                     18.0 * smooth((vl - 0.84) / 0.14))
            # Project lapel smoothly outward along local chest tangent (+sgn*X) + slightly forward (+Z)
            Vl = e_pts[:, None, :] + e_nrm[:, None, :] * (2.2 + 2.0 * sin(ul * pi))[..., None]
            Vl[..., 0] += sgn * w_lap * ul
            Vl[..., 2] -= 12.0 * (ul ** 1.4) * (w_lap / 54.0)
            panel(f'西装平驳领 · {side_lbl}', Vl, self.wool, 2, '06  西装驳领与袋盖', thickness=2.2, flip=sgn < 0)
            running(f'驳领珠边压线 · {side_lbl}', [Vl[:, -2] + np.array([0., 0., 0.8])], self.yarn, .16, 2.6)

        # Two structured horizontal lower flap pockets (西装盖袋) at y ~ 935..985
        for side_lbl, c_lo, c_hi in [('右', 12, 30), ('左', V.shape[1] - 31, V.shape[1] - 13)]:
            r_lo, r_hi = 26, 40
            Vf = V[r_lo:r_hi + 1, c_lo:c_hi + 1].copy()
            Nf = N[r_lo:r_hi + 1, c_lo:c_hi + 1].copy()
            hf, wf = Vf.shape[:2]
            uf, vf = np.meshgrid(np.linspace(0., 1., wf), np.linspace(0., 1., hf))
            lift = (2.0 + 4.5 * smooth((1. - vf) / 0.55)) * smooth(uf / 0.10) * smooth((1. - uf) / 0.10)
            Vf += Nf * lift[..., None]
            panel(f'西装盖袋 · {side_lbl}', Vf, self.wool, 2, '06  西装驳领与袋盖', thickness=1.9)
            running(f'盖袋压线 · {side_lbl}', [Vf[1] + Nf[1] * 1.0], self.yarn, .16, 2.6)

        # Crisp slanted welt breast pocket on viewer-right chest (left chest anatomically!)
        r_bp, c_lo, c_hi = 112, 16, 28
        Vp = V[r_bp:r_bp + 5, c_lo:c_hi + 1].copy()
        Np = N[r_bp:r_bp + 5, c_lo:c_hi + 1].copy()
        Vp += Np * 2.4
        panel('西装胸口嵌线袋', Vp, self.wool, 1, '06  西装驳领与袋盖', thickness=1.5)

    def sleeves(self):
        col = '05  深藏蓝修身西装外套'
        for side in (-1, 1):
            V = self.sim['sleeve_L' if side > 0 else 'sleeve_R'].copy()
            V[:, -1] = V[:, 0]
            panel('西装袖管 · ' + ('左' if side > 0 else '右'), V, self.wool, 2, col, thickness=1.85, ring=True)
            # Three classic tailored kissing cuff buttons along outer wrist seam
            ring = V[8]
            cx, cy, cz = float(ring[:, 0].mean()), float(ring[:, 1].mean()), float(ring[:, 2].mean())
            for k in range(3):
                ellipsoid(f'西装袖扣 · {"左" if side > 0 else "右"}{k+1}',
                          np.array([cx + side * 34.0, cy + k * 14.0, cz - 14.0]),
                          [2.0, 4.8, 4.8], self.btn, '06  西装驳领与袋盖', 16, 10)


def build():
    ens = ExecutiveBlazerEnsemble()
    ens.silk_blouse()
    ens.navy_blazer()
    ens.sleeves()
