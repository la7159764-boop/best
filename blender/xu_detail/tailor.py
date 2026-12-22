"""Slate-blue V-neck ribbed knit sweater vest (#53677E) layered over crisp white Oxford long-sleeve
button-down shirt (pointed collar, collar buttons, placket, buttoned barrel cuffs) for Xu (06 · 许同学)."""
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


import sys
from pathlib import Path
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_rig import upper_garment_material


def knit_vest_mat(name, base, ribbed=False):
    """Medium-coarse melange slate-blue wool-cotton sweater knit (#4E647B) + 2x2 ribbed border."""
    return upper_garment_material(Graph, lin, wave, 'rib_2x2' if ribbed else 'melange_knit_vest', name, base)


def oxford_white_mat(name='白色牛津纺长袖衬衫'):
    """Crisp matte white pure-cotton Oxford basketweave shirting (#F2F4F6)."""
    return upper_garment_material(Graph, lin, wave, 'oxford_white', name, [.942, .948, .955])


def panel(name, V, mat, sub=1, col='05  灰蓝V领针织马甲与白衬衫', thickness=1.45, across=False, flip=False, uv=None, ring=False):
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


def running(name, chain, mat, r=.18, pitch=3.0, col='06  马甲罗纹与衬衫细节'):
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


class VestOxfordEnsemble:
    def __init__(self):
        # Rich slate-blue melange knit sweater vest matching xu_03/05/11 (#455B74) & crisp matte white Oxford shirt
        self.vest = knit_vest_mat('深灰蓝针织马甲 · 精纺棉毛', [.212, .288, .380], ribbed=False)
        self.vest_rib = knit_vest_mat('马甲罗纹边 · 深灰蓝', [.195, .268, .358], ribbed=True)
        self.oxford = oxford_white_mat('白色牛津纺长袖衬衫')
        self.btn_w = material('牛津衬衫纽扣 · 珠光白', [.94, .94, .93], .22, coat=.26, spec=.52)
        self.yarn_w = material('白衬衫细压线', [.92, .93, .94], .68, sheen=.35)

        self.sim = dict(np.load(W / 'cloth_sim_result.npz'))
        self.vest_V = self.sim['vest_V']
        self.vest_N = grid_normals(self.vest_V)

    def inner_oxford_upper(self):
        """Full seamless white Oxford button-down shirt upper body & shoulder yoke pre-sampled from Xu's
        53k-quad lean-muscle body (sits 100% OUTSIDE skin & 100% INSIDE the sleeveless sweater vest ->
        ZERO skin/dark gap at shoulders, armholes, or V-neck!), with relaxed UNBUTTONED open V-collar!"""
        col = '05  灰蓝V领针织马甲与白衬衫'
        V_sh = self.sim['oxford_V']
        y = self.sim['oxford_y']
        half_s = V_sh.shape[1] // 2
        V_sr = np.roll(V_sh[:, :-1], half_s, axis=1)
        V_sc = np.concatenate([V_sr, V_sr[:, :1]], axis=1)
        y_sr = np.roll(y[:, :-1], half_s, axis=1)
        y_sc = np.concatenate([y_sr, y_sr[:, :1]], axis=1)
        uv_sh = xyz(np.broadcast_to(np.linspace(0., 960., V_sc.shape[1])[None, :], V_sc.shape[:2]), y_sc)
        panel('白色牛津纺内衬衣身', V_sc, self.oxford, 2, col, thickness=1.1, uv=uv_sh, ring=True)

        # 2. Crisp center-front shirt placket & 2 visible pearl buttons seated flush on V_sh[:, 0]!
        y_col0 = V_sh[:, 0, 1]
        z_col0 = V_sh[:, 0, 2]
        pu, pv = np.meshgrid(np.linspace(-1., 1., 11), np.linspace(0., 1., 26))
        py = 1272.0 + pv * 130.0
        px = 5.0 + pu * 13.0
        pz_base = np.interp(py, y_col0, z_col0)
        pz = pz_base + 2.4 + 0.7 * (1. - pu * pu)
        panel('白衬衫前门襟', xyz(px, py, pz), self.oxford, 2, col, thickness=1.1)
        for by in (1374.0, 1326.0):
            bz = float(np.interp(by, y_col0, z_col0)) + 4.4
            ellipsoid(f'衬衫前门襟扣 · {int(by)}', np.array([5.0, by, bz]), [4.4, 4.4, 1.6], self.btn_w, col, 22, 12)

        # 3. Soft, snug folded white Oxford button-down collar strictly matching xu_03, xu_05, xu_11
        # (hugs neck cleanly, folds flat down onto chest with collar points tucked neatly inside the blue V-neck!)
        top_o = V_sh[-1]
        t_o = np.linspace(0., 2. * pi, top_o.shape[0])
        bs_o = np.minimum(t_o, 2. * pi - t_o) > 0.34
        cx_o = float(0.5 * (top_o[bs_o, 0].min() + top_o[bs_o, 0].max()))
        cz_o = float(0.5 * (top_o[bs_o, 2].min() + top_o[bs_o, 2].max()))
        rx_o = float(0.5 * (top_o[bs_o, 0].max() - top_o[bs_o, 0].min()))
        rz_o = float(0.5 * (top_o[bs_o, 2].max() - top_o[bs_o, 2].min()))

        tc, uc = np.meshgrid(np.linspace(0.32, 2. * pi - 0.32, 112), np.linspace(0., 1., 18))
        edge_d = np.minimum(tc - 0.32, (2 * pi - 0.32) - tc)
        tip_boost = 1.0 + 0.55 * np.exp(-(edge_d / 0.36) ** 2)
        front_wc = smooth((cos(tc) + 0.18) / 0.70)
        stand_h = (22.0 + 2.0 * front_wc) * sin(np.clip(uc / 0.40, 0.0, 1.0) * pi * 0.50)
        fold_drop = (30.0 + 18.0 * front_wc) * smooth((uc - 0.36) / 0.64) * tip_boost
        fold_out = (7.5 + 10.5 * front_wc) * smooth((uc - 0.32) / 0.68) * (0.88 + 0.18 * tip_boost)
        y_base = 1456.0 - 22.0 * (np.maximum(0.0, cos(tc)) ** 1.45) - 6.0 * np.abs(sin(tc)) ** 2
        yc = y_base + stand_h - fold_drop
        rx = (rx_o - 2.0) + fold_out * (0.90 + 0.15 * np.abs(sin(tc)))
        rz_fc = (rz_o - 1.5) + fold_out * 1.05
        rz_bc = (rz_o - 2.2) + fold_out * 0.40
        rzc = np.where(cos(tc) >= 0, rz_fc, rz_bc)
        xc = cx_o + rx * sin(tc)
        zc = cz_o + rzc * sp(cos(tc), .88)
        V_col_ox = xyz(xc, yc, zc)
        panel('白色牛津纺扣领', V_col_ox, self.oxford, 2, col, thickness=1.55)
        for sgn, ci in [(1, 3), (-1, -4)]:
            p_tip = V_col_ox[-3, ci] + np.array([0.0, 3.5, 2.5])
            ellipsoid(f'牛津领尖小扣 · {sgn}', p_tip, [2.8, 2.8, 1.1], self.btn_w, col, 18, 10)

    def sweater_vest(self):
        V = self.vest_V
        N = self.vest_N
        t_eff = self.sim['vest_t']
        y_rest = self.sim['vest_y']
        col = '05  灰蓝V领针织马甲与白衬衫'

        # Roll UV seam cleanly to center-back + per-loop seamless ring UV!
        half = V.shape[1] // 2
        V_roll = np.roll(V[:, :-1], half, axis=1)
        V_closed = np.concatenate([V_roll, V_roll[:, :1]], axis=1)
        y_roll = np.roll(y_rest[:, :-1], half, axis=1)
        y_closed = np.concatenate([y_roll, y_roll[:, :1]], axis=1)
        uv_v = xyz(np.broadcast_to(np.linspace(0., 1000., V_closed.shape[1])[None, :], V_closed.shape[:2]), y_closed)
        panel('深灰蓝V领针织马甲衣身', V_closed, self.vest, 2, col, thickness=2.0, uv=uv_v, ring=True)

        # Continuous 2x2 ribbed knit trim band tracing BOTH the wide V-neck AND the sleeveless armholes cleanly!
        top_strip = V[-11:, :, :].copy()
        top_nrm = N[-11:, :, :]
        _, u_tr = np.meshgrid(np.linspace(0., 1., top_strip.shape[1]), np.linspace(0., 1., top_strip.shape[0]))
        Vt = top_strip + top_nrm * ((0.65 + 2.0 * sin(u_tr * pi))[:, :, None])
        Vt_roll = np.roll(Vt[:, :-1], half, axis=1)
        Vt_closed = np.concatenate([Vt_roll, Vt_roll[:, :1]], axis=1)
        uv_t = xyz(np.broadcast_to(np.linspace(0., 1080., Vt_closed.shape[1])[None, :], Vt_closed.shape[:2]),
                   np.broadcast_to(np.linspace(0., 26., Vt_closed.shape[0])[:, None], Vt_closed.shape[:2]))
        panel('马甲V领与袖窿罗纹边', Vt_closed, self.vest_rib, 2, col, thickness=2.6, uv=uv_t, ring=True)

        # Snug 2x2 ribbed knit waist hem band tapering gently inward (ring=True, zero side notch!)
        base_ring = V[0]
        _, u_hem = np.meshgrid(np.linspace(0., 1., base_ring.shape[0]), np.linspace(0., 1., 16))
        rear_w = smooth((-base_ring[None, :, 2] - 8.0) / 55.0)
        taper_x = 0.970 + 0.030 * u_hem
        V_hem = np.empty((16, base_ring.shape[0], 3), float)
        V_hem[..., 0] = 5.0 + (base_ring[None, :, 0] - 5.0) * taper_x
        V_hem[..., 1] = base_ring[None, :, 1] - 52.0 * (1. - u_hem)
        V_hem[..., 2] = base_ring[None, :, 2] * (0.976 + 0.024 * u_hem * (1. - rear_w)) - 6.0 * (1. - u_hem) * rear_w
        Vh_roll = np.roll(V_hem[:, :-1], half, axis=1)
        Vh_closed = np.concatenate([Vh_roll, Vh_roll[:, :1]], axis=1)
        uv_h = xyz(np.broadcast_to(np.linspace(0., 1000., Vh_closed.shape[1])[None, :], (16, Vh_closed.shape[1])),
                   np.broadcast_to(np.linspace(0., 52., 16)[:, None], (16, Vh_closed.shape[1])))
        panel('马甲罗纹下摆', Vh_closed, self.vest_rib, 2, col, thickness=2.2, uv=uv_h, ring=True)

    def oxford_sleeves(self):
        col = '05  灰蓝V领针织马甲与白衬衫'
        for side in (-1, 1):
            V = self.sim['sleeve_L' if side > 0 else 'sleeve_R'].copy()
            V[:, -1] = V[:, 0]
            # Seal & tuck top shoulder cap cleanly inside the white Oxford shoulder yoke (ZERO pinhole in top-down view 14!)
            V[-6:, :, 1] -= np.linspace(0.0, 9.0, 6)[:, None]
            V[-2] = 0.5 * (V[-2] + V[-2].mean(axis=0, keepdims=True))
            V[-1] = V[-1].mean(axis=0, keepdims=True)
            panel('白衬衫长袖管 · ' + ('左' if side > 0 else '右'), V, self.oxford, 2, col, thickness=1.25, ring=True)

            # Structured buttoned Oxford barrel dress shirt cuff (y = 838..890 mm)
            ring = V[0]
            cx = float(ring[:, 0].mean())
            cz = float(ring[:, 2].mean())
            _, u_c = np.meshgrid(np.linspace(0., 1., ring.shape[0]), np.linspace(0., 1., 14))
            taper_c = 0.86 + 0.14 * u_c
            Vc = np.empty((14, ring.shape[0], 3), float)
            Vc[..., 0] = cx + (ring[None, :, 0] - cx) * taper_c
            Vc[..., 1] = ring[None, :, 1] - 52.0 * (1. - u_c)
            Vc[..., 2] = cz + (ring[None, :, 2] - cz) * taper_c
            Vc[:, -1] = Vc[:, 0]
            panel('白衬衫克夫袖口 · ' + ('左' if side > 0 else '右'), Vc, self.oxford, 2, col, thickness=1.75, ring=True)
            running('衬衫袖口明线', [Vc[1] + grid_normals(Vc)[1] * .85], self.yarn_w, .16, 2.6)
            # Small pearl cuff button seated flush on outer wrist barrel cuff
            ellipsoid('袖口珠光扣 · ' + ('左' if side > 0 else '右'),
                      np.array([cx + side * 26.5, 864.0, cz - 11.0]), [2.2, 4.4, 4.4], self.btn_w, '06  马甲罗纹与衬衫细节', 18, 12)


def build():
    ens = VestOxfordEnsemble()
    ens.inner_oxford_upper()
    ens.sweater_vest()
    ens.oxford_sleeves()
