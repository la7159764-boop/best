"""Washed slate-navy 420gsm heavyweight pure-cotton crew-neck sweatshirt (2x2 ribbed collar, cuffs, hem,
double-needle topstitching) + peeking crisp white inner crew-neck T-shirt collar for Lin (01 · 林同学)."""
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


def fleece_mat(name, base, ribbed=False, style=None):
    st = style if style is not None else ('rib_2x2' if ribbed else 'french_terry')
    return upper_garment_material(Graph, lin, wave, st, name, base)


def panel(name, V, mat, sub=1, col='05  重磅深灰蓝圆领卫衣', thickness=1.55, across=False, flip=False, uv=None, ring=False):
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
        # Per-loop UV so closing ring column (w-1 -> 0) interpolates forward to uv_full[:, w] with ZERO UV-wrap seam!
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


def running(name, chain, mat, r=.19, pitch=3.2):
    lines = []
    for v in chain:
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
        if length[-1] <= pitch:
            continue
        s = np.arange(0, length[-1] - pitch, pitch)[:, None] + np.linspace(.0, .78 * pitch, 4)[None, :]
        pts = xyz(*[np.interp(s, length, v[:, j]) for j in range(3)])
        lines.extend(pts)
    if lines:
        return tubes(name, lines, r, mat, '06  卫衣罗纹与压线')


class CrewSweatshirt:
    def __init__(self):
        # Rich matte washed charcoal-navy 420gsm pure cotton crewneck sweatshirt (strictly matching lin_02/03/04/11 #28303E)
        self.navy = fleece_mat('重磅纯棉卫衣 · 深炭灰蓝', [.126, .150, .198], ribbed=False)
        self.navy_rib = fleece_mat('卫衣罗纹 · 深炭灰蓝', [.114, .136, .182], ribbed=True)
        self.tee = fleece_mat('纯白内搭露领T恤', [.940, .944, .950], style='oxford_white')
        self.tee_rib = fleece_mat('纯白T恤领边', [.932, .936, .942], ribbed=True)
        self.yarn = material('卫衣压线 · 深炭蓝', [.145, .170, .222], .80, sheen=.35)

        self.sim = dict(np.load(W / 'cloth_sim_result.npz'))
        self.sw_V = self.sim['sw_V']
        self.sw_N = grid_normals(self.sw_V)

    def inner_white_collar(self):
        """Crisp white inner crew-neck T-shirt collar resting cleanly inside the relaxed wide charcoal-navy
        sweatshirt crewneck (peeking ~8-10mm along front/sides of collarbone, strictly tucked inside rear)."""
        # Derive inner white T-shirt collar directly from sweatshirt top_ring so it ALWAYS tracks the collarbone cleanly!
        top_ring = self.sw_V[-1]
        half = top_ring.shape[0] // 2
        t_raw = np.linspace(0., 2. * pi, top_ring.shape[0])
        front_w = smooth((cos(t_raw) + 0.18) / 0.62)

        # Snug inner white T-shirt collar hugging the EXACT neck contour inside the sweatshirt collar (ZERO floating gap!)
        cx_r = float(top_ring[:, 0].mean())
        cz_r = float(top_ring[:, 2].mean())
        _, u = np.meshgrid(np.linspace(0., 1., top_ring.shape[0]), np.linspace(0., 1., 18))
        y_top = top_ring[None, :, 1] + (16.5 * front_w[None, :] - 4.0 * (1.0 - front_w[None, :]))
        y = y_top - (26.0 + 22.0 * front_w[None, :]) * (1.0 - u)
        # Hug closely onto neck skin right inside the sweatshirt collar rib
        sc_in = 0.89 + 0.05 * (1.0 - u)
        x = cx_r + (top_ring[None, :, 0] - cx_r) * sc_in
        z = cz_r + (top_ring[None, :, 2] - cz_r) * (0.89 + 0.05 * (1.0 - u))
        Vt = xyz(x, y, z)
        Vt_r = np.roll(Vt[:, :-1], half, axis=1)
        Vt_c = np.concatenate([Vt_r, Vt_r[:, :1]], axis=1)
        panel('纯白内搭T恤领衬', Vt_c, self.tee, 2, '05  重磅深灰蓝圆领卫衣', thickness=0.95, ring=True)

        # Crisp white T-shirt 1x1 ribbed neckband right at top rim of inner tee
        _, ub = np.meshgrid(np.linspace(0., 1., top_ring.shape[0]), np.linspace(0., 1., 10))
        yb = y_top[:10] - (10.5 + 3.5 * front_w[None, :]) * (1.0 - ub)
        lift = 0.8 * sin(ub * pi)
        sc_b = 0.895 + 0.015 * (1.0 - ub)
        xb = cx_r + (top_ring[None, :, 0] - cx_r) * sc_b + lift * sin(t_raw)[None, :]
        zb = cz_r + (top_ring[None, :, 2] - cz_r) * (0.895 + 0.015 * (1.0 - ub)) + lift * cos(t_raw)[None, :]
        Vb = xyz(xb, yb, zb)
        Vb_r = np.roll(Vb[:, :-1], half, axis=1)
        Vb_c = np.concatenate([Vb_r, Vb_r[:, :1]], axis=1)
        panel('露领白T罗纹边', Vb_c, self.tee_rib, 2, '05  重磅深灰蓝圆领卫衣', thickness=1.55, ring=True)

    def body(self):
        V = self.sw_V
        N = self.sw_N
        t_eff = self.sim['sw_t']
        y_rest = self.sim['sw_y']
        uv = xyz(t_eff * 175., y_rest)
        # Put the UV seam cleanly on the BACK center (roll by half-ring) so the front chest & collar are 100% seamless!
        half = V.shape[1] // 2
        V_roll = np.roll(V[:, :-1], half, axis=1)
        V_closed = np.concatenate([V_roll, V_roll[:, :1]], axis=1)
        y_roll = np.roll(y_rest[:, :-1], half, axis=1)
        y_closed = np.concatenate([y_roll, y_roll[:, :1]], axis=1)
        uv_body = xyz(np.broadcast_to(np.linspace(0., 1000., V_closed.shape[1])[None, :], V_closed.shape[:2]), y_closed)
        panel('卫衣衣身 · 420g重磅纯棉', V_closed, self.navy, 2, '05  重磅深灰蓝圆领卫衣', thickness=1.95,
              uv=uv_body, ring=True)

        # Snug 2x2 Ribbed Crew-Neck Band centered on exact neck axis, hugging neck & inner white tee with ZERO gap!
        top_ring = V[-1]
        cx_n = float(top_ring[:, 0].mean())
        cz_n = float(top_ring[:, 2].mean())
        t_r = np.linspace(0., 2. * pi, top_ring.shape[0])
        back_w = smooth((-cos(t_r) + 0.15) / 0.70)[None, :]
        _, u_nc = np.meshgrid(np.linspace(0., 1., top_ring.shape[0]), np.linspace(-0.20, 1.0, 14))
        u_pos = np.maximum(u_nc, 0.0)
        in_pull = 1.0 - (0.068 + 0.038 * back_w) * u_pos
        Vn = np.empty((14, top_ring.shape[0], 3), float)
        Vn[..., 0] = cx_n + (top_ring[None, :, 0] - cx_n) * in_pull
        Vn[..., 1] = top_ring[None, :, 1] + (11.5 - 2.0 * back_w) * u_nc
        Vn[..., 2] = cz_n + (top_ring[None, :, 2] - cz_n) * in_pull + 3.2 * (1.0 - back_w) * (1.0 - u_pos)
        Vn_roll = np.roll(Vn[:, :-1], half, axis=1)
        Vn_closed = np.concatenate([Vn_roll, Vn_roll[:, :1]], axis=1)
        uv_n = xyz(np.broadcast_to(np.linspace(0., 500., Vn_closed.shape[1])[None, :], (14, Vn_closed.shape[1])),
                   np.broadcast_to(np.linspace(0., 24., 14)[:, None], (14, Vn_closed.shape[1])))
        panel('卫衣罗纹圆领', Vn_closed, self.navy_rib, 2, '05  重磅深灰蓝圆领卫衣', thickness=2.7, uv=uv_n, ring=True)
        running('圆领双针压线', [V[-2] + N[-2] * 1.15, V[-3] + N[-3] * 1.15], self.yarn, .22, 2.6)

        # 2x2 Ribbed Elastic Waist Hem Band clearing cargo trouser hips cleanly (ZERO corner poke-through!)
        base_ring = V[0]
        _, u_hem = np.meshgrid(np.linspace(0., 1., base_ring.shape[0]), np.linspace(0., 1., 16))
        rear_w = smooth((-base_ring[None, :, 2] - 8.0) / 55.0)
        taper_x = 1.0 + 0.012 * (1. - u_hem)
        V_hem = np.empty((16, base_ring.shape[0], 3), float)
        V_hem[..., 0] = 5.0 + (base_ring[None, :, 0] - 5.0) * taper_x
        V_hem[..., 1] = base_ring[None, :, 1] - 52.0 * (1. - u_hem)
        V_hem[..., 2] = base_ring[None, :, 2] * (1.0 + 0.020 * (1. - u_hem) * (1. - rear_w)) - 8.0 * (1. - u_hem) * rear_w
        Vh_roll = np.roll(V_hem[:, :-1], half, axis=1)
        Vh_closed = np.concatenate([Vh_roll, Vh_roll[:, :1]], axis=1)
        uv_h = xyz(np.broadcast_to(np.linspace(0., 960., Vh_closed.shape[1])[None, :], (16, Vh_closed.shape[1])),
                   np.broadcast_to(np.linspace(0., 52., 16)[:, None], (16, Vh_closed.shape[1])))
        panel('卫衣罗纹下摆', Vh_closed, self.navy_rib, 2, '05  重磅深灰蓝圆领卫衣', thickness=2.2, uv=uv_h, ring=True)
        running('下摆双针压线', [V[1] + N[1] * .95, V[2] + N[2] * .95], self.yarn, .20, 2.8)

    def sleeves(self):
        for side in (-1, 1):
            V = self.sim['sleeve_L' if side > 0 else 'sleeve_R'].copy()
            V[:, -1] = V[:, 0]
            panel('卫衣袖管 · ' + ('左' if side > 0 else '右'), V, self.navy, 2, '05  重磅深灰蓝圆领卫衣', thickness=1.75)

            ring = V[0]
            cx = float(ring[:, 0].mean())
            cz = float(ring[:, 2].mean())
            _, u_c = np.meshgrid(np.linspace(0., 1., ring.shape[0]), np.linspace(0., 1., 14))
            taper_c = 0.85 + 0.15 * u_c
            Vc = np.empty((14, ring.shape[0], 3), float)
            Vc[..., 0] = cx + (ring[None, :, 0] - cx) * taper_c
            Vc[..., 1] = ring[None, :, 1] - 52.0 * (1. - u_c)
            Vc[..., 2] = cz + (ring[None, :, 2] - cz) * taper_c
            Vc[:, -1] = Vc[:, 0]
            uv_c = xyz(np.broadcast_to(np.linspace(0., 250., ring.shape[0])[None, :], (14, ring.shape[0])),
                       np.broadcast_to(np.linspace(0., 52., 14)[:, None], (14, ring.shape[0])))
            panel('卫衣罗纹袖口 · ' + ('左' if side > 0 else '右'), Vc, self.navy_rib, 2, '05  重磅深灰蓝圆领卫衣', thickness=2.1, uv=uv_c)


def build():
    sw = CrewSweatshirt()
    sw.inner_white_collar()
    sw.body()
    sw.sleeves()
