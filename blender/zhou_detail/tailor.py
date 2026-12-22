"""Oatmeal fine-knit open-front wool-cashmere cardigan (with knitted placket, 4 pearlescent buttons,
2x2 ribbed cuffs & hem) + tucked-in crisp white crew-neck inner T-shirt for Zhou (02 · 周同学)."""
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


def knit_mat(name, base, ribbed=False, cotton_tee=False):
    """Cozy medium-coarse marled oatmeal wool-cashmere knit / 2x2 ribbed knit / crisp white cotton crew tee."""
    st = 'oxford_white' if cotton_tee else ('rib_2x2' if ribbed else 'oatmeal_knit_cardigan')
    return upper_garment_material(Graph, lin, wave, st, name, base)


def panel(name, V, mat, sub=1, col='05  燕麦色针织开衫', thickness=1.55, across=False, flip=False, uv=None):
    h, w = V.shape[:2]
    ob = mesh(name, V, grid(h, w, False, flip), mat, col, sub)
    if uv is None:
        ux = np.cumsum(np.linalg.norm(np.diff(V, axis=1, prepend=V[:, :1]), axis=2), axis=1)
        uy = np.cumsum(np.linalg.norm(np.diff(V, axis=0, prepend=V[:1]), axis=2), axis=0)
        ux = ux / np.maximum(ux[:, -1:], 1e-4) * np.median(ux[:, -1])
        uv = xyz(uy, ux) if across else xyz(ux, uy)
    uvmap(ob.data, 'Cut', uv.reshape(-1, 2) * .001)
    if thickness:
        mod = ob.modifiers.new('缝边厚度', 'SOLIDIFY')
        mod.thickness = thickness * .001
        mod.offset = -.42
        mod.use_rim = True
    return ob


def running(name, chain, mat, r=.18, pitch=3.2):
    lines = []
    for v in chain:
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
        if length[-1] <= pitch:
            continue
        s = np.arange(0, length[-1] - pitch, pitch)[:, None] + np.linspace(.0, .78 * pitch, 4)[None, :]
        pts = xyz(*[np.interp(s, length, v[:, j]) for j in range(3)])
        lines.extend(pts)
    if lines:
        return tubes(name, lines, r, mat, '06  开衫门襟与纽扣')


class CardiganOutfit:
    def __init__(self):
        self.oat = knit_mat('细针织开衫 · 浅燕麦色', [.735, .695, .635], ribbed=False)
        self.oat_rib = knit_mat('开衫罗纹 · 浅燕麦色', [.725, .685, .625], ribbed=True)
        self.tee = knit_mat('纯白圆领内搭T恤', [.945, .948, .952], cotton_tee=True)
        self.tee_rib = knit_mat('白T圆领罗纹', [.942, .946, .950], ribbed=True)
        self.btn_mat = material('贝母纽扣 · 奶油米白', [.895, .868, .815], .22, spec=.52, coat=.35)
        self.yarn = material('燕麦色缝线', [.73, .69, .63], .74, sheen=.45)
        self.col_trim = '06  开衫门襟与纽扣'

        self.sim = dict(np.load(W / 'cloth_sim_result.npz'))
        self.card_V = self.sim['cardigan_V']
        self.card_N = grid_normals(self.card_V)

    def inner_tee(self):
        """Crisp pure-white combed-cotton crew-neck T-shirt pre-sampled from Zhou's lean body
        (locked snugly onto her exact GNM neck -> ZERO floating collar gap!) and tucked cleanly into high-waist jeans."""
        V_t = self.sim['tee_V']
        N_t = grid_normals(V_t)
        panel('纯白内搭T恤', V_t, self.tee, 2, '05  燕麦色针织开衫', thickness=.95)

        # Ribbed 1x1 crew-neck collar binding band seated flush along the top 14 mm of the white T-shirt
        top_strip = V_t[-7:, :, :].copy()
        top_nrm = N_t[-7:, :, :]
        _, ub = np.meshgrid(np.linspace(0., 1., top_strip.shape[1]), np.linspace(0., 1., top_strip.shape[0]))
        Vb = top_strip + top_nrm * (0.6 + 1.1 * sin(ub * pi))[:, :, None]
        panel('白T罗纹领边', Vb, self.tee_rib, 2, '05  燕麦色针织开衫', thickness=1.55)

    def body(self):
        V = self.card_V
        N = self.card_N
        t_eff = self.sim['cardigan_t']
        y_rest = self.sim['cardigan_y']
        uv = xyz(t_eff * 155., y_rest)
        panel('开衫衣身 · 燕麦细针织', V, self.oat, 2, '05  燕麦色针织开衫', thickness=2.1, uv=uv)

        # 2x2 Ribbed waist hem seamlessly joined to bottom row V[0] with guaranteed rear hip clearance!
        base_ring = V[0]  # (175, 3) open-front hem from right placket around back to left placket
        _, u_hem = np.meshgrid(np.linspace(0., 1., base_ring.shape[0]), np.linspace(0., 1., 16))
        rear_w = smooth((-base_ring[None, :, 2] - 8.0) / 55.0)
        taper_x = 1.0 + 0.015 * (1. - u_hem)
        cx_r = 5.0
        V_hem = np.empty((16, base_ring.shape[0], 3), float)
        V_hem[..., 0] = cx_r + (base_ring[None, :, 0] - cx_r) * taper_x
        V_hem[..., 1] = base_ring[None, :, 1] - 42.0 * (1. - u_hem)
        V_hem[..., 2] = base_ring[None, :, 2] * (1.0 + 0.015 * (1. - u_hem) * (1. - rear_w)) - 9.0 * (1. - u_hem) * rear_w
        uv_h = xyz(np.broadcast_to(np.linspace(0., 840., base_ring.shape[0])[None, :], (16, base_ring.shape[0])),
                   np.broadcast_to(np.linspace(0., 42., 16)[:, None], (16, base_ring.shape[0])))
        panel('开衫罗纹下摆', V_hem, self.oat_rib, 2, '05  燕麦色针织开衫', thickness=2.3, uv=uv_h)

        # Continuous flat ribbed front placket & neckline trim band:
        # Right front edge (bottom hem -> collar) -> Back neckline V[-1] -> Left front edge (collar -> bottom hem)
        r_edge = np.vstack([V_hem[:, 0], V[:, 0]])
        n_edge = V[-1, 1:-1]
        l_edge = np.vstack([V[::-1, -1], V_hem[::-1, -1]])
        raw_p = np.vstack([r_edge, n_edge, l_edge])
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(raw_p, axis=0), axis=1))]
        s_g = np.linspace(0., arc[-1], 210)
        p_path = np.column_stack([np.interp(s_g, arc, raw_p[:, j]) for j in range(3)])
        for _ in range(10):
            p_path[1:-1] = .5 * p_path[1:-1] + .25 * (p_path[:-2] + p_path[2:])

        # Build flat inward-lying ribbed placket band flush against chest & collarbone (ZERO standing neck flaps!)
        cx_c = float(0.5 * (V[-1, :, 0].min() + V[-1, :, 0].max()))
        cz_c = float(0.5 * (V[-1, :, 2].min() + V[-1, :, 2].max()))
        T = np.gradient(p_path, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=-1, keepdims=True), 1e-8)
        R_out = xyz(p_path[:, 0] - cx_c, np.zeros(len(p_path)), p_path[:, 2] - cz_c)
        R_out /= np.maximum(np.linalg.norm(R_out, axis=-1, keepdims=True), 1e-8)
        B_dir = np.cross(R_out, T)
        # Flatten vertical Y component cleanly near collarbone/neck (y > 1230) so placket lies FLAT on shoulder & chest!
        neck_flat = smooth((p_path[:, 1] - 1225.0) / 80.0)
        B_dir[:, 1] *= (1.0 - 0.96 * neck_flat)
        B_dir /= np.maximum(np.linalg.norm(B_dir, axis=-1, keepdims=True), 1e-8)
        u_p = np.linspace(-0.22, 1.0, 14)[:, None]
        w_pl = (20.0 - 8.0 * neck_flat)[None, :]
        Vp = p_path[None, :, :] + B_dir[None, :, :] * (w_pl * u_p)[..., None] + R_out[None, :, :] * (1.2 + 0.6 * sin(np.clip(u_p, 0., 1.) * pi))[..., None]
        uv_p = xyz(np.broadcast_to((u_p * 20.0), (14, len(p_path))), np.broadcast_to(s_g[None, :], (14, len(p_path))))
        panel('开衫针织门襟滚边', Vp, self.oat_rib, 2, self.col_trim, thickness=2.0, uv=uv_p)

        # 4 Pearlescent Cream Buttons seated cleanly on her anatomical LEFT front placket (viewer's right, V[:, 0], +X)!
        left_spine = np.vstack([V_hem[:, 0], V[:, 0]])
        left_nrm = np.vstack([np.broadcast_to(N[0, 0], V_hem[:, 0].shape), N[:, 0]])
        ord_l = np.argsort(left_spine[:, 1])
        left_spine = left_spine[ord_l]
        left_nrm = left_nrm[ord_l]
        for y_btn in [838., 942., 1046., 1150.]:
            pb = np.array([np.interp(y_btn, left_spine[:, 1], left_spine[:, j]) for j in range(3)])
            nb = np.array([np.interp(y_btn, left_spine[:, 1], left_nrm[:, j]) for j in range(3)])
            nb /= np.maximum(np.linalg.norm(nb), 1e-8)
            pb_in = pb + np.array([-10.5, 0.0, 4.8]) + nb * 3.8
            ellipsoid('开衫贝母扣', pb_in, [6.2, 6.2, 2.2], self.btn_mat, self.col_trim, 24, 14)

    def sleeves(self):
        for side in (-1, 1):
            V = self.sim['sleeve_L' if side > 0 else 'sleeve_R'].copy()
            V[:, -1] = V[:, 0]
            panel('开衫袖管 · ' + ('左' if side > 0 else '右'), V, self.oat, 2, '05  燕麦色针织开衫', thickness=2.0)

            ring = V[0]
            cx = float(ring[:, 0].mean())
            cz = float(ring[:, 2].mean())
            _, u_c = np.meshgrid(np.linspace(0., 1., ring.shape[0]), np.linspace(0., 1., 14))
            taper_c = 0.88 + 0.12 * u_c
            Vc = np.empty((14, ring.shape[0], 3), float)
            Vc[..., 0] = cx + (ring[None, :, 0] - cx) * taper_c
            Vc[..., 1] = ring[None, :, 1] - 46.0 * (1. - u_c)
            Vc[..., 2] = cz + (ring[None, :, 2] - cz) * taper_c
            Vc[:, -1] = Vc[:, 0]
            uv_c = xyz(np.broadcast_to(np.linspace(0., 220., ring.shape[0])[None, :], (14, ring.shape[0])),
                       np.broadcast_to(np.linspace(0., 46., 14)[:, None], (14, ring.shape[0])))
            panel('开衫罗纹袖口 · ' + ('左' if side > 0 else '右'), Vc, self.oat_rib, 2, '05  燕麦色针织开衫', thickness=2.2, uv=uv_c)


def build():
    outfit = CardiganOutfit()
    outfit.inner_tee()
    outfit.body()
    outfit.sleeves()
