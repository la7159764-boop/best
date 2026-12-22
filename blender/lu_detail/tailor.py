"""Charcoal-black minimalist open-zip Harrington cotton-twill jacket (turn-down pointed collar, open metal zipper
track & slider, slanted welt pockets, 2x2 ribbed cuffs & hem) layered over a light heather-gray 2-button cotton
piqué POLO shirt for Lu (05 · 陆同学)."""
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


def gabardine_mat(name, base, ribbed=False):
    """Matte washed charcoal-black cotton-twill gabardine for Harrington jacket (+ 2x2 ribbed cuff/hem variant)."""
    return upper_garment_material(Graph, lin, wave, 'rib_2x2' if ribbed else 'cotton_twill_jacket', name, base)


def polo_pique_mat(name, base, ribbed=False):
    """Medium-light heather-gray pure-cotton pique knit (honeycomb texture + marled melange)."""
    return upper_garment_material(Graph, lin, wave, 'pique_polo', name, base)


def panel(name, V, mat, sub=1, col='05  炭黑哈灵顿夹克', thickness=1.55, across=False, flip=False, uv=None, ring=False):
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


def running(name, chain, mat, r=.19, pitch=3.2, col='06  夹克配饰与拉链'):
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


class HarringtonEnsemble:
    def __init__(self):
        # Deep matte washed charcoal-black cotton twill Harrington jacket (#1D2024) & heather-gray pique POLO (#9EA4AA)
        self.jk = gabardine_mat('炭黑哈灵顿斜纹布', [.032, .035, .040], ribbed=False)
        self.jk_rib = gabardine_mat('夹克罗纹 · 炭黑', [.028, .031, .036], ribbed=True)
        self.polo = polo_pique_mat('浅灰纯棉珠地POLO衫', [.555, .572, .592], ribbed=False)
        self.polo_col = polo_pique_mat('POLO罗纹翻领 · 浅灰', [.535, .552, .572], ribbed=True)
        self.zip_metal = material('拉链金属 · 哑银枪灰', [.54, .56, .59], .28, metal=.92, spec=.60)
        self.zip_tape = material('拉链织带 · 炭黑', [.034, .037, .042], .84)
        self.btn_mat = material('POLO纽扣 · 珠光灰', [.72, .74, .76], .24, coat=.22, spec=.48)
        self.yarn_jk = material('夹克压线 · 炭黑', [.07, .075, .085], .82, sheen=.25)
        self.yarn_pl = material('POLO车线 · 浅灰', [.65, .67, .69], .76, sheen=.35)

        self.sim = dict(np.load(W / 'cloth_sim_result.npz'))
        self.polo_V = self.sim['polo_V']
        self.polo_N = grid_normals(self.polo_V)
        self.jk_V = self.sim['jk_V']
        self.jk_N = grid_normals(self.jk_V)

    def inner_polo(self):
        V = self.polo_V
        N = self.polo_N
        col = '05  浅灰纯棉POLO内搭'
        # Seamless ring-wrapped polo torso (roll UV seam to center-back)
        half = V.shape[1] // 2
        V_roll = np.roll(V[:, :-1], half, axis=1)
        V_closed = np.concatenate([V_roll, V_roll[:, :1]], axis=1)
        y_roll = np.roll(self.sim['polo_y'][:, :-1], half, axis=1)
        y_closed = np.concatenate([y_roll, y_roll[:, :1]], axis=1)
        uv_p = xyz(np.broadcast_to(np.linspace(0., 960., V_closed.shape[1])[None, :], V_closed.shape[:2]), y_closed)
        panel('内搭浅灰POLO衣身', V_closed, self.polo, 2, col, thickness=1.25, uv=uv_p, ring=True)
        running('POLO下摆双针压线', [V[2] + N[2] * .85], self.yarn_pl, .17, 2.8, col)

        # Unbuttoned top-button POLO placket strip (smooth exact Z sampling along polo front spine, zero clipping!)
        pu, pv = np.meshgrid(np.linspace(-1., 1., 13), np.linspace(0., 1., 28))
        py = 1336.0 + pv * 88.0
        px = 5.0 + pu * 14.0
        y_col0 = V[:, 0, 1]
        z_col0 = V[:, 0, 2]
        front_z = np.interp(py, y_col0, z_col0)
        pz = front_z + 3.4 + 0.9 * (1. - pu * pu)
        panel('POLO前门襟', xyz(px, py, pz), self.polo, 2, col, thickness=1.3)
        running('POLO门襟明线', [xyz(5.0 - 12.5, py[:, 0], front_z[:, 0] + 4.3),
                                xyz(5.0 + 12.5, py[:, 0], front_z[:, 0] + 4.3)], self.yarn_pl, .16, 2.6, col)

        # Fastened lower POLO button at y=1394 (top button undone -> clean open V-neck!)
        bz = float(np.interp(1394.0, y_col0, z_col0)) + 5.6
        ellipsoid('POLO纽扣 · 1394', np.array([5.0, 1394.0, bz]), [5.0, 5.0, 1.8], self.btn_mat, col, 24, 14)

        # Classic soft-folded pointed heather-gray POLO collar anchored directly onto the snug polo neck seam
        # Strictly matches lu_02/03/09: clean folded piqué collar nested clearly inside the black Harrington collar!
        top_p = V[-1]
        t_p = self.sim['polo_t'][-1]
        bs_mask = np.minimum(t_p, 2 * pi - t_p) > 0.36
        cx_p = float(0.5 * (top_p[bs_mask, 0].min() + top_p[bs_mask, 0].max()))
        cz_p = float(0.5 * (top_p[bs_mask, 2].min() + top_p[bs_mask, 2].max()))
        rx_p = float(0.5 * (top_p[bs_mask, 0].max() - top_p[bs_mask, 0].min()))
        rz_p = float(0.5 * (top_p[bs_mask, 2].max() - top_p[bs_mask, 2].min()))

        t_c, u_c = np.meshgrid(np.linspace(0.28, 2 * pi - 0.28, 112), np.linspace(0., 1., 18))
        edge_d = np.minimum(t_c - 0.28, (2 * pi - 0.28) - t_c)
        tip_boost = 1.0 + 0.55 * np.exp(-(edge_d / 0.36) ** 2)
        front_w = smooth((cos(t_c) + 0.20) / 0.72)
        stand_h = (26.0 + 2.0 * front_w) * sin(np.clip(u_c / 0.42, 0.0, 1.0) * pi * 0.50)
        fold_drop = (30.0 + 18.0 * front_w) * smooth((u_c - 0.36) / 0.64) * tip_boost
        fold_out = (11.0 + 18.0 * front_w) * smooth((u_c - 0.32) / 0.68) * (0.88 + 0.22 * tip_boost)
        y_base = 1492.0 - 24.0 * (np.maximum(0.0, cos(t_c)) ** 1.45) - 6.0 * np.abs(sin(t_c)) ** 2
        yc = y_base + stand_h - fold_drop
        rx = (rx_p - 1.5) + fold_out * (0.94 + 0.16 * np.abs(sin(t_c)))
        rz_f = (rz_p - 1.5) + fold_out * 1.15
        rz_b = (rz_p - 2.0) + fold_out * 0.45
        rz = np.where(cos(t_c) >= 0, rz_f, rz_b)
        xc = cx_p + rx * sin(t_c)
        zc = cz_p + rz * sp(cos(t_c), .88)
        panel('POLO翻领', xyz(xc, yc, zc), self.polo_col, 2, col, thickness=2.1)

    def harrington_jacket(self):
        V = self.jk_V
        N = self.jk_N
        col = '05  炭黑哈灵顿夹克'
        t_eff = self.sim['jk_t']
        y_rest = self.sim['jk_y']
        uv = xyz(t_eff * 195., y_rest)
        panel('哈灵顿夹克衣身', V, self.jk, 2, col, thickness=2.0, uv=uv, ring=False)

        # Crisp flat-lying pointed turn-down Harrington shirt collar strictly matching lu_02, lu_03, lu_04, lu_09:
        # Rises briefly (+20mm) at the neck crease then FOLDS WIDE & FLAT OUTWARD (56-68mm wing) down onto shoulders/chest!
        top_ring = V[-1]
        t_top = t_eff[-1]
        cx_j = float(0.5 * (top_ring[:, 0].min() + top_ring[:, 0].max()))
        cz_j = float(0.5 * (top_ring[:, 2].min() + top_ring[:, 2].max()))
        dx_j = top_ring[:, 0] - cx_j
        dz_j = top_ring[:, 2] - cz_j
        rr_j = np.maximum(np.hypot(dx_j, dz_j), 1e-4)
        out_x = dx_j / rr_j
        out_z = dz_j / rr_j
        _, u_col = np.meshgrid(np.linspace(0., 1., len(top_ring)), np.linspace(-0.16, 1.0, 24))
        u_pos = np.maximum(u_col, 0.0)
        edge_d = np.minimum(t_top - t_top[0], t_top[-1] - t_top)
        tip_boost = (1.0 + 0.55 * np.exp(-(edge_d / 0.34) ** 2))[None, :]
        front_w = smooth((cos(t_top) + 0.22) / 0.72)[None, :]
        back_scale = 0.62 + 0.38 * front_w
        # Snug collar stand (u=0..0.28), then sharp crease folding neatly FLAT down onto collarbone/shoulders (matching lu_02/03/09!)
        u_fold = smooth((u_pos - 0.26) / 0.74)
        flare_mm = (30.0 + 14.0 * front_w) * u_fold * (0.88 + 0.22 * tip_boost) * back_scale
        rise = (19.0 * sin(np.clip(u_pos / 0.30, 0.0, 1.0) * pi * 0.5)
                - (40.0 + 22.0 * front_w) * u_fold * tip_boost * back_scale)
        rise = np.where(u_col < 0.0, 14.0 * u_col, rise)
        splay_x = np.sign(out_x)[None, :] * (10.0 * front_w * u_fold * tip_boost)
        Vc = np.empty((24, len(top_ring), 3), float)
        Vc[..., 0] = top_ring[None, :, 0] + out_x[None, :] * flare_mm + splay_x
        Vc[..., 1] = top_ring[None, :, 1] + rise
        Vc[..., 2] = top_ring[None, :, 2] + out_z[None, :] * (flare_mm * (0.60 + 0.35 * front_w)) + 10.0 * u_fold * front_w * tip_boost
        panel('哈灵顿翻领', Vc, self.jk, 2, col, thickness=2.4)
        running('哈灵顿领口压线', [Vc[-2] + grid_normals(Vc)[-2] * 1.1], self.yarn_jk, .19, 2.8)

        # Open-front 2x2 ribbed elastic Harrington waist hem band tapering snugly inward!
        base_ring = V[0]
        _, u_hem = np.meshgrid(np.linspace(0., 1., len(base_ring)), np.linspace(0., 1., 16))
        rear_w = smooth((-base_ring[None, :, 2] - 8.0) / 55.0)
        taper_x = 0.972 + 0.028 * u_hem
        V_hem = np.empty((16, len(base_ring), 3), float)
        V_hem[..., 0] = 5.0 + (base_ring[None, :, 0] - 5.0) * taper_x
        V_hem[..., 1] = base_ring[None, :, 1] - 52.0 * (1. - u_hem)
        V_hem[..., 2] = base_ring[None, :, 2] * (0.978 + 0.022 * u_hem * (1. - rear_w)) - 6.0 * (1. - u_hem) * rear_w
        uv_h = xyz(np.broadcast_to(np.linspace(0., 960., len(base_ring))[None, :], (16, len(base_ring))),
                   np.broadcast_to(np.linspace(0., 54., 16)[:, None], (16, len(base_ring))))
        panel('夹克罗纹下摆', V_hem, self.jk_rib, 2, col, thickness=2.3, uv=uv_h, ring=False)

        # Metallic open-zipper tracks along BOTH open front edges (col 0 = viewer-right, col -1 = viewer-left)
        for edge_idx, side_lbl, sgn in [(0, '右', 1.0), (-1, '左', -1.0)]:
            edge_body = V[:, edge_idx]
            edge_hem = V_hem[:, edge_idx]
            full_edge = np.vstack([edge_hem[:-1], edge_body])
            edge_nrm = np.vstack([grid_normals(V_hem)[:-1, edge_idx], N[:, edge_idx]])
            # Zipper fabric tape backing
            tape_in = full_edge + edge_nrm * 0.6 + np.array([sgn * -3.5, 0., 0.])
            tape_out = full_edge + edge_nrm * 0.8 + np.array([sgn * 2.5, 0., 0.])
            Vt = np.stack([tape_in, tape_out], axis=1)
            panel(f'拉链织带 · {side_lbl}', Vt, self.zip_tape, 1, '06  夹克配饰与拉链', thickness=0.9)
            # Fine metallic zipper teeth beads running continuously down the edge
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(full_edge, axis=0), axis=1))]
            s_teeth = np.arange(8.0, arc[-1] - 8.0, 3.6)
            tooth_pts = xyz(*[np.interp(s_teeth, arc, full_edge[:, j]) for j in range(3)])
            tooth_nrm = xyz(*[np.interp(s_teeth, arc, edge_nrm[:, j]) for j in range(3)])
            tooth_segs = []
            for p, nn in zip(tooth_pts, tooth_nrm):
                p0 = p + nn * 1.45 + np.array([-sgn * 1.4, 0., 0.3])
                p1 = p + nn * 1.45 + np.array([sgn * 1.6, 0., 0.3])
                tooth_segs.append(np.array([p0, p1]))
            tubes(f'金属拉链齿 · {side_lbl}', tooth_segs, 0.85, self.zip_metal, '06  夹克配饰与拉链')
            running(f'前襟压线 · {side_lbl}', [full_edge + edge_nrm * 1.0 + np.array([sgn * 5.0, 0., 0.])], self.yarn_jk, .19, 2.8)

        # Brushed metal zipper slider + pull tab at bottom of viewer-right front edge (matching stu-job-sprint.png!)
        p_bot = V_hem[1, 0] + grid_normals(V_hem)[1, 0] * 2.2
        ellipsoid('金属拉链滑块', p_bot + np.array([-1.0, 4.0, 1.5]), [3.6, 5.8, 2.4], self.zip_metal, '06  夹克配饰与拉链', 18, 12)
        pull_path = np.array([
            p_bot + np.array([-1.0, 1.0, 3.5]),
            p_bot + np.array([-0.6, -12.0, 4.2]),
            p_bot + np.array([-0.4, -22.0, 3.8]),
        ])
        tubes('金属拉链拉片', [pull_path], 2.2, self.zip_metal, '06  夹克配饰与拉链')

        # Two crisp razor-straight slanted welt pockets via bilinear interpolation on V (zero jagged staircase!)
        def bilerp(G, rf, cf):
            r0 = np.floor(rf).astype(int)
            c0 = np.floor(cf).astype(int)
            dr = (rf - r0)[:, None]
            dc = (cf - c0)[:, None]
            return ((1 - dr) * (1 - dc) * G[r0, c0] + (1 - dr) * dc * G[r0, c0 + 1] +
                    dr * (1 - dc) * G[r0 + 1, c0] + dr * dc * G[r0 + 1, c0 + 1])

        for side_lbl, c_lo, c_hi in [('右', 14.0, 27.0), ('左', float(V.shape[1] - 28), float(V.shape[1] - 15))]:
            r0, r1 = 18.0, 48.0
            t_w = np.linspace(0., 1., 28)
            rf = r0 + t_w * (r1 - r0)
            cf = (c_lo + t_w * (c_hi - c_lo)) if side_lbl == '右' else (c_hi - t_w * (c_hi - c_lo))
            p_line = bilerp(V, rf, cf)
            n_line = bilerp(N, rf, cf)
            n_line /= np.maximum(np.linalg.norm(n_line, axis=-1, keepdims=True), 1e-8)
            Vw = np.stack([
                p_line + n_line * 0.9 + np.array([0., -5.5, 0.]),
                p_line + n_line * 2.4,
                p_line + n_line * 0.9 + np.array([0., 5.5, 0.]),
            ], axis=1)
            panel(f'夹克斜插袋嵌线 · {side_lbl}', Vw, self.jk, 1, col, thickness=1.3)
            running(f'斜插袋压线 · {side_lbl}', [p_line + n_line * 2.7], self.yarn_jk, .18, 2.6)

    def sleeves(self):
        col = '05  炭黑哈灵顿夹克'
        for side in (-1, 1):
            V = self.sim['sleeve_L' if side > 0 else 'sleeve_R'].copy()
            V[:, -1] = V[:, 0]
            panel('夹克袖管 · ' + ('左' if side > 0 else '右'), V, self.jk, 2, col, thickness=1.85, ring=True)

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
            panel('夹克罗纹袖口 · ' + ('左' if side > 0 else '右'), Vc, self.jk_rib, 2, col, thickness=2.2, uv=uv_c, ring=True)


def build():
    ens = HarringtonEnsemble()
    ens.inner_polo()
    ens.harrington_jacket()
    ens.sleeves()
