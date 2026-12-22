"""Su's sage-green 380gsm brushed French-terry zip stand-collar sweatshirt & crisp white inner crew T-shirt.
Uses NVIDIA Warp GPU-solved jacket & sleeve surfaces with real 3D metallic zipper teeth/pull,
2x2 ribbed cuffs/hem, fold-over stand collar, and slanted welt pockets."""
from surface import *
from numpy import sin, cos, pi


def xyz(*a):
    return np.stack(np.broadcast_arrays(*a), -1)


def bell(x, s):
    return np.exp(-(x / s) ** 2)


def smooth(t):
    h = np.clip(t, 0, 1)
    return h * h * (3. - 2 * h)


def sp(x, k):
    return np.sign(x) * np.abs(x) ** k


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


def wave(g, v, scale, x, y, direction='X', dist=.22):
    a = g.node('TexWave', x, y)
    a.wave_type = 'BANDS'
    a.bands_direction = direction
    a.wave_profile = 'SIN'
    g.link(v, a, 0)
    a.inputs['Scale'].default_value = scale
    a.inputs['Distortion'].default_value = dist
    a.inputs['Detail Scale'].default_value = 70.
    return a.outputs[0]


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


def fleece_mat(name, base, heather=False, ribbed=False, style=None):
    """Studio-grade matte 380gsm washed French-terry fleece / 2x2 ribbed knit / crisp white cotton tee."""
    st = style if style is not None else ('rib_2x2' if ribbed else 'french_terry')
    return upper_garment_material(Graph, lin, wave, st, name, base)


def panel(name, V, mat, sub=1, col='05  鼠尾草绿卫衣 · 裁片', thickness=1.25, across=False, flip=False, uv=None):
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


def running(name, chain, mat, r=.18, pitch=3.4):
    lines = []
    for v in chain:
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
        if length[-1] <= pitch:
            continue
        s = np.arange(0, length[-1] - pitch, pitch)[:, None] + np.linspace(.0, .80 * pitch, 4)[None, :]
        pts = xyz(*[np.interp(s, length, v[:, j]) for j in range(3)])
        lines.extend(pts)
    if lines:
        return tubes(name, lines, r, mat, '06  拉链与明线')


class Sweatshirt:
    def __init__(self):
        self.sage = fleece_mat('重磅卫衣 · 鼠尾草绿', [.488, .578, .506], heather=False, ribbed=False)
        self.sage_rib = fleece_mat('卫衣罗纹 · 鼠尾草绿', [.465, .552, .482], heather=False, ribbed=True)
        self.tee = fleece_mat('纯白圆领内搭T恤', [.938, .942, .948], style='oxford_white')
        self.tee_rib = fleece_mat('白T圆领罗纹', [.928, .932, .938], ribbed=True)
        self.tape = material('拉链织带 · 深鼠尾草', [.38, .45, .395], .82, sheen=.40)
        self.metal = material('金属拉链 · 复古银灰', [.54, .56, .55], .28, metal=.92, spec=.62)
        self.yarn = material('卫衣车线 · 鼠尾草', [.54, .63, .56], .76, sheen=.38)
        self.col_trim = '06  拉链与明线'

        self.sim = dict(np.load(W / 'cloth_sim_result.npz'))
        V = self.sim['jacket_V']
        self.jkt_V = V
        self.jkt_N = grid_normals(V)
        self.front_V = np.concatenate([V[:, 135:-1], V[:, :46]], axis=1)
        self.front_N = np.concatenate([self.jkt_N[:, 135:-1], self.jkt_N[:, :46]], axis=1)
        self.front_H, self.front_W = self.front_V.shape[:2]

    def _bilerp(self, arr, r, c):
        H, W = arr.shape[:2]
        rf = np.clip(r, 0., H - 1.0001)
        cf = np.clip(c, 0., W - 1.0001)
        r0 = rf.astype(int)
        c0 = cf.astype(int)
        fr = (rf - r0)[..., None]
        fc = (cf - c0)[..., None]
        a = arr[r0, c0] * (1. - fc) + arr[r0, c0 + 1] * fc
        b = arr[r0 + 1, c0] * (1. - fc) + arr[r0 + 1, c0 + 1] * fc
        return a * (1. - fr) + b * fr

    def inner_tee(self):
        # Crisp white combed-cotton crew-neck T-shirt pre-sampled from Su's lean body (100% outside skin, cleanly framed in half-zip V!)
        V_t = self.sim['tee_V']
        N_t = grid_normals(V_t)
        panel('纯白内搭T恤', V_t, self.tee, 2, '05  鼠尾草绿卫衣 · 裁片', thickness=1.05)
        # Ribbed 1x1 crew-neck collar binding band flush along top 14mm of white T-shirt
        top_strip = V_t[-7:, :, :].copy()
        top_nrm = N_t[-7:, :, :]
        _, ub = np.meshgrid(np.linspace(0., 1., top_strip.shape[1]), np.linspace(0., 1., top_strip.shape[0]))
        Vb = top_strip + top_nrm * (0.6 + 1.2 * sin(ub * pi))[:, :, None]
        panel('白T罗纹领边', Vb, self.tee_rib, 2, '05  鼠尾草绿卫衣 · 裁片', thickness=1.6)

    def body(self):
        # 1. Physically simulated French-terry sweatshirt body
        V = self.jkt_V
        N = self.jkt_N
        t_eff = self.sim['jacket_t']
        y_rest = self.sim['jacket_y']
        uv = xyz(t_eff * 155., y_rest)
        panel('卫衣衣身 · 重磅毛圈', V, self.sage, 2, '05  鼠尾草绿卫衣 · 裁片', thickness=1.65, uv=uv)

        # 2. 2x2 Ribbed elastic waist hem band tapering snugly inward!
        r_hem, u_hem = np.meshgrid(np.linspace(0., 1., 181), np.linspace(0., 1., 16))
        base_ring = V[0]  # (181, 3) at y ~ 816
        taper_x = 1.016 - 0.016 * u_hem
        rear_w = smooth((-base_ring[None, :, 2] - 10.0) / 55.0)
        taper_z = 1.010 - 0.010 * u_hem * (1.0 - rear_w)
        cx_r = 5.0
        V_hem = np.empty((16, 181, 3), float)
        V_hem[..., 0] = cx_r + (base_ring[None, :, 0] - cx_r) * taper_x
        V_hem[..., 1] = base_ring[None, :, 1] - 44.0 * (1. - u_hem)
        V_hem[..., 2] = base_ring[None, :, 2] * taper_z - 6.5 * (1. - u_hem) * rear_w
        V_hem[:, -1] = V_hem[:, 0]
        uv_h = xyz(np.broadcast_to(np.linspace(0., 980., 181)[None, :], (16, 181)),
                   np.broadcast_to(np.linspace(0., 44., 16)[:, None], (16, 181)))
        panel('卫衣罗纹下摆', V_hem, self.sage_rib, 2, '05  鼠尾草绿卫衣 · 裁片', thickness=1.9, uv=uv_h)
        running('下摆双针压线', [V[1] + N[1] * .85, V[2] + N[2] * .85], self.yarn, .20, 2.8)

        # 3. Authentic WIDE FOLDED-OPEN Half-Zip Sweatshirt Collar (matching stu-freshman-explore.png!):
        #    Rises briefly around the neck crease then FOLDS WIDE OPEN & FLAT OUTWARD onto her shoulders/clavicles
        #    (ZERO stiff vertical chimney!), exposing her crisp white crew-neck T-shirt cleanly!
        open_idx = np.where(V[:, 0, 1] >= 1208.0)[0]
        r_edge = V[open_idx, -1]       # right V-opening going up (x < 5)
        n_edge = V[-1, ::-1]           # rear/side neck going from right (-X) around back (-Z) to left (+X)
        l_edge = V[open_idx[::-1], 0]  # left V-opening going down (x > 5)
        raw_path = np.vstack([r_edge, n_edge[1:-1], l_edge])
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(raw_path, axis=0), axis=1))]
        s_grid = np.linspace(0., arc[-1], 145)
        neck_path = np.column_stack([np.interp(s_grid, arc, raw_path[:, j]) for j in range(3)])
        for _ in range(20):
            neck_path[1:-1] = .5 * neck_path[1:-1] + .25 * (neck_path[:-2] + neck_path[2:])
        cx_n = float(0.5 * (n_edge[:, 0].min() + n_edge[:, 0].max()))
        cz_n = float(0.5 * (n_edge[:, 2].min() + n_edge[:, 2].max()))
        dx_n = neck_path[:, 0] - cx_n
        dz_n = neck_path[:, 2] - cz_n
        r_n = np.maximum(np.hypot(dx_n, dz_n), 1e-4)
        out_x = dx_n / r_n
        out_z = dz_n / r_n
        end_dist = np.minimum(s_grid, arc[-1] - s_grid)
        tip_taper = smooth(end_dist / 52.0)
        front_w = smooth((out_z + 0.15) / 0.85)
        # u_c in [-0.24, 1.0]: negative tucks flush inside snug neck seam; 0..0.32 rises gently (+13mm); 0.32..1.0 FOLDS OUTWARD & DOWN onto shoulders!
        u_c = np.linspace(-0.24, 1.0, 24)[:, None]
        u_pos = np.maximum(u_c, 0.0)
        u_neg = np.minimum(u_c, 0.0)
        rise_h = (13.0 - 4.0 * front_w) * tip_taper
        fold_down = (32.0 + 16.0 * front_w) * tip_taper
        flare_out = (24.0 + 34.0 * front_w) * tip_taper
        h_off = (rise_h[None, :] * sin(np.clip(u_pos / 0.34, 0.0, 1.0) * pi * 0.5)
                 - fold_down[None, :] * smooth((u_pos - 0.28) / 0.72)
                 + 24.0 * u_neg * tip_taper[None, :])
        r_off = flare_out[None, :] * smooth((u_pos - 0.18) / 0.82) + 2.0 * u_neg * tip_taper[None, :]
        Vc = np.empty((24, 145, 3), float)
        Vc[..., 0] = neck_path[None, :, 0] + out_x[None, :] * r_off
        Vc[..., 1] = neck_path[None, :, 1] + h_off
        Vc[..., 2] = neck_path[None, :, 2] + out_z[None, :] * r_off
        panel('立领翻折', Vc, self.sage, 2, '05  鼠尾草绿卫衣 · 裁片', thickness=3.0, across=True)
        running('立领压线', [Vc[-2] + xyz(out_x * .6, .7, out_z * .6)], self.yarn, .20, 2.8)
        tubes('领口金属拉链边·右', [Vc[-1, :36] + [0., .3, 1.3]], 1.05, self.metal, self.col_trim)
        tubes('领口金属拉链边·左', [Vc[-1, -36:] + [0., .3, 1.3]], 1.05, self.metal, self.col_trim)

        # 4. Full-length 3D Center Front Zipper (woven tape + interlocking metallic teeth + sculpted slider & pull tab!)
        closed_rows = np.where(V[:, 0, 1] <= 1210.0)[0]
        spine_jkt = V[closed_rows, 0]
        spine_nrm = N[closed_rows, 0]
        spine_hem = V_hem[:, 0]
        spine_all = np.vstack([spine_hem, spine_jkt])
        nrm_all = np.vstack([np.broadcast_to(spine_nrm[0], spine_hem.shape), spine_nrm])
        # Sort cleanly bottom-to-top
        order = np.argsort(spine_all[:, 1])
        spine_all = spine_all[order]
        nrm_all = nrm_all[order]

        # Woven zipper tape flanking left & right of metallic teeth
        u_zt, v_zt = np.meshgrid(np.linspace(-1., 1., 7), np.linspace(0., 1., len(spine_all)))
        lat = np.cross(np.array([0., 1., 0.]), nrm_all)
        lat /= np.maximum(np.linalg.norm(lat, axis=-1, keepdims=True), 1e-8)
        V_tape = spine_all[:, None, :] + lat[:, None, :] * (u_zt * 5.8)[..., None] + nrm_all[:, None, :] * (1.25 + .25 * cos(u_zt * pi))[..., None]
        panel('门襟拉链织带', V_tape, self.tape, 1, self.col_trim, thickness=.45)

        # Twin metallic zipper tooth rails + periodic interlocking 3D metal teeth bumps
        for se in (-1, 1):
            rail = spine_all + lat * (se * 1.45) + nrm_all * 2.15
            tubes('金属拉链轨', [rail], .95, self.metal, self.col_trim)
        # Individual 3D interlocking zipper teeth along the spine (every 3.4 mm -> ~135 teeth!)
        y_teeth = np.arange(spine_all[1, 1], spine_all[-1, 1] - 2.0, 3.4)
        teeth_paths = []
        for idx_t, yt in enumerate(y_teeth):
            pt_t = np.array([np.interp(yt, spine_all[:, 1], spine_all[:, j]) for j in range(3)])
            nr_t = np.array([np.interp(yt, spine_all[:, 1], nrm_all[:, j]) for j in range(3)])
            nr_t /= np.linalg.norm(nr_t)
            lt_t = np.cross([0., 1., 0.], nr_t)
            lt_t /= np.linalg.norm(lt_t)
            p_l = pt_t - lt_t * 2.1 + nr_t * 2.35
            p_r = pt_t + lt_t * 2.1 + nr_t * 2.35
            teeth_paths.append(np.vstack([p_l, p_r]))
        tubes('金属拉链齿', teeth_paths, .72, self.metal, self.col_trim)

        # Sculpted 3D Metallic Zipper Slider Body & Dangling Pull Tab right at V-neck apex (y ~ 1236)!
        p_sl = spine_all[-1] + nrm_all[-1] * 3.2
        ellipsoid('金属拉链头', p_sl, [3.8, 6.2, 2.8], self.metal, self.col_trim, 18, 12)
        # Pull tab hanging cleanly down 16 mm in front of the slider
        up_p, vp_p = np.meshgrid(np.linspace(-1., 1., 9), np.linspace(0., 1., 14))
        w_tab = 2.8 + 1.1 * sin(vp_p * pi)
        V_tab = p_sl + xyz(w_tab * up_p, -4.0 - 16.5 * vp_p, 2.8 + 1.8 * vp_p + .5 * cos(up_p * pi))
        panel('金属拉链拉片', V_tab, self.metal, 1, self.col_trim, thickness=1.2)
        running('门襟双侧压线', [spine_all + lat * 7.8 + nrm_all * 1.1, spine_all - lat * 7.8 + nrm_all * 1.1], self.yarn, .20, 2.8)

        # 5. Two Slanted Recessed Welt Front Pockets (native grid-space sampling -> 100% flush, zero foldback!)
        mid_r = int(np.argmin(np.abs(self.front_V[:, 45, 1] - 935.)))
        xs_row = self.front_V[mid_r, :, 0]
        for s in (-1, 1):
            x_in = 5.0 + s * 76.0
            x_out = 5.0 + s * 116.0
            c_a = float(np.interp(min(x_in, x_out), xs_row, np.arange(self.front_W)))
            c_b = float(np.interp(max(x_in, x_out), xs_row, np.arange(self.front_W)))
            c_lo, c_hi = (c_a, c_b) if s > 0 else (c_b, c_a)
            mid_c = int(round(.5 * (c_lo + c_hi)))
            ys_col = self.front_V[:, mid_c, 1]
            r_bot = float(np.interp(846., ys_col, np.arange(self.front_H)))
            r_top = float(np.interp(1002., ys_col, np.arange(self.front_H)))
            # Slanted welt strip (~15 mm wide, tilted 12 deg outward as it goes up)
            u_w, v_w = np.meshgrid(np.linspace(0., 1., 10), np.linspace(0., 1., 34))
            c_p = c_lo + (c_hi - c_lo) * (0.28 * u_w + 0.65 * v_w)
            r_p = r_bot + (r_top - r_bot) * v_w
            Pw = self._bilerp(self.front_V, r_p, c_p)
            Nw = self._bilerp(self.front_N, r_p, c_p)
            Nw /= np.maximum(np.linalg.norm(Nw, axis=-1, keepdims=True), 1e-8)
            welt_lift = 1.65 + 1.15 * sin(u_w * pi)
            Vw = Pw + Nw * welt_lift[..., None]
            panel('斜插袋口贴边', Vw, self.sage, 2, '05  鼠尾草绿卫衣 · 裁片', thickness=1.4, flip=s < 0)
            # Subtle dark recessed pocket slit right behind the outer welt edge
            slit = Pw[:, -1] + Nw[:, -1] * .85
            tubes('斜插袋口暗缝', [slit], .75, self.tape, self.col_trim)
            running('斜插袋明线', [Vw[:, 1] + Nw[:, 1] * .85, Vw[:, -2] + Nw[:, -2] * .85], self.yarn, .19, 2.6)

    def arms(self):
        for s in (-1, 1):
            V = self.sim['sleeve_L' if s > 0 else 'sleeve_R'].copy()
            V[:, -1] = V[:, 0]
            panel('卫衣袖身 · 落肩褶', V, self.sage, 2, '05  鼠尾草绿卫衣 · 裁片', thickness=1.55)
            # 2x2 Ribbed elastic wrist cuff seamlessly joined to sleeve bottom V[0]
            base_c = V[0]  # (89, 3) at y ~ 842
            cx_c = float(base_c[:, 0].mean())
            cz_c = float(base_c[:, 2].mean())
            _, uc = np.meshgrid(np.linspace(0., 1., 89), np.linspace(0., 1., 16))
            taper_w = 0.78 + 0.22 * uc  # hugs wrist snugly!
            Vc = np.empty((16, 89, 3), float)
            Vc[..., 0] = cx_c + (base_c[None, :, 0] - cx_c) * taper_w
            Vc[..., 1] = base_c[None, :, 1] - 44.0 * (1. - uc)
            Vc[..., 2] = cz_c + (base_c[None, :, 2] - cz_c) * taper_w
            Vc[:, -1] = Vc[:, 0]
            uv_c = xyz(np.broadcast_to(np.linspace(0., 220., 89)[None, :], (16, 89)),
                       np.broadcast_to(np.linspace(0., 44., 16)[:, None], (16, 89)))
            panel('卫衣罗纹袖口', Vc, self.sage_rib, 2, '05  鼠尾草绿卫衣 · 裁片', thickness=1.85, uv=uv_c)


def build():
    for ob in list(bpy.context.scene.objects):
        if ob.name.startswith(('Apparel.', 'Sleeve.', 'Seams.')):
            bpy.data.objects.remove(ob, do_unlink=True)
    sw = Sweatshirt()
    sw.inner_tee()
    sw.body()
    sw.arms()
