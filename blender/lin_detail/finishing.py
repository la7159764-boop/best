"""Lin's sculpted masculine hands (10 natural matte nails), dark charcoal straight utility cargo trousers
(with 3D bellows side flap pockets & topstitching), and white/cool-gray retro low-top campus sneakers."""
from tailor import *
from surface import *


def mix(a, b, t):
    return np.asarray(a) * (1. - t[..., None]) + np.asarray(b) * t[..., None]


def flesh():
    g = Graph('手部 · 男性皮纹与指节血色')
    vec = g.node('TexCoord', -1260, -146).outputs['Object']
    c = g.attrib('Dermis', -795, 586)
    pores = g.node('TexVoronoi', -1020, -560, '皮丘微网')
    g.link(vec, pores, 0)
    pores.feature = 'DISTANCE_TO_EDGE'
    pores.inputs['Scale'].default_value = 880.
    p_ramp = g.ramp(pores.outputs[0], [(0., (.15, .15, .15, 1)), (.14, (.65, .65, .65, 1)), (.48, (.95, .95, .95, 1))], -740, -560)
    micro = g.noise(vec, 1900, -664, -310, 3.4)
    fine_crease = g.noise(vec, 340, -753, -90, 4.5)
    n = g.noise(vec, 42., -753, 110, 4.)
    pigment = g.ramp(n, [(.18, (.84, .78, .75, 1)), (.84, (1.09, 1.04, 1.01, 1))], -416, 120)
    tone = g.mix(c, pigment, .44, 66, 531, 'MULTIPLY')
    h_micro = g.mix(p_ramp, micro, .38, -420, -420)
    b1 = g.bump(fine_crease, .00034, .22, -243, -180)
    b = g.bump(h_micro, .00019, .54, 86, -142, b1)
    r_var = g.op(g.op(n, .24, 'MULTIPLY', -320, 250), .35, 'ADD', -80, 250)
    bs = g.bs(tone, r_var, sub=.25, scale=.00135, spec=.28, coat=.03, bump=b)
    bs.inputs['Coat Roughness'].default_value = .28
    return g.mat


def nail_shader():
    g = Graph('半透明指甲板')
    uv = g.node('UVMap', -1180, 320)
    uv.uv_map = 'Cut'
    sep = g.node('SeparateXYZ', -960, 320)
    g.link(uv.outputs[0], sep, 0)
    t_len = g.op(sep.outputs['Y'], 105., 'MULTIPLY', -740, 380)
    col = g.ramp(t_len, [(0.0, lin([.92, .86, .82])), (.14, lin([.88, .73, .69])), (.74, lin([.85, .66, .62])),
                         (.88, lin([.91, .81, .77])), (1.0, lin([.88, .75, .70]))], -460, 420)
    ridge = g.node('TexWave', -740, -120)
    ridge.wave_type = 'BANDS'
    ridge.bands_direction = 'X'
    g.link(uv.outputs[0], ridge, 0)
    ridge.inputs['Scale'].default_value = 1400.
    ridge.inputs['Distortion'].default_value = .35
    b = g.bump(ridge.outputs[0], .000045, .16, -220, -120)
    bs = g.bs(col, .28, spec=.40, sub=.22, scale=.00065, coat=.28, bump=b)
    bs.inputs['Coat Roughness'].default_value = .18
    return g.mat


def hands():
    base = np.load(HERE / 'palms.npz')
    flesh_mat = flesh()
    keratin = nail_shader()
    for side in [-1, 1]:
        P = base['P'].copy()
        Q = base['Q'].copy()
        J = base['j']
        for f in range(1, 5):
            tail = J[f, -1]
            d0 = J[f, -2] - tail
            d0 /= np.linalg.norm(d0)
            dif = P - tail
            dist = dif @ d0
            off = dif - dist[:, None] * d0
            factor = smooth((22 - dist) / 12.) * smooth((10. - np.linalg.norm(off, axis=1)) / 3.4) * smooth((dist + 4.5) / 3.8)
            P += off * factor[:, None] * [.28, .14, .10]
            P[:, 1] -= .42 * factor
        x, y, z = P.T.copy()
        wrist = smooth((y + 36.) / 34.)
        # Scaled ~1.08x for 1.755 m male hand proportions, aligned to sweatshirt cuffs (C = 254 mm, cuff bottom y = 856 mm)
        xx = (x * 1.16 + .16 * z + 2.2 + 5.0 * smooth((-y - 31) / 49.) + 2.6 * bell(y + 64, 29))
        xx += 3.0 * bell(y + 109, 19) * smooth((z + 15) / 24)
        zz = (z * .96 - .34 * x)
        xx += wrist * 4.0
        X = 5.0 + side * (248. + xx)
        Y = 874. + y * 1.00 - 13.0 * bell(z - 67., 13.) * smooth((-y - 36) / 32)
        Z = 12.0 + zz - .08 * y
        V = xyz(X, Y, Z)
        V[:, 0] += side * 4.0 * bell(z - 44, 8.5) * smooth((-y - 81) / 54.)
        V[:, 2] -= 3.8 * bell(z + 32, 7.9) * smooth((-y - 68) / 45.)
        if side < 0:
            Q = Q[:, ::-1]
        hand = mesh('掌指 · ' + ('左' if side > 0 else '右'), V, Q, flesh_mat, '08  手与指甲', 2)
        a = np.clip((x + 11.) / 20., 0., 1.)
        hot = bell(y + 87, 8) + .68 * bell(y + 111., 5.5) + .52 * bell(y + 139., 6.8)
        col = mix([.805, .622, .515], [.765, .572, .475], .30 + .28 * a)
        col = mix(col, [.795, .505, .455], np.clip(.48 * hot + .40 * bell(y + 152, 9.5), 0, 1))
        col = mix(col, [.725, .535, .445], .30 * wrist)
        for j in range(5):
            tip = J[j, -1]
            delta = J[j, -2] - tip
            delta /= np.linalg.norm(delta)
            offset = P - tip
            orient = np.array([.68, 0, .74]) if j == 0 else np.array([1., .0, -.077])
            width = np.cross(delta, orient)
            width /= np.linalg.norm(width)
            span = offset @ width
            nail = smooth((4.9 - np.abs(span)) / .9) * smooth(((offset @ delta) - 1.35) / .95) * smooth((12.0 - offset @ delta) / 1.35)
            nail *= smooth(((offset @ orient) - .65) / 2.6) * smooth((16 - np.linalg.norm(offset, axis=1)) / 3.)
            cut = bell((offset @ delta) - 20.1, 1.05) * smooth((9.1 - abs(span)) / 2.18) * smooth(((offset @ orient) - .6) / 2.)
            col = mix(col, [.68, .42, .35], .22 * cut)
            col = mix(col, [.85, .66, .61], nail)
        point_color(hand.data, 'Dermis', lin(col))

        from mathutils.bvhtree import BVHTree
        tree = BVHTree.FromObject(hand, bpy.context.evaluated_depsgraph_get())
        for k in range(5):
            A = J[k, -1]
            direction = J[k, -2] - A
            direction /= np.linalg.norm(direction)
            pi0 = P - A
            sel = np.where((np.linalg.norm(pi0, axis=1) < 15) & (pi0 @ direction > -1))[0]
            affine = np.linalg.lstsq(np.c_[P[sel], np.ones(len(sel))], V[sel], rcond=None)[0]
            expected = np.array([.55, 0, .826]) if k == 0 else np.array([1., 0., -.07])
            across = np.cross(direction, expected)
            across /= np.linalg.norm(across)
            out = np.cross(across, direction)
            wn = out @ affine[:3]
            wn /= np.linalg.norm(wn)
            ray = Vector(to_blender(wn) * 1000.)
            u, t = np.meshgrid(np.linspace(-1, 1, 13), np.linspace(.0, 1., 19))
            size = [4.15, 3.48, 3.65, 3.42, 2.92][k]
            s0 = size * (.97 - .30 * (2 * t - 1) ** 4) * u
            h0 = 1.85 + t * (9.6 if k != 4 else 8.0) + .72 * u * u * (1 - 2.15 * t)
            if k == 0:
                h0 += 1.05
            local_p = A + across * s0[..., None] + direction * h0[..., None]
            guess = local_p @ affine[:3] + affine[3]
            result = []
            for p, a0, b0 in zip(guess.reshape(-1, 3), u.ravel(), t.ravel()):
                pos, n, _, _ = tree.ray_cast(Vector(to_blender(p)) + ray * .011, -ray, .019)
                if pos is None:
                    break
                pos += n * (.000055 + .000145 * (1. - a0 * a0) * sin(b0 * pi))
                result.append([pos.x * 1000, pos.z * 1000, -pos.y * 1000])
            if len(result) == u.size:
                panel('甲面 · ' + str(k + 1), np.array(result).reshape(*u.shape, 3), keratin, 1, '08  手与指甲', .055, flip=side < 0)


def cargo_twill_mat():
    """Washed 11oz dark charcoal-gray cotton twill utility cargo fabric (#3B4048) — layered matte weave, zero plastic sheen."""
    import sys
    if str(HERE.parent) not in sys.path:
        sys.path.insert(0, str(HERE.parent))
    from common_rig import woven_trouser_material
    return woven_trouser_material(Graph, lin, wave, 'cargo_twill', '深灰休闲工装布 · 11oz立体斜纹', [.232, .252, .284])


def cargo_trousers():
    mat = cargo_twill_mat()
    stitch = material('工装裤明线 · 深炭灰', [.34, .36, .40], .68, sheen=.35)
    col = '07  深灰直筒工装长裤'
    sim = dict(np.load(W / 'cloth_sim_result.npz'))

    for side in [-1, 1]:
        s = side
        K = '左工装裤管' if side < 0 else '右工装裤管'
        V = sim['pant_L' if side < 0 else 'pant_R'].copy()
        V[:, -1] = V[:, 0]
        N = grid_normals(V)
        panel(K, V, mat, 2, col, 1.55, flip=s < 0)
        # Double-needle outseam & hem lockstitch
        running('工装裤侧缝双明线', [V[:, 58] + N[:, 58] * .85, V[:, 57] + N[:, 57] * .85], stitch, .20, 3.0)
        running('工装裤脚锁边线', [V[3] + N[3] * .90, V[4] + N[4] * .90], stitch, .20, 2.8)

        # Sculpted 3D Bellows Side Cargo Pocket + Top Flap on outer thigh (rows y ~ 530..705, cols centered on outer seam ~58)!
        # Sample directly in native (row, col) grid space of V -> 100% flush with zero foldback!
        ys_col = V[:, 58, 1]
        r_lo = int(np.argmin(np.abs(ys_col - 535.)))
        r_hi = int(np.argmin(np.abs(ys_col - 695.)))
        c_lo, c_hi = 43, 73
        Vp = V[r_lo:r_hi + 1, c_lo:c_hi + 1].copy()
        Np = N[r_lo:r_hi + 1, c_lo:c_hi + 1].copy()
        hp, wp = Vp.shape[:2]
        uu, vv = np.meshgrid(np.linspace(0., 1., wp), np.linspace(0., 1., hp))
        # Bellows depth pops cleanly 12mm outward across pocket face, tapering flush to seams at edges!
        edge_u = smooth(uu / .12) * smooth((1. - uu) / .12)
        edge_v = smooth(vv / .10) * smooth((1. - vv) / .10)
        bellow = 11.5 * edge_u * edge_v + 1.8 * np.sin(uu * 3. * pi) ** 2 * edge_u * edge_v
        Vp += Np * (1.6 + bellow)[..., None]
        panel('工装侧风琴袋 · ' + ('左' if side < 0 else '右'), Vp, mat, 2, col, 1.5, flip=s < 0)

        # Structured Cargo Pocket Top Flap overhanging the upper 28% of the bellows pocket!
        rf_lo = int(r_lo + (r_hi - r_lo) * 0.72)
        rf_hi = int(r_hi + 4)
        Vf = V[rf_lo:rf_hi + 1, c_lo - 1:c_hi + 2].copy()
        Nf = N[rf_lo:rf_hi + 1, c_lo - 1:c_hi + 2].copy()
        hf, wf = Vf.shape[:2]
        uf_g, vf_g = np.meshgrid(np.linspace(0., 1., wf), np.linspace(0., 1., hf))
        flap_lift = 13.5 * smooth((1. - vf_g) / .45) * smooth(uf_g / .10) * smooth((1. - uf_g) / .10)
        Vf += Nf * (2.2 + flap_lift)[..., None]
        panel('工装侧袋盖 · ' + ('左' if side < 0 else '右'), Vf, mat, 2, col, 1.7, flip=s < 0)
        running('工装袋盖压线', [Vf[1] + Nf[1] * 1.1], stitch, .20, 2.8)


def leather_mat(name, base, rough=.38):
    g = Graph(name)
    v = g.node('TexCoord', -1260, 0).outputs['Object']
    grain = g.node('TexVoronoi', -960, -240, '牛皮微纹')
    g.link(v, grain, 0)
    grain.inputs['Scale'].default_value = 950.
    scuff = g.noise(v, 28., -960, 260, 3.4)
    ao = g.node('AmbientOcclusion', -640, 820)
    ao.samples = 10
    ao.inputs['Distance'].default_value = .015
    ao_fac = g.ramp(ao.outputs['AO'], [(.18, (.56, .57, .58, 1)), (.88, (1., 1., 1., 1))], -340, 820)
    c0 = g.ramp(scuff, [(.15, lin(np.array(base) * .95)), (.85, lin(np.array(base) * 1.03))], -420, 260)
    col = g.mix(c0, ao_fac, .74, 120, 420, 'MULTIPLY')
    b = g.bump(grain.outputs[0], .00014, .42, 100, -220)
    g.bs(col, rough, spec=.44, coat=.08, bump=b)
    g.mat.diffuse_color = lin(base)
    return g.mat


def suede_mat(name, base):
    g = Graph(name)
    v = g.node('TexCoord', -1260, 0).outputs['Object']
    nap = g.noise(v, 48., -860, 420, 4.0)
    fine = g.noise(v, 1800., -860, -180, 4.2)
    ao = g.node('AmbientOcclusion', -640, 820)
    ao.samples = 10
    ao.inputs['Distance'].default_value = .015
    ao_fac = g.ramp(ao.outputs['AO'], [(.18, (.54, .55, .56, 1)), (.88, (1., 1., 1., 1))], -340, 820)
    c0 = g.ramp(nap, [(.15, lin(np.array(base) * .90)), (.85, lin(np.array(base) * 1.08))], -440, 440)
    c1 = g.mix(c0, ao_fac, .78, 140, 520, 'MULTIPLY')
    b = g.bump(fine, .00024, .65, 100, -180)
    bs = g.bs(c1, .76, spec=.32, sheen=.80, bump=b)
    bs.inputs['Sheen Roughness'].default_value = .45
    g.mat.diffuse_color = lin(base)
    return g.mat


def shoelace_mat():
    g = Graph('扁平棉鞋带 · 白灰人字纹')
    uv = g.node('UVMap', -1400, 400)
    uv.uv_map = 'Cut'
    obj = g.node('TexCoord', -1400, -120).outputs['Object']
    r1 = g.node('VectorRotate', -1060, 540)
    r1.rotation_type = 'AXIS_ANGLE'
    g.link(uv.outputs[0], r1, 0)
    r1.inputs['Axis'].default_value = (0., 0., 1.)
    r1.inputs['Angle'].default_value = .62
    r2 = g.node('VectorRotate', -1060, 340)
    r2.rotation_type = 'AXIS_ANGLE'
    g.link(uv.outputs[0], r2, 0)
    r2.inputs['Axis'].default_value = (0., 0., 1.)
    r2.inputs['Angle'].default_value = -.62
    w1 = wave(g, r1.outputs[0], 480., -760, 540, 'X')
    w2 = wave(g, r2.outputs[0], 480., -760, 340, 'X')
    herring = g.mix(w1, w2, .5, -480, 440)
    fuzz = g.noise(obj, 2200., -760, -180, 3.8)
    ao = g.node('AmbientOcclusion', -680, 820)
    ao.samples = 10
    ao.inputs['Distance'].default_value = .012
    ao_fac = g.ramp(ao.outputs['AO'], [(.16, (.58, .59, .60, 1)), (.86, (1., 1., 1., 1))], -400, 820)
    col0 = g.ramp(herring, [(.12, lin([.84, .85, .87])), (.86, lin([.95, .96, .97]))], -220, 460)
    col = g.mix(col0, ao_fac, .74, 120, 540, 'MULTIPLY')
    b = g.bump(g.mix(herring, fuzz, .26, -320, -180), .00030, .70, 100, -180)
    bs = g.bs(col, .74, spec=.34, sheen=.78, bump=b)
    bs.inputs['Sheen Roughness'].default_value = .45
    return g.mat


def flat_ribbon(name, pts, up_vecs, width, thick, mat, col, n_ring=14):
    P = np.asarray(pts, float)
    U_in = np.broadcast_to(np.asarray(up_vecs, float), P.shape).copy()
    M = len(P)
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=-1, keepdims=True), 1e-8)
    B = np.cross(T, U_in)
    b_norm = np.linalg.norm(B, axis=-1, keepdims=True)
    bad = b_norm[:, 0] < 1e-4
    if np.any(bad):
        B[bad] = np.cross(T[bad], [1., 0., 0.])
        b_norm = np.linalg.norm(B, axis=-1, keepdims=True)
    B /= np.maximum(b_norm, 1e-8)
    U = np.cross(B, T)
    U /= np.maximum(np.linalg.norm(U, axis=-1, keepdims=True), 1e-8)
    th = np.linspace(0., 2. * pi, n_ring + 1)
    cx = .5 * width * sp(cos(th), .72)
    cy = .5 * thick * sp(sin(th), .78)
    V = P[:, None, :] + B[:, None, :] * cx[None, :, None] + U[:, None, :] * cy[None, :, None]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    uv = xyz(np.broadcast_to(arc[:, None], (M, n_ring + 1)), np.broadcast_to((th / (2. * pi) * width * 2.)[None, :], (M, n_ring + 1)))
    return panel(name, V, mat, 1, col, thickness=0., uv=uv)


def eyelet_grommet(name, center, normal, r_outer, r_inner, height, mat_ring, mat_hole, col):
    n = np.asarray(normal, float)
    n /= np.maximum(np.linalg.norm(n), 1e-8)
    ref = np.array([0., 0., 1.]) if abs(n[2]) < .85 else np.array([1., 0., 0.])
    e1 = np.cross(n, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    th, ph = np.meshgrid(np.linspace(0., 2. * pi, 25), np.linspace(0., 2. * pi, 13))
    rm = .5 * (r_outer + r_inner)
    rr = .5 * (r_outer - r_inner)
    rad = rm + rr * cos(ph)
    zz = .35 * height + .65 * height * sin(ph)
    V = center + (e1 * (rad * cos(th))[..., None] + e2 * (rad * sin(th))[..., None] + n * zz[..., None])
    panel(name, V, mat_ring, 1, col, thickness=0.)
    th_h, r_h = np.meshgrid(np.linspace(0., 2. * pi, 19), np.array([.001, 1.0]))
    Vh = center + (e1 * (r_inner * .98 * r_h * cos(th_h))[..., None] + e2 * (r_inner * .98 * r_h * sin(th_h))[..., None] - n * (.15 * height))
    panel(name + '·孔', Vh, mat_hole, 0, col, thickness=0.)


def shoes():
    """Trendy white & cool dove-gray retro low-top campus court sneakers (#D9DCE0) sized for 1.755 m male stature."""
    leath_w = leather_mat('头层牛皮 · 纯净冷白', (.895, .902, .912), .36)
    suede_g = suede_mat('复古麂皮拼接 · 鸽子浅灰', (.735, .748, .765))
    sole_w = leather_mat('硫化中底 · 雾白', (.875, .882, .892), .42)
    out_g = leather_mat('防滑橡胶大底 · 岩灰', (.525, .540, .565), .48)
    lace_m = shoelace_mat()
    eye_m = material('鞋眼圈 · 哑银', [.80, .82, .84], .28, metal=.76, spec=.58)
    aglet_m = material('鞋带头 · 岩灰', [.58, .60, .64], .28, metal=.70, spec=.56)
    hole_m = material('鞋眼暗孔', [.07, .08, .09], .88)
    lining = material('运动鞋内衬 · 浅灰网布', [.76, .78, .80], .78)
    stitch_m = material('运动鞋车线 · 浅灰白', [.88, .89, .91], .68, sheen=.38)
    derm = flesh()
    col = '09  白灰低帮校园运动鞋'

    for s in [-1, 1]:
        # Men's EU42.5 proportions (~275mm shoe length, stance +/- 102 mm)
        offset = -100.0 if s < 0 else 106.0
        a_yaw = .095 * s
        ca, sa = cos(a_yaw), sin(a_yaw)

        def local(x, y, z):
            return xyz(offset + x * ca + z * sa, y, z * ca - x * sa)

        def local_vec(vx, vy, vz):
            return xyz(vx * ca + vz * sa, vy, vz * ca - vx * sa)

        def last_section(z):
            return spline([
                [-60, .001, 27.0, 78.], [-53, 19.5, 26.8, 81.], [-40, 31.0, 26.5, 81.], [-18, 36.5, 26.0, 76.],
                [8, 38.5, 25.2, 72.], [38, 40.5, 24.4, 76.], [68, 43.8, 23.6, 81.], [98, 47.2, 23.0, 72.],
                [130, 49.5, 22.5, 62.], [160, 48.5, 22.2, 54.0], [182, 44.5, 22.8, 47.5],
                [198, 37.0, 23.6, 41.5], [208, 25.0, 24.6, 35.0], [214, 12.2, 25.6, 28.5], [216.5, .001, 26.0, 23.0]
            ], z)

        def upper_pt(u, z, lift=0.):
            w, h, t = last_section(z)
            xc = w * sp(sin(u), .84) - s * 2.5 * bell(z - 178., 42.)
            hh = h + (t - h) * np.maximum(0., cos(u)) ** (.54 + .16 * bell(z - 70., 74.))
            if np.any(lift):
                xc += lift * sin(u)
                hh += lift * np.maximum(0., cos(u))
            return local(xc, hh, z)

        def upper_nrm(u, z):
            du, dz = 1e-2, .5
            n = np.cross(upper_pt(u + du, z) - upper_pt(u - du, z), upper_pt(u, z + dz) - upper_pt(u, z - dz))
            n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
            return -n if np.mean(n[..., 1]) < 0 else n

        b_g, u_g = np.meshgrid(np.linspace(-pi / 2, pi / 2, 95), np.linspace(0., 1., 136))
        z_g = -60. + u_g * 276.5
        w_g, h_g, t_g = last_section(z_g)
        V_up = upper_pt(b_g, z_g)
        collar_dip = bell((z_g - 10.) / 35., 1.15) * smooth((np.abs(b_g) - .35) / .45)
        V_up[:, :, 1] -= collar_dip * 11.5
        V_up[-1, :, 1] = h_g[-1, :] + (t_g[-1, :] - h_g[-1, :]) * np.maximum(0., cos(b_g[-1, :])) ** .60 - 1.2
        panel('牛皮鞋面', V_up, leath_w, 2, col, 1.30)

        # Cool dove-gray suede toe mudguard + heel counter + classic retro court side stripes!
        bt, ut = np.meshgrid(np.linspace(-pi / 2, pi / 2, 75), np.linspace(0., 1., 28))
        z_mg0 = 148. + 34. * (cos(bt) ** 2.2)
        zt = z_mg0 + ut * (216.5 - z_mg0)
        V_mg = upper_pt(bt, zt, lift=1.35 * smooth(ut / .14) + .25)
        V_mg[-1, :, 1] = np.maximum(V_mg[-1, :, 1], 24.0)
        panel('鞋头灰麂皮包边', V_mg, suede_g, 2, col, .90)
        running('鞋头包边车线', [upper_pt(bt[0], z_mg0[0], lift=1.55)], stitch_m, .18, 2.5)

        bh, uh = np.meshgrid(np.linspace(-pi / 2, pi / 2, 65), np.linspace(0., 1., 26))
        z_hc = -59.5 + uh * (46.0 + 18.0 * np.abs(sin(bh)))
        V_hc = upper_pt(bh, z_hc, lift=1.25 * smooth((1. - uh) / .18) + .30)
        V_hc[:, :, 1] -= bell((z_hc - 10.) / 35., 1.15) * smooth((np.abs(bh) - .35) / .45) * 11.5
        panel('后跟灰麂皮', V_hc, suede_g, 2, col, .95)

        for se in (-1, 1):
            us, vs = np.meshgrid(np.linspace(0., 1., 11), np.linspace(0., 1., 28))
            zs = 112. - vs * 58. + us * 14.0
            bs = se * (.54 + .88 * vs)
            V_st = upper_pt(bs, zs, lift=1.55 + .35 * sin(us * pi))
            panel('侧帮灰麂皮撞色条', V_st, suede_g, 1, col, .85, flip=se < 0)

        # Clean rubber cupsole + slate-gray outsole
        th = np.linspace(0., 2. * pi, 201)
        ZZ = -60. + 138.25 * (1. - cos(th))
        ww, hh, _ = last_section(ZZ)
        X_perim = ww * np.tanh(sin(th) * 36.) - s * 2.5 * bell(ZZ - 178., 42.)
        toe_spring = 3.8 * smooth((ZZ - 174.) / 44.)
        out_prof = [(0., .001), (0., .98), (.16, 1.048), (.84, 1.052), (1., 1.038)]
        yo = np.array([p[0] for p in out_prof])[:, None]
        so = np.array([p[1] for p in out_prof])[:, None]
        V_out = local(X_perim * so, toe_spring + (6.8 - toe_spring) * yo, (ZZ - 76.) * so + 76.)
        panel('岩灰防滑大底', V_out, out_g, 1, col, 0., flip=True)

        cup_prof = [(0., 1.030), (.18, 1.054), (.75, 1.050), (.92, 1.028), (1., .985)]
        ye = np.array([p[0] for p in cup_prof])[:, None]
        se_p = np.array([p[1] for p in cup_prof])[:, None]
        V_cup = local(X_perim * se_p, 6.0 + (hh + 2.5 - 6.0) * ye, (ZZ - 76.) * se_p + 76.)
        panel('雾白硫化包边中底', V_cup, sole_w, 1, col, 0., flip=True)
        running('中底车缝线', [V_cup[-2] + local_vec(0., 0.2, 0.)], stitch_m, .22, 3.0)

        # Padded tongue + dove-gray suede eyestay + 24 metal eyelets + 3D woven shoelaces & bow
        ut_t, vt_t = np.meshgrid(np.linspace(-1., 1., 35), np.linspace(0., 1., 42))
        zt_t = 156. - vt_t * 118.
        w_t = 18.5 + 11.2 * smooth(vt_t / .70) - 3.8 * smooth((vt_t - .84) / .16)
        xt_t = w_t * ut_t - s * 1.6 * bell(zt_t - 162., 35.)
        _, _, t_tt = last_section(zt_t)
        yt_t = t_tt + 0.5 + 5.5 * smooth((vt_t - .56) / .44) - 4.2 * (ut_t ** 2) * (1. - .35 * smooth((vt_t - .75) / .25))
        zt_t = zt_t - 4.5 * (ut_t ** 2) * smooth((vt_t - .78) / .22)
        V_tongue = local(xt_t, yt_t, zt_t)
        panel('运动鞋舌', V_tongue, leath_w, 2, col, 3.0)

        eye_z_list = [142., 127., 112., 97., 82., 67.]
        eye_pts = {-1: [], 1: []}
        eye_nrms = {-1: [], 1: []}
        for se in (-1, 1):
            ue, ve = np.meshgrid(np.linspace(0., 1., 14), np.linspace(0., 1., 48))
            ze = 156. - ve * 100.
            b_in = se * (.22 + .18 * smooth(ve / .85))
            b_out = se * (.55 + .14 * smooth(ve / .85))
            be = b_in + (b_out - b_in) * ue
            Ve = upper_pt(be, ze, lift=1.70 + .50 * sin(ue * pi))
            Ve[:, :, 1] += 2.2 * smooth((ve - .55) / .45)
            panel('灰麂皮鞋眼片', Ve, suede_g, 2, col, 1.35, flip=se < 0)
            running('鞋眼片明线', [Ve[:, -2] + local_vec(se * .45, .65, 0)], stitch_m, .18, 2.4)
            for ze_i in eye_z_list:
                ve_i = (156. - ze_i) / 100.
                be_i = se * (.37 + .16 * smooth(ve_i / .85))
                pe = upper_pt(np.array(be_i), np.array(ze_i), lift=2.50)
                pe[1] += 2.2 * smooth((ve_i - .55) / .45)
                ne = upper_nrm(np.array(be_i), np.array(ze_i))
                eyelet_grommet('金属鞋眼', pe, ne, 3.35, 1.85, 1.30, eye_m, hole_m, col)
                eye_pts[se].append(pe)
                eye_nrms[se].append(ne)

        def tongue_y(zv):
            vv = np.clip((156. - zv) / 118., 0., 1.)
            _, _, tt = last_section(zv)
            return float(tt + 0.5 + 5.5 * smooth((vv - .56) / .44))

        def make_lace(p0, n0, p1, n1, z_mid, lift_h):
            u_s = np.linspace(0., 1., 25)
            a0 = p0 - n0 * .35
            a1 = p1 - n1 * .35
            mid_y = tongue_y(z_mid) + lift_h
            mid_b = .5 * (a0 + a1)
            mid_p = mid_b.copy()
            mid_p[1] = max(mid_b[1] + lift_h * .45, mid_y)
            ctrl = 2. * mid_p - .5 * (a0 + a1)
            pts = ((1. - u_s) ** 2)[:, None] * a0 + (2. * (1. - u_s) * u_s)[:, None] * ctrl + (u_s ** 2)[:, None] * a1
            up_m = local_vec(0., .92, .38)
            ups = ((1. - u_s) ** 2)[:, None] * n0 + (2. * (1. - u_s) * u_s)[:, None] * up_m + (u_s ** 2)[:, None] * n1
            ups /= np.maximum(np.linalg.norm(ups, axis=-1, keepdims=True), 1e-8)
            return pts, ups

        p_bar, u_bar = make_lace(eye_pts[-1][0], eye_nrms[-1][0], eye_pts[1][0], eye_nrms[1][0], eye_z_list[0], 3.0)
        flat_ribbon('鞋带 · 底横段', p_bar, u_bar, 6.8, 1.45, lace_m, col)
        for k in range(5):
            zm = .5 * (eye_z_list[k] + eye_z_list[k + 1])
            oa = 4.2 if (k % 2 == 0) else 2.5
            ob = 2.5 if (k % 2 == 0) else 4.2
            pa, ua = make_lace(eye_pts[-1][k], eye_nrms[-1][k], eye_pts[1][k + 1], eye_nrms[1][k + 1], zm, oa)
            pb, ub = make_lace(eye_pts[1][k], eye_nrms[1][k], eye_pts[-1][k + 1], eye_nrms[-1][k + 1], zm, ob)
            flat_ribbon('鞋带 · 交叉段A', pa, ua, 6.8, 1.45, lace_m, col)
            flat_ribbon('鞋带 · 交叉段B', pb, ub, 6.8, 1.45, lace_m, col)

        z_knot = 64.5
        P_knot = local(0., tongue_y(z_knot) + 5.6, z_knot)
        N_knot = local_vec(0., .86, .50)
        for se in (-1, 1):
            pf, uf = make_lace(eye_pts[se][5], eye_nrms[se][5], P_knot, N_knot, 65.5, 4.6)
            flat_ribbon('鞋带 · 结引段', pf, uf, 6.6, 1.42, lace_m, col)
        tk = np.linspace(0., 2. * pi, 24)
        flat_ribbon('鞋带 · 中心结', P_knot + local_vec(4.8 * cos(tk), 3.6 * sin(tk) + 1.2, 3.4 * cos(tk + .7)),
                    local_vec(cos(tk), sin(tk), .35 * np.ones_like(tk)), 7.2, 2.5, lace_m, col, 12)
        for se in (-1, 1):
            asym = 1.05 if (se * s > 0) else .96
            tl = np.linspace(0., 1., 35)
            ph_l = tl * 2. * pi
            lx = se * (32. * asym) * (sin(tl * pi) ** .85) * (1. + .08 * sin(ph_l))
            ly = 6.0 * sin(tl * pi) * cos(tl * pi - .25) - 10.2 * (sin(tl * pi) ** 1.65) - 1.9 * sin(ph_l)
            lz = 2.5 * sin(tl * pi) + 12.2 * sin(ph_l) * sin(tl * pi) + 2.0 * (se * s) * sin(tl * pi)
            flat_ribbon('鞋带 · 蝴蝶结耳', P_knot + local_vec(lx, ly, lz),
                        local_vec(.34 * se * sin(tl * pi), .74 + .18 * cos(ph_l), .54 * cos(tl * pi - .35)), 6.6, 1.42, lace_m, col)
            tt_l = np.linspace(0., 1., 29)
            z_tl = z_knot + 4.0 + 36.0 * tt_l
            b_tl = se * (.12 + .46 * (tt_l ** .85) + .06 * sin(tt_l * pi) * asym)
            tail_pts = upper_pt(b_tl, z_tl, lift=5.2 * (1. - .40 * tt_l) + 1.4 * sin(tt_l * pi))
            tail_pts[0] = P_knot + local_vec(se * 2.0, -1.0, 2.0)
            tail_up = np.broadcast_to(local_vec(.42 * se, .78, .45), tail_pts.shape)
            flat_ribbon('鞋带 · 垂尾', tail_pts[:-4], tail_up[:-4], 6.3, 1.36, lace_m, col)
            tubes('鞋带头箍', [tail_pts[-5:]], 1.25, aglet_m, col)

        a_an, y_an = np.meshgrid(np.arange(66) * 2 * pi / 66, np.linspace(52, 130, 30))
        w_an, r_an, c_an = spline([[52, 22.0, 33.5, 6], [82, 24.8, 35.5, 4.5], [130, 28.5, 34.5, -2.0]], y_an)
        ankles = local(w_an * sin(a_an), y_an, c_an + r_an * cos(a_an))
        ao = mesh('踝部', ankles, grid(*a_an.shape), derm, '08  手与指甲', 2)
        point_color(ao.data, 'Dermis', lin(np.broadcast_to([.79, .60, .50], ankles.shape).reshape(-1, 3)))

        theta_c = np.linspace(0., 2. * pi, 85)
        xf = 28.5 * sin(theta_c)
        zf = 4. + 44.0 * cos(theta_c)
        wf, hf, tf = last_section(zf)
        uf = np.arcsin(np.clip(sp((xf + s * 2.5 * bell(zf - 178., 42.)) / np.maximum(wf, 1e-3), 1 / .84), -1., 1.))
        edge = upper_pt(uf, zf)
        edge[:, 1] -= bell((zf - 10.) / 35., 1.15) * smooth((np.abs(uf) - .35) / .45) * 11.5
        edge[:, 1] += 2.2
        tubes('运动鞋鞋口滚边', [edge], 2.7, lining, col)
        ti_c, yi_c = np.meshgrid(np.linspace(0., 2. * pi, 65), np.linspace(0., 1., 8))
        in_V = local((28.0 * sin(ti_c)) * (.92 + .08 * yi_c), 46. + 24. * yi_c, 4. + (42.5 * cos(ti_c)) * (.92 + .08 * yi_c))
        panel('鞋内衬壁', in_V, lining, 1, col, 0.)


def build():
    for o in list(bpy.context.scene.objects):
        if o.name.startswith(('Hand.', 'Shoe.', 'Ankle.', 'Stitch.', 'Trousers.')):
            bpy.data.objects.remove(o, do_unlink=True)
    hands()
    cargo_trousers()
    shoes()
