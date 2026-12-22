"""Xu's sculpted masculine hands (10 natural nails), draped dark charcoal straight dress trousers (#454950)
with pressed crease/waistband/fly, and navy & white retro campus running sneakers (#2F3D52) with woven laces."""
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
        # Scaled for 1.732 m male hand proportions, aligned to Oxford shirt cuffs (C = 246 mm, cuff bottom y = 838 mm)
        xx = (x * 1.14 + .16 * z + 2.0 + 4.8 * smooth((-y - 31) / 49.) + 2.5 * bell(y + 64, 29))
        xx += 2.8 * bell(y + 109, 19) * smooth((z + 15) / 24)
        zz = (z * .95 - .34 * x)
        xx += wrist * 3.8
        X = 5.0 + side * (244. + xx)
        Y = 856. + y * 0.98 - 12.5 * bell(z - 67., 13.) * smooth((-y - 36) / 32)
        Z = 12.0 + zz - .08 * y
        V = xyz(X, Y, Z)
        V[:, 0] += side * 3.8 * bell(z - 44, 8.5) * smooth((-y - 81) / 54.)
        V[:, 2] -= 3.6 * bell(z + 32, 7.9) * smooth((-y - 68) / 45.)
        if side < 0:
            Q = Q[:, ::-1]
        hand = mesh('掌指 · ' + ('左' if side > 0 else '右'), V, Q, flesh_mat, '08  手与指甲', 2)
        a = np.clip((x + 11.) / 20., 0., 1.)
        hot = bell(y + 87, 8) + .68 * bell(y + 111., 5.5) + .52 * bell(y + 139., 6.8)
        col = mix([.818, .636, .530], [.778, .586, .488], .30 + .28 * a)
        col = mix(col, [.805, .520, .468], np.clip(.48 * hot + .40 * bell(y + 152, 9.5), 0, 1))
        col = mix(col, [.738, .550, .460], .30 * wrist)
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
            col = mix(col, [.86, .67, .62], nail)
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
            size = [4.08, 3.42, 3.58, 3.36, 2.86][k]
            s0 = size * (.97 - .30 * (2 * t - 1) ** 4) * u
            h0 = 1.85 + t * (9.5 if k != 4 else 7.9) + .72 * u * u * (1 - 2.15 * t)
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


def worsted_slacks_mat():
    """Draped charcoal-gray worsted wool-blend dress trousers (#454950) — layered matte worsted twill, zero plastic sheen."""
    import sys
    if str(HERE.parent) not in sys.path:
        sys.path.insert(0, str(HERE.parent))
    from common_rig import woven_trouser_material
    return woven_trouser_material(Graph, lin, wave, 'worsted_twill', '深灰精纺斜纹西裤 · 羊毛混纺', [.188, .204, .230])


def dress_trousers():
    mat = worsted_slacks_mat()
    stitch = material('西裤细线 · 深灰', [.36, .38, .42], .68, sheen=.35)
    col = '07  深灰垂感直筒西裤'
    sim = dict(np.load(W / 'cloth_sim_result.npz'))

    for side in [-1, 1]:
        s = side
        K = '左西裤管' if side < 0 else '右西裤管'
        V = sim['pant_L' if side < 0 else 'pant_R'].copy()
        V[:, -1] = V[:, 0]
        N = grid_normals(V)
        panel(K, V, mat, 2, col, 1.35, flip=s < 0, ring=True)
        running('西裤侧缝暗线', [V[:, 58] + N[:, 58] * .75], stitch, .16, 3.0, col)

    # Tailored waistband & front fly shield
    t_w, u_w = np.meshgrid(np.linspace(0., 2. * pi, 129), np.linspace(0., 1., 12))
    yw = 922.0 + u_w * 40.0
    rx_w = 152.0 - 8.0 * u_w
    rz_w = 92.0 - 4.0 * u_w
    panel('西裤腰头', xyz(5.0 + rx_w * sin(t_w), yw, -4.0 + rz_w * sp(cos(t_w), .72)), mat, 2, col, 1.8, ring=True)

    uf, vf = np.meshgrid(np.linspace(-1., 1., 13), np.linspace(0., 1., 22))
    yf = 838.0 + vf * 92.0
    xf = 5.0 + uf * 20.0 * (0.65 + 0.35 * smooth(vf / 0.32))
    zf = 98.0 + 3.5 * vf + 1.4 * (1. - uf * uf) - 6.5 * (1. - smooth(vf / 0.30))
    panel('西裤前门襟护片', xyz(xf, yf, zf), mat, 2, col, 1.1)


def suede_mat(name, base):
    g = Graph(name)
    v = g.node('TexCoord', -1260, 0).outputs['Object']
    nap = g.noise(v, 48., -860, 420, 4.0)
    fine = g.noise(v, 1800., -860, -180, 4.2)
    ao = g.node('AmbientOcclusion', -640, 820)
    ao.samples = 10
    ao.inputs['Distance'].default_value = .015
    ao_fac = g.ramp(ao.outputs['AO'], [(.18, (.50, .52, .56, 1)), (.88, (1., 1., 1., 1))], -340, 820)
    c0 = g.ramp(nap, [(.15, lin(np.array(base) * .88)), (.85, lin(np.array(base) * 1.10))], -440, 440)
    c1 = g.mix(c0, ao_fac, .78, 140, 520, 'MULTIPLY')
    b = g.bump(fine, .00024, .65, 100, -180)
    bs = g.bs(c1, .76, spec=.32, sheen=.82, bump=b)
    bs.inputs['Sheen Roughness'].default_value = .45
    g.mat.diffuse_color = lin(base)
    return g.mat


def mesh_upper_mat(name, base):
    g = Graph(name)
    uv = g.node('UVMap', -1440, 400)
    uv.uv_map = 'Cut'
    holes = g.node('TexVoronoi', -1060, -120, '运动网眼')
    g.link(uv.outputs[0], holes, 0)
    holes.inputs['Scale'].default_value = 460.
    ao = g.node('AmbientOcclusion', -640, 820)
    ao.samples = 10
    ao.inputs['Distance'].default_value = .014
    ao_fac = g.ramp(ao.outputs['AO'], [(.18, (.50, .52, .56, 1)), (.88, (1., 1., 1., 1))], -340, 820)
    c0 = g.ramp(holes.outputs[0], [(.12, lin(np.array(base) * .72)), (.68, lin(np.array(base) * 1.08))], -460, 380)
    col = g.mix(c0, ao_fac, .76, 120, 460, 'MULTIPLY')
    b = g.bump(holes.outputs[0], .00032, .72, 100, -140)
    g.bs(col, .68, spec=.34, sheen=.52, bump=b)
    return g.mat


def leather_mat(name, base, rough=.36):
    g = Graph(name)
    v = g.node('TexCoord', -1260, 0).outputs['Object']
    grain = g.node('TexVoronoi', -960, -240, '微粒皮纹')
    g.link(v, grain, 0)
    grain.inputs['Scale'].default_value = 950.
    scuff = g.noise(v, 28., -960, 260, 3.4)
    ao = g.node('AmbientOcclusion', -640, 820)
    ao.samples = 10
    ao.inputs['Distance'].default_value = .015
    ao_fac = g.ramp(ao.outputs['AO'], [(.18, (.56, .57, .58, 1)), (.88, (1., 1., 1., 1))], -340, 820)
    c0 = g.ramp(scuff, [(.15, lin(np.array(base) * .94)), (.85, lin(np.array(base) * 1.04))], -420, 260)
    col = g.mix(c0, ao_fac, .74, 120, 420, 'MULTIPLY')
    b = g.bump(grain.outputs[0], .00014, .42, 100, -220)
    g.bs(col, rough, spec=.44, coat=.08, bump=b)
    g.mat.diffuse_color = lin(base)
    return g.mat


def shoelace_mat():
    g = Graph('扁平纯棉鞋带 · 米白')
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
    ao_fac = g.ramp(ao.outputs['AO'], [(.16, (.60, .60, .60, 1)), (.86, (1., 1., 1., 1))], -400, 820)
    col0 = g.ramp(herring, [(.12, lin([.88, .88, .86])), (.86, lin([.97, .97, .96]))], -220, 460)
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
    return panel(name, V, mat, 1, col, thickness=0., uv=uv, ring=True)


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


def campus_runners():
    """Navy & white retro campus running sneakers (#2F3D52) sized for 1.732 m male stature (EU42, ~272 mm)."""
    navy_mesh = mesh_upper_mat('复古网布鞋面 · 深海蓝', (.185, .240, .325))
    navy_suede = suede_mat('深海蓝麂皮包边', (.165, .218, .298))
    white_leath = leather_mat('复古撞色白皮条', (.925, .930, .938), .34)
    eva_mid = leather_mat('复古EVA缓震中底 · 米白', (.915, .912, .898), .44)
    out_blk = leather_mat('华夫防滑橡胶大底 · 炭黑', (.155, .162, .175), .52)
    lace_m = shoelace_mat()
    eye_m = material('鞋眼圈 · 哑银', [.80, .82, .85], .28, metal=.78, spec=.58)
    aglet_m = material('鞋带头 · 米白', [.92, .92, .91], .28, coat=.20)
    hole_m = material('鞋眼暗孔', [.06, .08, .11], .88)
    lining = material('慢跑鞋内衬 · 深蓝网布', [.18, .22, .29], .78)
    stitch_m = material('慢跑鞋车线 · 雾白', [.84, .86, .89], .68, sheen=.38)
    sock_m = material('纯白运动短袜', [.92, .93, .94], .78, sheen=.45)
    col = '09  深蓝白底复古校园慢跑鞋'

    for s in [-1, 1]:
        offset = -99.0 if s < 0 else 105.0
        a_yaw = .095 * s
        ca, sa = cos(a_yaw), sin(a_yaw)

        def local(x, y, z):
            return xyz(offset + x * ca + z * sa, y, z * ca - x * sa)

        def local_vec(vx, vy, vz):
            return xyz(vx * ca + vz * sa, vy, vz * ca - vx * sa)

        def last_section(z):
            return spline([
                [-59, .001, 29.0, 80.], [-52, 19.2, 28.6, 82.], [-39, 30.8, 28.0, 82.], [-17, 36.2, 27.2, 76.],
                [8, 38.2, 26.2, 72.], [38, 40.4, 25.2, 77.], [68, 43.8, 24.4, 82.], [98, 47.0, 23.8, 72.],
                [129, 49.0, 23.2, 62.], [158, 48.0, 22.8, 53.5], [180, 43.8, 23.4, 46.5],
                [195, 36.2, 24.2, 40.5], [205, 24.2, 25.2, 34.0], [211, 11.8, 26.2, 27.5], [213.5, .001, 26.8, 22.0]
            ], z)

        def upper_pt(u, z, lift=0.):
            w, h, t = last_section(z)
            xc = w * sp(sin(u), .84) - s * 2.5 * bell(z - 175., 42.)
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

        # Deep navy breathable mesh upper
        b_g, u_g = np.meshgrid(np.linspace(-pi / 2, pi / 2, 95), np.linspace(0., 1., 136))
        z_g = -59. + u_g * 272.5
        w_g, h_g, t_g = last_section(z_g)
        V_up = upper_pt(b_g, z_g)
        collar_dip = bell((z_g - 10.) / 35., 1.15) * smooth((np.abs(b_g) - .35) / .45)
        V_up[:, :, 1] -= collar_dip * 11.5
        V_up[-1, :, 1] = h_g[-1, :] + (t_g[-1, :] - h_g[-1, :]) * np.maximum(0., cos(b_g[-1, :])) ** .60 - 1.2
        panel('深蓝网布鞋面', V_up, navy_mesh, 2, col, 1.30)

        # Deep navy suede toe mudguard, heel stabilizer, and eyestay overlay
        bt, ut = np.meshgrid(np.linspace(-pi / 2, pi / 2, 75), np.linspace(0., 1., 28))
        z_mg0 = 146. + 32. * (cos(bt) ** 2.2)
        zt = z_mg0 + ut * (213.5 - z_mg0)
        V_mg = upper_pt(bt, zt, lift=1.45 * smooth(ut / .14) + .25)
        V_mg[-1, :, 1] = np.maximum(V_mg[-1, :, 1], 24.5)
        panel('鞋头深蓝麂皮包边', V_mg, navy_suede, 2, col, .95)
        running('鞋头包边车线', [upper_pt(bt[0], z_mg0[0], lift=1.65)], stitch_m, .17, 2.5, col)

        bh, uh = np.meshgrid(np.linspace(-pi / 2, pi / 2, 65), np.linspace(0., 1., 26))
        z_hc = -58.5 + uh * (46.0 + 18.0 * np.abs(sin(bh)))
        V_hc = upper_pt(bh, z_hc, lift=1.35 * smooth((1. - uh) / .18) + .30)
        V_hc[:, :, 1] -= bell((z_hc - 10.) / 35., 1.15) * smooth((np.abs(bh) - .35) / .45) * 11.5
        panel('后跟深蓝麂皮稳固片', V_hc, navy_suede, 2, col, 1.0)

        # Crisp retro white chevron/diagonal side stripes on both flanks (signature look from stu-paper-start.png!)
        for se in (-1, 1):
            for idx_st, dz_st in enumerate((0.0, 20.0)):
                us, vs = np.meshgrid(np.linspace(0., 1., 11), np.linspace(0., 1., 26))
                zs = 108. - dz_st - vs * 54. + us * 11.5
                bs = se * (.48 + .92 * vs)
                V_st = upper_pt(bs, zs, lift=1.65 + .35 * sin(us * pi))
                panel(f'侧帮白色复古条纹{idx_st}', V_st, white_leath, 1, col, .85, flip=se < 0)

        # Smooth rounded retro off-white EVA wedge midsole + charcoal rubber outsole (zero toe fin pinch!)
        th = np.linspace(0., 2. * pi, 201)
        ZZ = -59. + 136.25 * (1. - cos(th))
        ww, hh, _ = last_section(ZZ)
        X_perim = ww * np.tanh(sin(th) * 36.) - s * 2.5 * bell(ZZ - 175., 42.)
        toe_spring = 4.0 * smooth((ZZ - 172.) / 44.)
        out_prof = [(0., .001), (0., .98), (.16, 1.065), (.85, 1.072), (1., 1.055)]
        yo = np.array([p[0] for p in out_prof])[:, None]
        so = np.array([p[1] for p in out_prof])[:, None]
        V_out = local(X_perim * so, toe_spring + (7.0 - toe_spring) * yo, (ZZ - 75.) * so + 75.)
        panel('炭黑橡胶防滑外底', V_out, out_blk, 1, col, 0., flip=True)

        mid_prof = [(0., 1.050), (.20, 1.078), (.76, 1.062), (.92, 1.032), (1., .985)]
        ym = np.array([p[0] for p in mid_prof])[:, None]
        sm = np.array([p[1] for p in mid_prof])[:, None]
        V_mid = local(X_perim * sm, 6.2 + (hh + 2.6 - 6.2) * ym, (ZZ - 75.) * sm + 75.)
        panel('复古米白EVA中底', V_mid, eva_mid, 1, col, 0., flip=True)

        # Padded navy collar lining + crisp white campus sock rising cleanly inside dress trouser hem
        tc, uc = np.meshgrid(np.linspace(-pi, pi, 89), np.linspace(0., 1., 14))
        yc = 68.0 + uc * 14.0 - 8.0 * bell(sin(tc), .55) * (1. - uc)
        panel('慢跑鞋内衬领口', local((28.0 + 4.5 * (1. - uc)) * sin(tc), yc, 8.0 + (45.0 + 4.0 * (1. - uc)) * cos(tc)), lining, 1, col, 1.2, ring=True)

        ta, ua = np.meshgrid(np.linspace(-pi, pi, 73), np.linspace(0., 1., 22))
        panel('纯白校园短袜', local((30.0 + 3.0 * ua) * sin(ta), 68.0 + ua * 54.0, 10.0 + (34.0 + 2.0 * ua) * cos(ta)), sock_m, 1, col, 0., ring=True)

        # Padded navy mesh tongue tucked cleanly underneath the crisp white woven laces!
        ut_g, vt_g = np.meshgrid(np.linspace(-1., 1., 19), np.linspace(0., 1., 26))
        zt_g = 122. - vt_g * 74.
        bt_g = ut_g * (.28 + .06 * vt_g)
        Vt = upper_pt(bt_g, zt_g, lift=1.0 + 1.8 * (vt_g ** 1.4))
        Vt[:, :, 1] += 2.6 * (vt_g ** 1.5)
        panel('慢跑鞋厚鞋舌', Vt, navy_mesh, 2, col, 1.4)

        z_eyes = [126., 110., 94., 78., 64.]
        eye_L, eye_R, nrm_L, nrm_R = [], [], [], []
        for idx_e, ze in enumerate(z_eyes):
            b_e = 0.35 + 0.02 * idx_e
            for se, elist, nlist in [(-1, eye_L, nrm_L), (1, eye_R, nrm_R)]:
                pe = upper_pt(se * b_e, ze, lift=2.2)
                ne = upper_nrm(se * b_e, ze)
                elist.append(pe)
                nlist.append(ne)
                eyelet_grommet(f'跑鞋鞋眼 · {idx_e+1}', pe, ne, 2.5, 1.35, 0.80, eye_m, hole_m, col)

        def lace_pass(p0, n0, p1, n1, arch=6.0, npts=22, nm='跑鞋鞋带'):
            tt = np.linspace(0., 1., npts)[:, None]
            mid_n = (n0 + n1) * 0.5
            mid_n /= np.maximum(np.linalg.norm(mid_n), 1e-8)
            pts = (1. - tt) * (p0 + n0 * 1.4) + tt * (p1 + n1 * 1.4) + mid_n * (arch * sin(tt * pi))
            flat_ribbon(nm, pts, np.broadcast_to(mid_n, pts.shape), width=5.6, thick=1.7, mat=lace_m, col=col)

        lace_pass(eye_L[0], nrm_L[0], eye_R[0], nrm_R[0], arch=4.5, nm='跑鞋底带')
        for k in range(len(z_eyes) - 1):
            lace_pass(eye_L[k], nrm_L[k], eye_R[k + 1], nrm_R[k + 1], arch=5.8, nm=f'跑鞋交叉带A{k}')
            lace_pass(eye_R[k], nrm_R[k], eye_L[k + 1], nrm_L[k + 1], arch=7.6, nm=f'跑鞋交叉带B{k}')

        knot_c = 0.5 * (eye_L[-1] + eye_R[-1]) + 0.5 * (nrm_L[-1] + nrm_R[-1]) * 6.8
        ellipsoid('跑鞋鞋带结', knot_c, [4.6, 3.4, 3.6], lace_m, col, 18, 12)
        for se in (-1, 1):
            tl = np.linspace(0., 2. * pi, 36)
            lx = se * (13.0 * (1. - cos(tl)) + 4.0 * sin(tl))
            ly = 2.6 * sin(tl) - 3.2 * (1. - cos(tl)) * 0.5
            lz = -7.5 * sin(tl) + 3.2 * (1. - cos(tl))
            loop_pts = knot_c + local_vec(lx, ly, lz)
            flat_ribbon(f'跑鞋鞋带环{se}', loop_pts, np.tile(np.array([0., 1., 0.]), (len(tl), 1)), 5.2, 1.5, lace_m, col)

            tt = np.linspace(0., 1., 18)
            tx = se * (3.0 + 19.0 * tt)
            ty = -2.0 - 11.5 * (tt ** 1.4)
            tz = 1.0 + 15.0 * tt
            tail_pts = knot_c + local_vec(tx, ty, tz)
            flat_ribbon(f'跑鞋鞋带垂尾{se}', tail_pts[:-3], np.tile(np.array([0., 1., 0.]), (len(tt) - 3, 1)), 5.0, 1.5, lace_m, col)
            tubes(f'跑鞋鞋带头{se}', [tail_pts[-4:]], 1.35, aglet_m, col)


def build():
    hands()
    dress_trousers()
    campus_runners()
