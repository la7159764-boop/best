"""Su's sculpted hands (10 lunula nails), heather-gray Warp-draped cuffed sweatpants,
and trendy cream & sage-green retro chunky mesh/suede laced running sneakers."""
from tailor import *
from surface import *


def mix(a, b, t):
    return np.asarray(a) * (1. - t[..., None]) + np.asarray(b) * t[..., None]


def flesh():
    g = Graph('手部 · 皮纹与指节血色')
    vec = g.node('TexCoord', -1260, -146).outputs['Object']
    c = g.attrib('Dermis', -795, 586)
    pores = g.node('TexVoronoi', -1020, -560, '皮丘微网')
    g.link(vec, pores, 0)
    pores.feature = 'DISTANCE_TO_EDGE'
    pores.inputs['Scale'].default_value = 920.
    p_ramp = g.ramp(pores.outputs[0], [(0., (.15, .15, .15, 1)), (.14, (.65, .65, .65, 1)), (.48, (.95, .95, .95, 1))], -740, -560)
    micro = g.noise(vec, 1950, -664, -310, 3.4)
    fine_crease = g.noise(vec, 360, -753, -90, 4.5)
    n = g.noise(vec, 42., -753, 110, 4.)
    pigment = g.ramp(n, [(.18, (.85, .79, .76, 1)), (.84, (1.09, 1.04, 1.01, 1))], -416, 120)
    tone = g.mix(c, pigment, .44, 66, 531, 'MULTIPLY')
    h_micro = g.mix(p_ramp, micro, .38, -420, -420)
    b1 = g.bump(fine_crease, .00030, .20, -243, -180)
    b = g.bump(h_micro, .00017, .52, 86, -142, b1)
    r_var = g.op(g.op(n, .24, 'MULTIPLY', -320, 250), .32, 'ADD', -80, 250)
    bs = g.bs(tone, r_var, sub=.28, scale=.00135, spec=.29, coat=.045, bump=b)
    bs.inputs['Coat Roughness'].default_value = .24
    return g.mat


def nail_shader():
    g = Graph('半透明指甲板')
    uv = g.node('UVMap', -1180, 320)
    uv.uv_map = 'Cut'
    sep = g.node('SeparateXYZ', -960, 320)
    g.link(uv.outputs[0], sep, 0)
    t_len = g.op(sep.outputs['Y'], 105., 'MULTIPLY', -740, 380)
    col = g.ramp(t_len, [(0.0, lin([.95, .90, .86])), (.14, lin([.92, .76, .72])), (.74, lin([.89, .68, .64])),
                         (.88, lin([.94, .84, .80])), (1.0, lin([.91, .77, .73]))], -460, 420)
    ridge = g.node('TexWave', -740, -120)
    ridge.wave_type = 'BANDS'
    ridge.bands_direction = 'X'
    g.link(uv.outputs[0], ridge, 0)
    ridge.inputs['Scale'].default_value = 1400.
    ridge.inputs['Distortion'].default_value = .35
    b = g.bump(ridge.outputs[0], .000045, .16, -220, -120)
    bs = g.bs(col, .22, spec=.44, sub=.24, scale=.00065, coat=.42, bump=b)
    bs.inputs['Coat Roughness'].default_value = .12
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
        xx = x * 1.10 + .15 * z + 2.0 + 4.8 * smooth((-y - 31) / 49.) + 2.5 * bell(y + 64, 29)
        xx += 2.9 * bell(y + 109, 19) * smooth((z + 15) / 24)
        zz = z * .886 - .32 * x
        xx += wrist * 3.8
        # Aligned cleanly to Su's ribbed sweatshirt wrist cuffs (C = 214 mm, cuff bottom y ~ 798 mm)
        X = 5.0 + side * (208. + xx)
        Y = 812. + y * .915 - 12.5 * bell(z - 67., 13.) * smooth((-y - 36) / 32)
        Z = 12.0 + zz - .08 * y
        V = xyz(X, Y, Z)
        V[:, 0] += side * 3.8 * bell(z - 44, 8.5) * smooth((-y - 81) / 54.)
        V[:, 2] -= 3.6 * bell(z + 32, 7.9) * smooth((-y - 68) / 45.)
        if side < 0:
            Q = Q[:, ::-1]
        hand = mesh('掌指 · ' + ('左' if side > 0 else '右'), V, Q, flesh_mat, '08  手与指甲', 2)
        a = np.clip((x + 11.) / 20., 0., 1.)
        hot = bell(y + 87, 8) + .68 * bell(y + 111., 5.5) + .52 * bell(y + 139., 6.8)
        col = mix([.835, .648, .542], [.795, .596, .498], .30 + .28 * a)
        col = mix(col, [.825, .520, .470], np.clip(.50 * hot + .42 * bell(y + 152, 9.5), 0, 1))
        col = mix(col, [.755, .555, .462], .30 * wrist)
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
            col = mix(col, [.70, .44, .36], .22 * cut)
            col = mix(col, [.88, .68, .63], nail)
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
            size = [3.95, 3.30, 3.48, 3.25, 2.78][k]
            s0 = size * (.97 - .30 * (2 * t - 1) ** 4) * u
            h0 = 1.85 + t * (9.2 if k != 4 else 7.7) + .72 * u * u * (1 - 2.15 * t)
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


def sweatpants():
    import sys as _sys
    _sys.path.insert(0, str(HERE.parent))
    from common_rig import woven_trouser_material
    mat = woven_trouser_material(Graph, lin, wave, 'heather_fleece', '浅花灰卫裤 · 400gsm杂色毛圈', [.635, .652, .675])
    rib = fleece_mat('浅花灰卫裤 · 束脚罗纹', [.610, .628, .650], heather=True, ribbed=True)
    thread = material('卫裤车线 · 浅灰', [.68, .70, .72], .76)
    sim = dict(np.load(W / 'cloth_sim_result.npz'))
    for side in [-1, 1]:
        s = side
        K = '左卫裤管' if side < 0 else '右卫裤管'
        V = sim['pant_L' if side < 0 else 'pant_R'].copy()
        V[:, -1] = V[:, 0]
        N = grid_normals(V)
        panel(K, V, mat, 2, '07  浅花灰卫裤 · 束脚', 1.45, flip=s < 0)
        # Elastic gathered 2x2 ribbed ankle cuff seamlessly joined to pant bottom row V[0] (y ~ 124 down to 92)
        ring = V[0]
        cx = float(ring[:, 0].mean())
        cz = float(ring[:, 2].mean())
        _, u_a = np.meshgrid(np.linspace(0., 1., ring.shape[0]), np.linspace(0., 1., 14))
        taper_a = 0.80 + 0.20 * u_a
        Va = np.empty((14, ring.shape[0], 3), float)
        Va[..., 0] = cx + (ring[None, :, 0] - cx) * taper_a
        Va[..., 1] = ring[None, :, 1] - 32.0 * (1. - u_a)
        Va[..., 2] = cz + (ring[None, :, 2] - cz) * taper_a
        Va[:, -1] = Va[:, 0]
        uv_a = xyz(np.broadcast_to(np.linspace(0., 280., ring.shape[0])[None, :], (14, ring.shape[0])),
                   np.broadcast_to(np.linspace(0., 32., 14)[:, None], (14, ring.shape[0])))
        panel('束脚罗纹口', Va, rib, 2, '07  浅花灰卫裤 · 束脚', 1.75, flip=s < 0, uv=uv_a)
        # Clean side seam topstitching
        running('卫裤侧缝压线', [V[:, 58] + N[:, 58] * .80], thread, .19, 3.1)


def mesh_upper_mat():
    """Breathable athletic off-white micro-mesh fabric for retro running sneaker vamp & tongue."""
    g = Graph('透气运动网布 · 米白')
    uv = g.node('UVMap', -1440, 560)
    uv.uv_map = 'Cut'
    v = g.node('TexCoord', -1440, -100).outputs['Object']
    vor = g.node('TexVoronoi', -1080, 520, '蜂窝网孔')
    g.link(uv.outputs[0], vor, 0)
    vor.inputs['Scale'].default_value = 340.
    vor.inputs['Randomness'].default_value = 0.08
    pores = g.ramp(vor.outputs[0], [(0., (.66, .66, .66, 1)), (.28, (.92, .92, .91, 1)), (.55, (1.06, 1.06, 1.05, 1))], -740, 520)
    fuzz = g.noise(v, 2200., -980, -200, 3.8)
    ao = g.node('AmbientOcclusion', -680, 920)
    ao.samples = 10
    ao.inputs['Distance'].default_value = .016
    ao_fac = g.ramp(ao.outputs['AO'], [(.18, (.54, .55, .54, 1)), (.88, (1., 1., 1., 1))], -380, 920)
    c0 = g.mix(lin([.915, .922, .902]), pores, .48, -260, 520, 'MULTIPLY')
    col = g.mix(c0, ao_fac, .76, 120, 560, 'MULTIPLY')
    b_src = g.mix(pores, fuzz, .28, -320, -180)
    b = g.bump(b_src, .00045, .74, 100, -180)
    bs = g.bs(col, .72, spec=.36, sheen=.62, bump=b)
    bs.inputs['Sheen Roughness'].default_value = .48
    return g.mat


def runner_suede_mat(name, base):
    g = Graph(name)
    v = g.node('TexCoord', -1260, 0).outputs['Object']
    nap = g.noise(v, 48., -860, 420, 4.0)
    fine = g.noise(v, 1800., -860, -180, 4.2)
    ao = g.node('AmbientOcclusion', -640, 820)
    ao.samples = 10
    ao.inputs['Distance'].default_value = .015
    ao_fac = g.ramp(ao.outputs['AO'], [(.18, (.52, .54, .52, 1)), (.88, (1., 1., 1., 1))], -340, 820)
    c0 = g.ramp(nap, [(.15, lin(np.array(base) * .90)), (.85, lin(np.array(base) * 1.08))], -440, 440)
    c1 = g.mix(c0, ao_fac, .78, 140, 520, 'MULTIPLY')
    b = g.bump(fine, .00024, .65, 100, -180)
    bs = g.bs(c1, .74, spec=.34, sheen=.80, bump=b)
    bs.inputs['Sheen Roughness'].default_value = .45
    g.mat.diffuse_color = lin(base)
    return g.mat


def eva_rubber_mat(name, base, rough=.42):
    g = Graph(name)
    v = g.node('TexCoord', -1240, 0).outputs['Object']
    fine = g.noise(v, 1900., -840, -180, 3.8)
    scuff = g.noise(v, 30., -840, 260, 3.4)
    ao = g.node('AmbientOcclusion', -640, 720)
    ao.samples = 10
    ao.inputs['Distance'].default_value = .016
    ao_fac = g.ramp(ao.outputs['AO'], [(.18, (.58, .59, .58, 1)), (.88, (1., 1., 1., 1))], -340, 720)
    c0 = g.ramp(scuff, [(.16, lin(np.array(base) * .94)), (.84, lin(np.array(base) * 1.04))], -420, 260)
    col = g.mix(c0, ao_fac, .72, 120, 400, 'MULTIPLY')
    b = g.bump(fine, .00018, .42, 100, -180)
    g.bs(col, rough, spec=.44, coat=.08, bump=b)
    g.mat.diffuse_color = lin(base)
    return g.mat


def shoelace_mat():
    g = Graph('扁平棉鞋带 · 米白人字纹')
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
    ao_fac = g.ramp(ao.outputs['AO'], [(.16, (.58, .58, .56, 1)), (.86, (1., 1., 1., 1))], -400, 820)
    col0 = g.ramp(herring, [(.12, lin([.86, .87, .84])), (.86, lin([.975, .98, .96]))], -220, 460)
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
    """Trendy retro chunky cream & sage-green mesh/suede running sneakers with 3D flat woven shoelaces & bow."""
    mesh_m = mesh_upper_mat()
    suede_sage = runner_suede_mat('复古麂皮 · 浅鼠尾草绿', (.665, .735, .675))
    suede_mist = runner_suede_mat('复古麂皮 · 雾米灰', (.845, .858, .838))
    eva_mid = eva_rubber_mat('厚底缓震中底 · 奶油白', (.945, .942, .922), .40)
    out_sage = eva_rubber_mat('防滑橡胶大底 · 鼠尾草深绿', (.355, .435, .372), .46)
    lace_m = shoelace_mat()
    eye_m = material('鞋眼圈 · 浅银灰', [.80, .82, .80], .30, metal=.65, spec=.55)
    aglet_m = material('鞋带头 · 雾绿', [.52, .60, .53], .28, spec=.52)
    hole_m = material('鞋眼暗孔', [.07, .08, .07], .88)
    lining = material('运动鞋内衬 · 浅灰网布', [.76, .78, .77], .82)
    stitch_m = material('运动鞋车线 · 米白', [.94, .95, .93], .68, sheen=.40)
    derm = flesh()
    col = '09  白绿撞色慢跑运动鞋'

    for s in [-1, 1]:
        offset = -89.0 if s < 0 else 94.0
        a_yaw = .092 * s
        ca, sa = cos(a_yaw), sin(a_yaw)

        def local(x, y, z):
            return xyz(offset + x * ca + z * sa, y, z * ca - x * sa)

        def local_vec(vx, vy, vz):
            return xyz(vx * ca + vz * sa, vy, vz * ca - vx * sa)

        def last_section(z):
            # Sporty retro runner last: chunky wedge midsole height (31 mm heel tapering to 23 mm forefoot), sleek almond runner toe.
            return spline([
                [-54, .001, 30.0, 78.], [-48, 18.0, 29.8, 81.], [-36, 28.5, 29.5, 81.], [-16, 33.5, 28.8, 76.],
                [8, 35.5, 27.6, 72.], [34, 37.5, 26.2, 76.], [62, 40.5, 25.0, 81.], [90, 43.8, 24.0, 72.],
                [120, 46.2, 23.2, 62.], [148, 45.2, 22.8, 53.5], [168, 41.5, 23.2, 47.0],
                [182, 34.5, 24.0, 41.5], [191, 23.5, 25.0, 35.0], [196, 11.5, 26.0, 28.5], [198.5, .001, 26.5, 23.0]
            ], z)

        def upper_pt(u, z, lift=0.):
            w, h, t = last_section(z)
            xc = w * sp(sin(u), .84) - s * 2.4 * bell(z - 164., 38.)
            hh = h + (t - h) * np.maximum(0., cos(u)) ** (.54 + .16 * bell(z - 64., 68.))
            if np.any(lift):
                xc += lift * sin(u)
                hh += lift * np.maximum(0., cos(u))
            return local(xc, hh, z)

        def upper_nrm(u, z):
            du = 1e-2
            dz = .5
            pu = upper_pt(u + du, z) - upper_pt(u - du, z)
            pz = upper_pt(u, z + dz) - upper_pt(u, z - dz)
            n = np.cross(pu, pz)
            n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
            if np.mean(n[..., 1]) < 0:
                n = -n
            return n

        # 1. Breathable Cream Athletic Mesh Upper
        b_g, u_g = np.meshgrid(np.linspace(-pi / 2, pi / 2, 95), np.linspace(0., 1., 136))
        z_g = -54. + u_g * 252.5
        w_g, h_g, t_g = last_section(z_g)
        V_up = upper_pt(b_g, z_g)
        collar_dip = bell((z_g - 10.) / 32., 1.15) * smooth((np.abs(b_g) - .35) / .45)
        V_up[:, :, 1] -= collar_dip * 12.0
        V_up[-1, :, 1] = h_g[-1, :] + (t_g[-1, :] - h_g[-1, :]) * np.maximum(0., cos(b_g[-1, :])) ** .60 - 1.2
        panel('网布运动鞋面', V_up, mesh_m, 2, col, 1.25)

        # 2. Curved Mist-Gray Suede Toe Mudguard Overlay + Sage-Green Side Saddle Overlays + Heel Counter
        bt, ut = np.meshgrid(np.linspace(-pi / 2, pi / 2, 75), np.linspace(0., 1., 28))
        # U-shaped suede mudguard wrapping the lower toe perimeter cleanly (leaving breathable mesh window on top center!)
        z_mg0 = 136. + 32. * (cos(bt) ** 2.2)
        zt = z_mg0 + ut * (198.5 - z_mg0)
        V_mg = upper_pt(bt, zt, lift=1.35 * smooth(ut / .14) + .25)
        V_mg[-1, :, 1] = np.maximum(V_mg[-1, :, 1], 24.0)
        panel('鞋头麂皮包边', V_mg, suede_mist, 2, col, .85)
        running('鞋头包边明线', [upper_pt(bt[0], z_mg0[0], lift=1.55)], stitch_m, .18, 2.5)

        # Retro sage-green suede heel counter & lateral/medial saddle panels!
        bh, uh = np.meshgrid(np.linspace(-pi / 2, pi / 2, 65), np.linspace(0., 1., 26))
        z_hc = -53.5 + uh * (44.0 + 18.0 * np.abs(sin(bh)))
        V_hc = upper_pt(bh, z_hc, lift=1.25 * smooth((1. - uh) / .18) + .30)
        V_hc[:, :, 1] -= bell((z_hc - 10.) / 32., 1.15) * smooth((np.abs(bh) - .35) / .45) * 12.0
        panel('后跟鼠尾草麂皮', V_hc, suede_sage, 2, col, .95)

        # Classic retro runner diagonal side stripes (sage-green suede) on both outer & inner quarters
        for se in (-1, 1):
            for k_st in (0, 1):
                us, vs = np.meshgrid(np.linspace(0., 1., 9), np.linspace(0., 1., 26))
                zs = 104. - k_st * 22. - vs * 36. + us * 11.0
                bs = se * (.56 + .88 * vs)
                V_st = upper_pt(bs, zs, lift=1.55 + .35 * sin(us * pi))
                panel('侧帮鼠尾草撞色条', V_st, suede_sage, 1, col, .85, flip=se < 0)

        # 3. Sculpted Chunky Contoured Cream EVA Cushioned Midsole + Sage-Green Lugged Rubber Outsole
        th = np.linspace(0., 2. * pi, 201)
        ZZ = -54. + 126.25 * (1. - cos(th))
        ww, hh, _ = last_section(ZZ)
        X_perim = ww * np.tanh(sin(th) * 36.) - s * 2.4 * bell(ZZ - 164., 38.)
        toe_spring = 4.2 * smooth((ZZ - 160.) / 40.)
        # 3a. Sage-green rubber outsole (y = toe_spring .. 7.8 mm, wrapping slightly up front toe tip as a runner bumper!)
        out_prof = [(0., .001), (0., .98), (.16, 1.055), (.84, 1.062), (1., 1.045)]
        yo = np.array([p[0] for p in out_prof])[:, None]
        so = np.array([p[1] for p in out_prof])[:, None]
        lug = .75 * sin(th * 44.) * abs(sin(th))
        top_out = 7.8 + 15.0 * smooth((ZZ - 182.) / 17.) * (yo > .85)
        V_out = local(X_perim * (so + lug * .009 * (yo > .05)), toe_spring + (top_out - toe_spring) * yo, (ZZ - 70.) * so + 70.)
        panel('鼠尾草绿防滑大底', V_out, out_sage, 1, col, 0., flip=True)
        # 3b. Sculpted chunky cream EVA midsole (flaring slightly wider at heel for authentic modern campus runner stance!)
        eva_prof = [(0., 1.035), (.12, 1.078), (.38, 1.088), (.72, 1.068), (.90, 1.035), (1., .985)]
        ye = np.array([p[0] for p in eva_prof])[:, None]
        se_p = np.array([p[1] for p in eva_prof])[:, None]
        heel_flare = 1.0 + .035 * smooth((-10. - ZZ) / 44.) * sin(ye * pi)
        # Sculpted horizontal midsole groove line
        groove = -.016 * bell(ye - .48, .12) * smooth((165. - ZZ) / 55.)
        V_eva = local(X_perim * (se_p + groove) * heel_flare, 6.8 + (hh + 2.8 - 6.8) * ye, (ZZ - 70.) * (se_p + groove) * heel_flare + 70.)
        panel('厚底奶油缓震中底', V_eva, eva_mid, 1, col, 0., flip=True)

        # 4. Padded Athletic Mesh Tongue + Sage Suede Eyestay Lace Panels + 24 Eyelets + 3D Flat Shoelaces & Bow
        ut_t, vt_t = np.meshgrid(np.linspace(-1., 1., 35), np.linspace(0., 1., 42))
        zt_t = 144. - vt_t * 108.
        w_t = 17.5 + 10.5 * smooth(vt_t / .70) - 3.8 * smooth((vt_t - .84) / .16)
        xt_t = w_t * ut_t - s * 1.6 * bell(zt_t - 150., 32.)
        _, _, t_tt = last_section(zt_t)
        yt_t = t_tt + 0.5 + 5.8 * smooth((vt_t - .56) / .44) - 4.2 * (ut_t ** 2) * (1. - .35 * smooth((vt_t - .75) / .25))
        zt_t = zt_t - 4.5 * (ut_t ** 2) * smooth((vt_t - .78) / .22)
        V_tongue = local(xt_t, yt_t, zt_t)
        panel('加厚运动鞋舌', V_tongue, mesh_m, 2, col, 3.2)
        tubes('鞋舌滚边', [V_tongue[-1] + local_vec(0, 1.1, 0)], 1.6, suede_sage, col)

        eye_z_list = [132., 118., 104., 90., 76., 62.]
        eye_pts = {-1: [], 1: []}
        eye_nrms = {-1: [], 1: []}
        for se in (-1, 1):
            ue, ve = np.meshgrid(np.linspace(0., 1., 14), np.linspace(0., 1., 48))
            ze = 144. - ve * 92.
            b_in = se * (.22 + .18 * smooth(ve / .85))
            b_out = se * (.56 + .14 * smooth(ve / .85))
            be = b_in + (b_out - b_in) * ue
            Ve = upper_pt(be, ze, lift=1.75 + .55 * sin(ue * pi))
            Ve[:, :, 1] += 2.2 * smooth((ve - .55) / .45)
            panel('麂皮鞋眼片', Ve, suede_mist, 2, col, 1.35, flip=se < 0)
            running('鞋眼片双明线', [Ve[:, -2] + local_vec(se * .45, .65, 0)], stitch_m, .18, 2.4)
            for ze_i in eye_z_list:
                ve_i = (144. - ze_i) / 92.
                be_i = se * (.37 + .16 * smooth(ve_i / .85))
                pe = upper_pt(np.array(be_i), np.array(ze_i), lift=2.55)
                pe[1] += 2.2 * smooth((ve_i - .55) / .45)
                ne = upper_nrm(np.array(be_i), np.array(ze_i))
                eyelet_grommet('运动鞋眼', pe, ne, 3.25, 1.80, 1.30, eye_m, hole_m, col)
                eye_pts[se].append(pe)
                eye_nrms[se].append(ne)

        def tongue_y(zv):
            vv = np.clip((144. - zv) / 108., 0., 1.)
            _, _, tt = last_section(zv)
            return float(tt + 0.5 + 5.8 * smooth((vv - .56) / .44))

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
        flat_ribbon('鞋带 · 底横段', p_bar, u_bar, 6.6, 1.45, lace_m, col)
        for k in range(5):
            zm = .5 * (eye_z_list[k] + eye_z_list[k + 1])
            oa = 4.2 if (k % 2 == 0) else 2.5
            ob = 2.5 if (k % 2 == 0) else 4.2
            pa, ua = make_lace(eye_pts[-1][k], eye_nrms[-1][k], eye_pts[1][k + 1], eye_nrms[1][k + 1], zm, oa)
            pb, ub = make_lace(eye_pts[1][k], eye_nrms[1][k], eye_pts[-1][k + 1], eye_nrms[-1][k + 1], zm, ob)
            flat_ribbon('鞋带 · 交叉段A', pa, ua, 6.6, 1.45, lace_m, col)
            flat_ribbon('鞋带 · 交叉段B', pb, ub, 6.6, 1.45, lace_m, col)

        z_knot = 59.5
        P_knot = local(0., tongue_y(z_knot) + 5.8, z_knot)
        N_knot = local_vec(0., .86, .50)
        for se in (-1, 1):
            pf, uf = make_lace(eye_pts[se][5], eye_nrms[se][5], P_knot, N_knot, 60.5, 4.6)
            flat_ribbon('鞋带 · 结引段', pf, uf, 6.4, 1.42, lace_m, col)
        tk = np.linspace(0., 2. * pi, 24)
        flat_ribbon('鞋带 · 中心结', P_knot + local_vec(4.8 * cos(tk), 3.6 * sin(tk) + 1.2, 3.4 * cos(tk + .7)),
                    local_vec(cos(tk), sin(tk), .35 * np.ones_like(tk)), 7.2, 2.5, lace_m, col, 12)
        for se in (-1, 1):
            asym = 1.05 if (se * s > 0) else .96
            tl = np.linspace(0., 1., 35)
            ph_l = tl * 2. * pi
            lx = se * (32. * asym) * (sin(tl * pi) ** .85) * (1. + .08 * sin(ph_l))
            ly = 6.2 * sin(tl * pi) * cos(tl * pi - .25) - 10.5 * (sin(tl * pi) ** 1.65) - 2.0 * sin(ph_l)
            lz = 2.5 * sin(tl * pi) + 12.5 * sin(ph_l) * sin(tl * pi) + 2.0 * (se * s) * sin(tl * pi)
            flat_ribbon('鞋带 · 蝴蝶结耳', P_knot + local_vec(lx, ly, lz),
                        local_vec(.34 * se * sin(tl * pi), .74 + .18 * cos(ph_l), .54 * cos(tl * pi - .35)), 6.6, 1.42, lace_m, col)
            tt_l = np.linspace(0., 1., 29)
            z_tl = z_knot + 4.0 + 36.0 * tt_l
            b_tl = se * (.12 + .48 * (tt_l ** .85) + .06 * sin(tt_l * pi) * asym)
            tail_pts = upper_pt(b_tl, z_tl, lift=5.4 * (1. - .40 * tt_l) + 1.4 * sin(tt_l * pi))
            tail_pts[0] = P_knot + local_vec(se * 2.0, -1.0, 2.0)
            tail_up = np.broadcast_to(local_vec(.42 * se, .78, .45), tail_pts.shape)
            flat_ribbon('鞋带 · 垂尾', tail_pts[:-4], tail_up[:-4], 6.3, 1.36, lace_m, col)
            tubes('鞋带头箍', [tail_pts[-5:]], 1.25, aglet_m, col)

        # 5. Sculpted Ankle + Padded Athletic Collar Lining (tucked neatly into cuffed sweatpants!)
        a_an, y_an = np.meshgrid(np.arange(66) * 2 * pi / 66, np.linspace(54, 150, 38))
        w_an, r_an, c_an = spline([[54, 19.5, 31.0, 6], [76, 22.5, 33.5, 5.0], [96, 23.8, 30.5, 2.0], [150, 27.5, 33.0, -4.5]], y_an)
        ankles = local(w_an * sin(a_an), y_an, c_an + r_an * cos(a_an))
        ao = mesh('踝部', ankles, grid(*a_an.shape), derm, '08  手与指甲', 2)
        point_color(ao.data, 'Dermis', lin(np.broadcast_to([.815, .625, .520], ankles.shape).reshape(-1, 3)))

        theta_c = np.linspace(0., 2. * pi, 85)
        xf = 26.5 * sin(theta_c)
        zf = 4. + 41.0 * cos(theta_c)
        wf, hf, tf = last_section(zf)
        uf = np.arcsin(np.clip(sp((xf + s * 2.4 * bell(zf - 164., 38.)) / np.maximum(wf, 1e-3), 1 / .84), -1., 1.))
        edge = upper_pt(uf, zf)
        edge[:, 1] -= bell((zf - 10.) / 32., 1.15) * smooth((np.abs(uf) - .35) / .45) * 12.0
        edge[:, 1] += 2.2
        tubes('运动鞋加厚鞋口', [edge], 2.8, lining, col)
        ti_c, yi_c = np.meshgrid(np.linspace(0., 2. * pi, 65), np.linspace(0., 1., 8))
        in_V = local((26.0 * sin(ti_c)) * (.92 + .08 * yi_c), 46. + 24. * yi_c, 4. + (39.5 * cos(ti_c)) * (.92 + .08 * yi_c))
        panel('鞋内衬壁', in_V, lining, 1, col, 0.)


def build():
    for o in list(bpy.context.scene.objects):
        if o.name.startswith(('Hand.', 'Shoe.', 'Ankle.', 'Stitch.', 'Trousers.')):
            bpy.data.objects.remove(o, do_unlink=True)
    hands()
    sweatpants()
    shoes()
