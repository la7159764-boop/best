"""Zhou's sculpted hands (10 lunula nails), high-waist dark indigo 13oz raw straight denim jeans
(copper button, zip fly, 5 belt loops, pockets, rivets, tobacco stitching), and minimalist off-white
leather low-top court sneakers (24 metal eyelets, 3D flat woven cream shoelaces & sculpted bow)."""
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
        xx = x * 1.09 + .15 * z + 2.0 + 4.8 * smooth((-y - 31) / 49.) + 2.5 * bell(y + 64, 29)
        xx += 2.9 * bell(y + 109, 19) * smooth((z + 15) / 24)
        zz = z * .886 - .32 * x
        xx += wrist * 3.8
        # Aligned cleanly to Zhou's cardigan ribbed wrist cuffs (C = 212 mm, cuff bottom y = 800 mm)
        X = 5.0 + side * (209. + xx)
        Y = 816. + y * .925 - 12.5 * bell(z - 67., 13.) * smooth((-y - 36) / 32)
        Z = 11.0 + zz - .08 * y
        V = xyz(X, Y, Z)
        V[:, 0] += side * 3.8 * bell(z - 44, 8.5) * smooth((-y - 81) / 54.)
        V[:, 2] -= 3.6 * bell(z + 32, 7.9) * smooth((-y - 68) / 45.)
        if side < 0:
            Q = Q[:, ::-1]
        hand = mesh('掌指 · ' + ('左' if side > 0 else '右'), V, Q, flesh_mat, '08  手与指甲', 2)
        a = np.clip((x + 11.) / 20., 0., 1.)
        hot = bell(y + 87, 8) + .68 * bell(y + 111., 5.5) + .52 * bell(y + 139., 6.8)
        col = mix([.845, .662, .556], [.802, .608, .508], .30 + .28 * a)
        col = mix(col, [.832, .530, .478], np.clip(.50 * hot + .42 * bell(y + 152, 9.5), 0, 1))
        col = mix(col, [.762, .565, .472], .30 * wrist)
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


def denim_mat():
    """Authentic 13oz Japanese selvedge dark indigo raw denim (#2E3E56) with bold diagonal twill & ZERO plastic gloss."""
    import sys as _sys
    _sys.path.insert(0, str(HERE.parent))
    from common_rig import woven_trouser_material
    return woven_trouser_material(Graph, lin, wave, 'raw_denim', '深靛蓝牛仔布 · 13oz原色斜纹', [.102, .152, .238])


def jeans():
    mat = denim_mat()
    stitch = material('牛仔明线 · 复古焦糖金', [.66, .48, .28], .64, sheen=.38)
    copper = material('牛仔铜扣与铆钉 · 复古古铜', [.62, .48, .35], .32, metal=.88, spec=.60)
    col = '07  高腰直筒深靛蓝牛仔裤'
    sim = dict(np.load(W / 'cloth_sim_result.npz'))

    top_rings = {}
    for side in [-1, 1]:
        s = side
        K = '左牛仔裤管' if side < 0 else '右牛仔裤管'
        V = sim['pant_L' if side < 0 else 'pant_R'].copy()
        V[:, -1] = V[:, 0]
        N = grid_normals(V)
        panel(K, V, mat, 2, col, 1.65, flip=s < 0)
        top_rings[side] = V[-1]
        # Double-felled denim outseam & cuffed hem topstitching!
        running('牛仔裤侧缝明线', [V[:, 58] + N[:, 58] * .85, V[:, 57] + N[:, 57] * .85], stitch, .20, 3.0)
        running('牛仔裤脚锁边明线', [V[3] + N[3] * .90, V[4] + N[4] * .90], stitch, .20, 2.8)

    # Structured High-Waist Denim Waistband & Center Front Fly Overlap Shield (wraps cleanly OUTSIDE pant tops -> zero center slit!)
    th_w, u_w = np.meshgrid(np.linspace(0., 2. * pi, 145), np.linspace(0., 1., 14))
    y_wb = 924. + u_w * 42.
    rx_w = 148. - 4. * u_w
    rz_w = 104. - 3. * u_w
    Vw = xyz(5.0 + rx_w * sin(th_w), y_wb, -4.0 + rz_w * sp(cos(th_w), .68))
    panel('高腰牛仔裤腰带', Vw, mat, 2, col, 2.4)
    running('裤腰上下明线', [Vw[1] + xyz(sin(th_w[1]) * 1.6, 0., cos(th_w[1]) * 1.6),
                           Vw[-2] + xyz(sin(th_w[-2]) * 1.6, 0., cos(th_w[-2]) * 1.6)], stitch, .22, 2.8)

    # Smooth Denim Front Fly Placket Shield tapering flush into the crotch seam (ZERO floating bottom tab!)
    uf, vf = np.meshgrid(np.linspace(-1., 1., 15), np.linspace(0., 1., 24))
    yf = 794. + vf * 132.
    xf = 5.0 + 18.0 * (0.55 + 0.45 * smooth(vf / 0.35)) * uf
    zf = 99.2 + 2.2 * smooth(vf / 0.38) * (1. - .42 * uf * uf) - 11.5 * (1. - smooth(vf / 0.36))
    panel('牛仔门襟盖片', xyz(xf, yf, zf), mat, 2, col, 1.35)

    # Antique-copper denim waist shank button clearly visible at center front (x=5, y=946, z=101.5)
    ellipsoid('牛仔古铜主扣', [5.0, 946.0, 102.2], [8.2, 8.2, 2.6], copper, col, 24, 14)

    # 5 Sculpted Denim Belt Loops cleanly outside waistband (2 front, 2 side, 1 center-back)
    for ang_deg in [-22., 22., -100., 100., 180.]:
        a0 = math.radians(ang_deg)
        ul, vl = np.meshgrid(np.linspace(-6.0, 6.0, 7), np.linspace(0., 1., 12))
        yl = 922. + vl * 46.
        r_arch = 4.2 + 3.2 * sin(vl * pi)
        nx_l, nz_l = sin(a0), cos(a0)
        tx_l, tz_l = cos(a0), -sin(a0)
        bx_l = 5.0 + (147. - 3. * vl) * nx_l + ul * tx_l + r_arch * nx_l
        bz_l = -4.0 + (103. - 2. * vl) * sp(nz_l, .68) + ul * tz_l + r_arch * nz_l
        panel('牛仔裤袢', xyz(bx_l, yl, bz_l), mat, 1, col, 1.5)

    # Crisp J-stitch front zip fly hugging the flush fly curve + curved front scoop pockets + 4 copper rivets!
    fly_y = np.linspace(812., 924., 26)
    fly_v = (fly_y - 794.) / 132.
    fly_x = 5.0 + 15.5 - 12.5 * smooth((840. - fly_y) / 28.)
    fly_z = 100.6 + 2.0 * smooth(fly_v / 0.38) - 8.5 * (1. - smooth(fly_v / 0.36))
    running('门襟J字明线', [xyz(fly_x, fly_y, fly_z)], stitch, .24, 2.8)
    for s in (-1, 1):
        t_pk = np.linspace(0., 1., 24)
        px = 5.0 + s * (68. + 74. * (t_pk ** 0.85))
        py = 924. - 66. * (1. - (1. - t_pk) ** 1.65)
        pz = -4.0 + 105.0 * np.sqrt(np.clip(1. - ((px - 5.0) / 155.) ** 2, 0.05, 1.)) + 2.2
        running('前袋弧形明线', [xyz(px, py, pz)], stitch, .23, 2.8)
        ellipsoid('前袋铜铆钉', [px[1], py[1] - 2.0, pz[1] + 1.0], [3.4, 3.4, 1.5], copper, col, 16, 10)
        ellipsoid('前袋铜铆钉', [px[-2], py[-2], pz[-2] + 1.0], [3.4, 3.4, 1.5], copper, col, 16, 10)


def leather_mat(name, base, rough=.36):
    """Smooth pebbled full-grain off-white sneaker leather with natural sheen & micro-grain bump."""
    g = Graph(name)
    v = g.node('TexCoord', -1260, 0).outputs['Object']
    grain = g.node('TexVoronoi', -960, -240, '牛皮细荔枝纹')
    g.link(v, grain, 0)
    grain.inputs['Scale'].default_value = 950.
    scuff = g.noise(v, 28., -960, 260, 3.4)
    ao = g.node('AmbientOcclusion', -640, 820)
    ao.samples = 10
    ao.inputs['Distance'].default_value = .015
    ao_fac = g.ramp(ao.outputs['AO'], [(.18, (.58, .57, .55, 1)), (.88, (1., 1., 1., 1))], -340, 820)
    c0 = g.ramp(scuff, [(.15, lin(np.array(base) * .95)), (.85, lin(np.array(base) * 1.03))], -420, 260)
    col = g.mix(c0, ao_fac, .72, 120, 420, 'MULTIPLY')
    b = g.bump(grain.outputs[0], .00014, .40, 100, -220)
    g.bs(col, rough, spec=.46, coat=.10, bump=b)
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
    ao_fac = g.ramp(ao.outputs['AO'], [(.18, (.54, .53, .50, 1)), (.88, (1., 1., 1., 1))], -340, 820)
    c0 = g.ramp(nap, [(.15, lin(np.array(base) * .90)), (.85, lin(np.array(base) * 1.08))], -440, 440)
    c1 = g.mix(c0, ao_fac, .78, 140, 520, 'MULTIPLY')
    b = g.bump(fine, .00024, .65, 100, -180)
    bs = g.bs(c1, .76, spec=.32, sheen=.82, bump=b)
    bs.inputs['Sheen Roughness'].default_value = .45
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
    ao_fac = g.ramp(ao.outputs['AO'], [(.16, (.58, .57, .54, 1)), (.86, (1., 1., 1., 1))], -400, 820)
    col0 = g.ramp(herring, [(.12, lin([.86, .84, .80])), (.86, lin([.96, .95, .91]))], -220, 460)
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
    """Minimalist off-white full-grain leather low-top court sneakers (#EAE6DF) with 3D flat woven shoelaces & bow."""
    leath = leather_mat('头层牛皮 · 米白小白鞋', (.875, .855, .820), .38)
    suede_oat = suede_mat('复古麂皮拼接 · 浅燕麦', (.765, .732, .682))
    sole_cream = leather_mat('硫化橡胶中底 · 暖米白', (.865, .842, .800), .44)
    out_gum = leather_mat('防滑生胶大底 · 浅焦糖', (.585, .490, .375), .48)
    lace_m = shoelace_mat()
    eye_m = material('鞋眼圈 · 拉丝银', [.82, .82, .80], .28, metal=.78, spec=.58)
    aglet_m = material('鞋带头 · 暖银', [.78, .76, .72], .26, metal=.82, spec=.58)
    hole_m = material('鞋眼暗孔', [.07, .07, .06], .88)
    lining = material('小白鞋内衬 · 柔米皮', [.84, .81, .76], .62)
    stitch_m = material('小白鞋车线 · 米白', [.92, .90, .86], .68, sheen=.38)
    derm = flesh()
    col = '09  米白色皮质系带小白鞋'

    for s in [-1, 1]:
        offset = -89.0 if s < 0 else 94.0
        a_yaw = .088 * s
        ca, sa = cos(a_yaw), sin(a_yaw)

        def local(x, y, z):
            return xyz(offset + x * ca + z * sa, y, z * ca - x * sa)

        def local_vec(vx, vy, vz):
            return xyz(vx * ca + vz * sa, vy, vz * ca - vx * sa)

        def last_section(z):
            return spline([
                [-54, .001, 25.0, 74.], [-48, 17.5, 24.8, 77.], [-36, 28.0, 24.5, 77.], [-16, 33.0, 24.0, 72.],
                [8, 35.0, 23.2, 68.], [34, 37.0, 22.4, 72.], [62, 40.0, 21.8, 77.], [90, 43.2, 21.2, 68.],
                [120, 45.5, 20.8, 59.], [148, 44.5, 20.5, 51.0], [168, 40.8, 21.0, 45.0],
                [182, 34.0, 21.8, 39.5], [191, 23.0, 22.8, 33.5], [196, 11.2, 23.8, 27.5], [198.5, .001, 24.2, 22.0]
            ], z)

        def upper_pt(u, z, lift=0.):
            w, h, t = last_section(z)
            xc = w * sp(sin(u), .84) - s * 2.2 * bell(z - 164., 38.)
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

        b_g, u_g = np.meshgrid(np.linspace(-pi / 2, pi / 2, 95), np.linspace(0., 1., 136))
        z_g = -54. + u_g * 252.5
        w_g, h_g, t_g = last_section(z_g)
        V_up = upper_pt(b_g, z_g)
        collar_dip = bell((z_g - 10.) / 32., 1.15) * smooth((np.abs(b_g) - .35) / .45)
        V_up[:, :, 1] -= collar_dip * 11.0
        V_up[-1, :, 1] = h_g[-1, :] + (t_g[-1, :] - h_g[-1, :]) * np.maximum(0., cos(b_g[-1, :])) ** .60 - 1.2
        panel('牛皮鞋面', V_up, leath, 2, col, 1.30)

        # Subtle oatmeal suede heel tab + toe cap accent
        bh, uh = np.meshgrid(np.linspace(-pi / 2, pi / 2, 65), np.linspace(0., 1., 24))
        z_hc = -53.5 + uh * (38.0 + 14.0 * np.abs(sin(bh)))
        V_hc = upper_pt(bh, z_hc, lift=1.20 * smooth((1. - uh) / .18) + .25)
        V_hc[:, :, 1] -= bell((z_hc - 10.) / 32., 1.15) * smooth((np.abs(bh) - .35) / .45) * 11.0
        panel('后跟燕麦麂皮', V_hc, suede_oat, 2, col, .90)

        # Clean stitched rubber cupsole + gum outsole
        th = np.linspace(0., 2. * pi, 201)
        ZZ = -54. + 126.25 * (1. - cos(th))
        ww, hh, _ = last_section(ZZ)
        X_perim = ww * np.tanh(sin(th) * 36.) - s * 2.2 * bell(ZZ - 164., 38.)
        toe_spring = 3.5 * smooth((ZZ - 160.) / 40.)
        out_prof = [(0., .001), (0., .98), (.16, 1.045), (.84, 1.050), (1., 1.035)]
        yo = np.array([p[0] for p in out_prof])[:, None]
        so = np.array([p[1] for p in out_prof])[:, None]
        V_out = local(X_perim * so, toe_spring + (5.8 - toe_spring) * yo, (ZZ - 70.) * so + 70.)
        panel('浅焦糖防滑大底', V_out, out_gum, 1, col, 0., flip=True)

        cup_prof = [(0., 1.028), (.18, 1.052), (.75, 1.048), (.92, 1.026), (1., .985)]
        ye = np.array([p[0] for p in cup_prof])[:, None]
        se_p = np.array([p[1] for p in cup_prof])[:, None]
        V_cup = local(X_perim * se_p, 5.2 + (hh + 2.4 - 5.2) * ye, (ZZ - 70.) * se_p + 70.)
        panel('米白硫化包边中底', V_cup, sole_cream, 1, col, 0., flip=True)
        running('中底车缝明线', [V_cup[-2] + local_vec(0., 0.2, 0.)], stitch_m, .22, 3.0)

        # Padded leather tongue + stitched eyestay strips + 24 metal eyelets + 3D woven shoelaces & bow
        ut_t, vt_t = np.meshgrid(np.linspace(-1., 1., 35), np.linspace(0., 1., 42))
        zt_t = 144. - vt_t * 108.
        w_t = 17.0 + 10.2 * smooth(vt_t / .70) - 3.6 * smooth((vt_t - .84) / .16)
        xt_t = w_t * ut_t - s * 1.5 * bell(zt_t - 150., 32.)
        _, _, t_tt = last_section(zt_t)
        yt_t = t_tt + 0.5 + 5.2 * smooth((vt_t - .56) / .44) - 4.0 * (ut_t ** 2) * (1. - .35 * smooth((vt_t - .75) / .25))
        zt_t = zt_t - 4.2 * (ut_t ** 2) * smooth((vt_t - .78) / .22)
        V_tongue = local(xt_t, yt_t, zt_t)
        panel('牛皮鞋舌', V_tongue, leath, 2, col, 2.8)

        eye_z_list = [132., 118., 104., 90., 76., 62.]
        eye_pts = {-1: [], 1: []}
        eye_nrms = {-1: [], 1: []}
        for se in (-1, 1):
            ue, ve = np.meshgrid(np.linspace(0., 1., 14), np.linspace(0., 1., 48))
            ze = 144. - ve * 92.
            b_in = se * (.22 + .18 * smooth(ve / .85))
            b_out = se * (.54 + .14 * smooth(ve / .85))
            be = b_in + (b_out - b_in) * ue
            Ve = upper_pt(be, ze, lift=1.65 + .50 * sin(ue * pi))
            Ve[:, :, 1] += 2.0 * smooth((ve - .55) / .45)
            panel('皮质鞋眼片', Ve, leath, 2, col, 1.30, flip=se < 0)
            running('鞋眼片明线', [Ve[:, -2] + local_vec(se * .45, .65, 0)], stitch_m, .18, 2.4)
            for ze_i in eye_z_list:
                ve_i = (144. - ze_i) / 92.
                be_i = se * (.36 + .16 * smooth(ve_i / .85))
                pe = upper_pt(np.array(be_i), np.array(ze_i), lift=2.45)
                pe[1] += 2.0 * smooth((ve_i - .55) / .45)
                ne = upper_nrm(np.array(be_i), np.array(ze_i))
                eyelet_grommet('金属鞋眼', pe, ne, 3.15, 1.75, 1.25, eye_m, hole_m, col)
                eye_pts[se].append(pe)
                eye_nrms[se].append(ne)

        def tongue_y(zv):
            vv = np.clip((144. - zv) / 108., 0., 1.)
            _, _, tt = last_section(zv)
            return float(tt + 0.5 + 5.2 * smooth((vv - .56) / .44))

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

        p_bar, u_bar = make_lace(eye_pts[-1][0], eye_nrms[-1][0], eye_pts[1][0], eye_nrms[1][0], eye_z_list[0], 2.9)
        flat_ribbon('鞋带 · 底横段', p_bar, u_bar, 6.4, 1.40, lace_m, col)
        for k in range(5):
            zm = .5 * (eye_z_list[k] + eye_z_list[k + 1])
            oa = 4.0 if (k % 2 == 0) else 2.4
            ob = 2.4 if (k % 2 == 0) else 4.0
            pa, ua = make_lace(eye_pts[-1][k], eye_nrms[-1][k], eye_pts[1][k + 1], eye_nrms[1][k + 1], zm, oa)
            pb, ub = make_lace(eye_pts[1][k], eye_nrms[1][k], eye_pts[-1][k + 1], eye_nrms[-1][k + 1], zm, ob)
            flat_ribbon('鞋带 · 交叉段A', pa, ua, 6.4, 1.40, lace_m, col)
            flat_ribbon('鞋带 · 交叉段B', pb, ub, 6.4, 1.40, lace_m, col)

        z_knot = 59.5
        P_knot = local(0., tongue_y(z_knot) + 5.4, z_knot)
        N_knot = local_vec(0., .86, .50)
        for se in (-1, 1):
            pf, uf = make_lace(eye_pts[se][5], eye_nrms[se][5], P_knot, N_knot, 60.5, 4.4)
            flat_ribbon('鞋带 · 结引段', pf, uf, 6.2, 1.38, lace_m, col)
        tk = np.linspace(0., 2. * pi, 24)
        flat_ribbon('鞋带 · 中心结', P_knot + local_vec(4.6 * cos(tk), 3.4 * sin(tk) + 1.2, 3.2 * cos(tk + .7)),
                    local_vec(cos(tk), sin(tk), .35 * np.ones_like(tk)), 7.0, 2.4, lace_m, col, 12)
        for se in (-1, 1):
            asym = 1.05 if (se * s > 0) else .96
            tl = np.linspace(0., 1., 35)
            ph_l = tl * 2. * pi
            lx = se * (30. * asym) * (sin(tl * pi) ** .85) * (1. + .08 * sin(ph_l))
            ly = 5.8 * sin(tl * pi) * cos(tl * pi - .25) - 9.8 * (sin(tl * pi) ** 1.65) - 1.8 * sin(ph_l)
            lz = 2.4 * sin(tl * pi) + 11.8 * sin(ph_l) * sin(tl * pi) + 2.0 * (se * s) * sin(tl * pi)
            flat_ribbon('鞋带 · 蝴蝶结耳', P_knot + local_vec(lx, ly, lz),
                        local_vec(.34 * se * sin(tl * pi), .74 + .18 * cos(ph_l), .54 * cos(tl * pi - .35)), 6.4, 1.38, lace_m, col)
            tt_l = np.linspace(0., 1., 29)
            z_tl = z_knot + 4.0 + 34.0 * tt_l
            b_tl = se * (.12 + .46 * (tt_l ** .85) + .06 * sin(tt_l * pi) * asym)
            tail_pts = upper_pt(b_tl, z_tl, lift=5.0 * (1. - .40 * tt_l) + 1.4 * sin(tt_l * pi))
            tail_pts[0] = P_knot + local_vec(se * 2.0, -1.0, 2.0)
            tail_up = np.broadcast_to(local_vec(.42 * se, .78, .45), tail_pts.shape)
            flat_ribbon('鞋带 · 垂尾', tail_pts[:-4], tail_up[:-4], 6.1, 1.32, lace_m, col)
            tubes('鞋带头箍', [tail_pts[-5:]], 1.20, aglet_m, col)

        # Ankle & shoe collar lining cleanly tucked inside straight denim hem
        a_an, y_an = np.meshgrid(np.arange(66) * 2 * pi / 66, np.linspace(50, 120, 30))
        w_an, r_an, c_an = spline([[50, 19.5, 30.5, 6], [76, 22.0, 32.5, 4.5], [120, 25.5, 31.5, -2.0]], y_an)
        ankles = local(w_an * sin(a_an), y_an, c_an + r_an * cos(a_an))
        ao = mesh('踝部', ankles, grid(*a_an.shape), derm, '08  手与指甲', 2)
        point_color(ao.data, 'Dermis', lin(np.broadcast_to([.825, .640, .535], ankles.shape).reshape(-1, 3)))

        theta_c = np.linspace(0., 2. * pi, 85)
        xf = 26.0 * sin(theta_c)
        zf = 4. + 40.5 * cos(theta_c)
        wf, hf, tf = last_section(zf)
        uf = np.arcsin(np.clip(sp((xf + s * 2.2 * bell(zf - 164., 38.)) / np.maximum(wf, 1e-3), 1 / .84), -1., 1.))
        edge = upper_pt(uf, zf)
        edge[:, 1] -= bell((zf - 10.) / 32., 1.15) * smooth((np.abs(uf) - .35) / .45) * 11.0
        edge[:, 1] += 2.0
        tubes('小白鞋鞋口滚边', [edge], 2.5, lining, col)
        ti_c, yi_c = np.meshgrid(np.linspace(0., 2. * pi, 65), np.linspace(0., 1., 8))
        in_V = local((25.5 * sin(ti_c)) * (.92 + .08 * yi_c), 44. + 22. * yi_c, 4. + (39.0 * cos(ti_c)) * (.92 + .08 * yi_c))
        panel('鞋内衬壁', in_V, lining, 1, col, 0.)


def build():
    for o in list(bpy.context.scene.objects):
        if o.name.startswith(('Hand.', 'Shoe.', 'Ankle.', 'Stitch.', 'Trousers.')):
            bpy.data.objects.remove(o, do_unlink=True)
    hands()
    jeans()
    shoes()
