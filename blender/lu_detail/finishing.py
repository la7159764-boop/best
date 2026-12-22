"""Lu's sculpted masculine hands (10 natural nails), deep navy slim-straight cotton twill chinos (#222E40)
with waistband/fly/belt loops, and black full-grain calfskin casual Derby shoes (#202226) with waxed laces & eyelets."""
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
        # Scaled cleanly for 1.785 m male hand proportions, aligned to Harrington cuffs (C = 258 mm, y_cuff = 870 mm)
        xx = (x * 1.18 + .16 * z + 2.2 + 5.0 * smooth((-y - 31) / 49.) + 2.6 * bell(y + 64, 29))
        xx += 3.0 * bell(y + 109, 19) * smooth((z + 15) / 24)
        zz = (z * .98 - .34 * x)
        xx += wrist * 4.0
        X = 5.0 + side * (252. + xx)
        Y = 888. + y * 1.02 - 13.0 * bell(z - 67., 13.) * smooth((-y - 36) / 32)
        Z = 12.0 + zz - .08 * y
        V = xyz(X, Y, Z)
        V[:, 0] += side * 4.0 * bell(z - 44, 8.5) * smooth((-y - 81) / 54.)
        V[:, 2] -= 3.8 * bell(z + 32, 7.9) * smooth((-y - 68) / 45.)
        if side < 0:
            Q = Q[:, ::-1]
        hand = mesh('掌指 · ' + ('左' if side > 0 else '右'), V, Q, flesh_mat, '08  手与指甲', 2)
        a = np.clip((x + 11.) / 20., 0., 1.)
        hot = bell(y + 87, 8) + .68 * bell(y + 111., 5.5) + .52 * bell(y + 139., 6.8)
        col = mix([.785, .598, .492], [.742, .548, .452], .30 + .28 * a)
        col = mix(col, [.775, .488, .438], np.clip(.48 * hot + .40 * bell(y + 152, 9.5), 0, 1))
        col = mix(col, [.705, .515, .425], .30 * wrist)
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
            col = mix(col, [.66, .40, .33], .22 * cut)
            col = mix(col, [.84, .65, .60], nail)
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
            size = [4.25, 3.55, 3.72, 3.48, 2.98][k]
            s0 = size * (.97 - .30 * (2 * t - 1) ** 4) * u
            h0 = 1.85 + t * (9.8 if k != 4 else 8.2) + .72 * u * u * (1 - 2.15 * t)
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


def navy_chino_mat():
    """Deep navy combed cotton twill chinos (#222E40) — layered matte twill weave, zero plastic sheen."""
    import sys
    if str(HERE.parent) not in sys.path:
        sys.path.insert(0, str(HERE.parent))
    from common_rig import woven_trouser_material
    return woven_trouser_material(Graph, lin, wave, 'navy_twill', '深藏青斜纹休闲裤 · 精梳立体斜纹', [.092, .128, .195])


def navy_chinos():
    mat = navy_chino_mat()
    stitch = material('休闲裤明线 · 深藏青', [.20, .26, .36], .68, sheen=.35)
    btn_m = material('裤腰扣 · 哑黑牛角', [.10, .11, .13], .26, coat=.22, spec=.46)
    col = '07  深藏青修身直筒休闲裤'
    sim = dict(np.load(W / 'cloth_sim_result.npz'))

    for side in [-1, 1]:
        s = side
        K = '左休闲裤管' if side < 0 else '右休闲裤管'
        V = sim['pant_L' if side < 0 else 'pant_R'].copy()
        V[:, -1] = V[:, 0]
        N = grid_normals(V)
        panel(K, V, mat, 2, col, 1.45, flip=s < 0, ring=True)
        running('休闲裤侧缝线', [V[:, 58] + N[:, 58] * .80], stitch, .18, 3.0, col)
        running('休闲裤脚锁边线', [V[3] + N[3] * .85], stitch, .18, 2.8, col)

    # Structured waistband + front fly shield wrapping cleanly outside leg tops (y = 855..992)
    t_w, u_w = np.meshgrid(np.linspace(0., 2. * pi, 129), np.linspace(0., 1., 12))
    yw = 950.0 + u_w * 42.0
    rx_w = 176.0 - 8.0 * u_w
    rz_w = 114.0 - 4.0 * u_w
    xw = 5.0 + rx_w * sin(t_w)
    zw = -4.0 + rz_w * sp(cos(t_w), .72)
    panel('休闲裤腰头', xyz(xw, yw, zw), mat, 2, col, 2.0, ring=True)
    ellipsoid('休闲裤腰扣', np.array([5.0, 972.0, 112.5]), [6.5, 6.5, 2.2], btn_m, col, 22, 14)

    # Center front fly shield & J-stitch tucked flush with chino front (zero sticking-out rectangle!)
    uf, vf = np.meshgrid(np.linspace(-1., 1., 13), np.linspace(0., 1., 22))
    yf = 862.0 + vf * 95.0
    xf = 5.0 + uf * 20.0 * (0.65 + 0.35 * smooth(vf / 0.32))
    zf = 99.5 + 3.5 * vf + 1.4 * (1. - uf * uf) - 6.5 * (1. - smooth(vf / 0.30))
    panel('休闲裤前门襟护片', xyz(xf, yf, zf), mat, 2, col, 1.1)
    j_t = np.linspace(0., 1., 24)
    j_pts = xyz(5.0 + 14.0 - 12.0 * smooth((0.25 - j_t) / 0.25), 870.0 + j_t * 82.0, 102.0 + 3.2 * j_t)
    running('门襟J字明线', [j_pts], stitch, .19, 2.6, col)


def calfskin_mat(name, base, rough=.24, coat=.24):
    """Fine full-grain smooth calfskin leather for black Derby shoes."""
    g = Graph(name)
    v = g.node('TexCoord', -1260, 0).outputs['Object']
    grain = g.node('TexVoronoi', -960, -240, '头层牛皮细纹')
    g.link(v, grain, 0)
    grain.inputs['Scale'].default_value = 1150.
    scuff = g.noise(v, 24., -960, 260, 3.4)
    crease = g.noise(v, 55., -960, -40, 4.0)
    ao = g.node('AmbientOcclusion', -640, 820)
    ao.samples = 10
    ao.inputs['Distance'].default_value = .015
    ao_fac = g.ramp(ao.outputs['AO'], [(.18, (.45, .46, .48, 1)), (.88, (1., 1., 1., 1))], -340, 820)
    c0 = g.ramp(scuff, [(.15, lin(np.array(base) * .88)), (.85, lin(np.array(base) * 1.12))], -420, 260)
    col = g.mix(c0, ao_fac, .78, 120, 420, 'MULTIPLY')
    b1 = g.bump(crease, .00018, .20, -140, -160)
    b = g.bump(grain.outputs[0], .00010, .38, 100, -220, b1)
    r_v = g.op(g.op(scuff, .08, 'MULTIPLY', -200, 40), rough, 'ADD', 40, 40)
    bs = g.bs(col, r_v, spec=.52, coat=coat, bump=b)
    bs.inputs['Coat Roughness'].default_value = .16
    g.mat.diffuse_color = lin(base)
    return g.mat


def waxed_lace_mat():
    g = Graph('打蜡棉鞋带 · 炭黑')
    uv = g.node('UVMap', -1400, 400)
    uv.uv_map = 'Cut'
    w1 = wave(g, uv.outputs[0], 540., -760, 440, 'X', dist=0.25)
    col = g.ramp(w1, [(.15, lin([.065, .068, .074])), (.85, lin([.115, .120, .130]))], -320, 440)
    b = g.bump(w1, .00022, .55, 80, -120)
    g.bs(col, .38, spec=.44, coat=.16, bump=b)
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
    cx = .5 * width * sp(cos(th), .78)
    cy = .5 * thick * sp(sin(th), .82)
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


def derby_shoes():
    """Black full-grain leather casual Derby shoes (#202226) sized for 1.785 m male stature (EU43, ~282 mm)."""
    calf_blk = calfskin_mat('头层小牛皮 · 哑光深黑', (.095, .100, .110), rough=.23, coat=.28)
    quarter_blk = calfskin_mat('德比鞋帮牛皮 · 深黑', (.088, .092, .102), rough=.26, coat=.24)
    welt_m = calfskin_mat('沿条与中底 · 炭黑', (.105, .108, .116), rough=.38, coat=.10)
    out_blk = calfskin_mat('防滑橡胶大底 · 哑黑', (.075, .078, .084), rough=.50, coat=.04)
    lace_m = waxed_lace_mat()
    eye_m = material('鞋眼圈 · 暗枪灰', [.24, .25, .28], .24, metal=.86, spec=.58)
    aglet_m = material('鞋带头 · 黑铬', [.16, .17, .19], .22, metal=.82, spec=.56)
    hole_m = material('鞋眼暗孔', [.04, .04, .05], .88)
    lining = material('德比鞋内衬 · 深咖皮', [.18, .14, .12], .60)
    stitch_m = material('沿条车线 · 暗灰', [.26, .27, .30], .62, sheen=.35)
    sock_m = material('深藏青短袜', [.10, .13, .19], .78, sheen=.42)
    col = '09  黑色德比休闲皮鞋'

    for s in [-1, 1]:
        offset = -103.0 if s < 0 else 109.0
        a_yaw = .095 * s
        ca, sa = cos(a_yaw), sin(a_yaw)

        def local(x, y, z):
            return xyz(offset + x * ca + z * sa, y, z * ca - x * sa)

        def local_vec(vx, vy, vz):
            return xyz(vx * ca + vz * sa, vy, vz * ca - vx * sa)

        def last_section(z):
            # Sleek rounded-almond casual Derby shoe last (~282 mm length)
            return spline([
                [-62, .001, 28.0, 80.], [-55, 19.0, 27.6, 82.], [-42, 30.5, 27.0, 82.], [-18, 35.8, 26.2, 76.],
                [10, 37.5, 25.4, 72.], [42, 39.5, 24.4, 77.], [74, 43.2, 23.4, 82.], [106, 46.5, 22.4, 70.],
                [138, 48.2, 21.8, 58.], [168, 46.5, 21.6, 49.0], [190, 41.5, 22.0, 42.5],
                [206, 33.5, 22.8, 36.5], [216, 22.0, 23.6, 30.5], [221, 10.5, 24.4, 25.0], [223.5, .001, 24.8, 20.5]
            ], z)

        def upper_pt(u, z, lift=0.):
            w, h, t = last_section(z)
            xc = w * sp(sin(u), .86) - s * 2.5 * bell(z - 185., 44.)
            hh = h + (t - h) * np.maximum(0., cos(u)) ** (.56 + .16 * bell(z - 75., 76.))
            if np.any(lift):
                xc += lift * sin(u)
                hh += lift * np.maximum(0., cos(u))
            return local(xc, hh, z)

        def upper_nrm(u, z):
            du, dz = 1e-2, .5
            n = np.cross(upper_pt(u + du, z) - upper_pt(u - du, z), upper_pt(u, z + dz) - upper_pt(u, z - dz))
            n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
            return -n if np.mean(n[..., 1]) < 0 else n

        # Smooth one-piece calfskin vamp & upper
        b_g, u_g = np.meshgrid(np.linspace(-pi / 2, pi / 2, 95), np.linspace(0., 1., 136))
        z_g = -62. + u_g * 285.5
        w_g, h_g, t_g = last_section(z_g)
        V_up = upper_pt(b_g, z_g)
        collar_dip = bell((z_g - 12.) / 34., 1.15) * smooth((np.abs(b_g) - .35) / .45)
        V_up[:, :, 1] -= collar_dip * 12.5
        V_up[-1, :, 1] = h_g[-1, :] + (t_g[-1, :] - h_g[-1, :]) * np.maximum(0., cos(b_g[-1, :])) ** .60 - 1.0
        panel('德比小牛皮鞋面', V_up, calf_blk, 2, col, 1.35)

        # Open-lacing Derby quarter panels flanking both sides of the instep!
        for se in (-1, 1):
            uq, vq = np.meshgrid(np.linspace(0., 1., 18), np.linspace(0., 1., 44))
            zq = -58. + vq * (162. - 20. * uq)
            bq = se * (0.26 + uq * (pi / 2 - 0.26))
            Vq = upper_pt(bq, zq, lift=1.55 * smooth((1. - uq) / .20) + .35)
            Vq[:, :, 1] -= bell((zq - 12.) / 34., 1.15) * smooth((np.abs(bq) - .35) / .45) * 12.5
            panel('德比开放鞋耳帮片', Vq, quarter_blk, 2, col, 1.15, flip=se < 0)
            running('德比鞋耳车线', [upper_pt(bq[:, 0], zq[:, 0], lift=1.8)], stitch_m, .16, 2.4, col)

        # Smooth rounded-almond Goodyear-welted Derby sole & dress heel (zero toe fin pinch!)
        th = np.linspace(0., 2. * pi, 201)
        ZZ = -62. + 142.75 * (1. - cos(th))
        ww, hh, _ = last_section(ZZ)
        X_perim = ww * np.tanh(sin(th) * 36.) - s * 2.5 * bell(ZZ - 185., 44.)
        toe_spring = 3.2 * smooth((ZZ - 182.) / 44.)
        arch_lift = 3.2 * bell(ZZ - 42., 26.)
        out_prof = [(0., .001), (0., .98), (.18, 1.055), (.85, 1.060), (1., 1.045)]
        yo = np.array([p[0] for p in out_prof])[:, None]
        so = np.array([p[1] for p in out_prof])[:, None]
        y_bot_s = np.maximum(toe_spring, arch_lift)
        V_out = local(X_perim * so, y_bot_s + (8.0 - y_bot_s) * yo, (ZZ - 78.) * so + 78.)
        panel('防滑橡胶大底', V_out, out_blk, 1, col, 0., flip=True)

        welt_prof = [(0., 1.042), (.22, 1.068), (.76, 1.062), (.92, 1.032), (1., .985)]
        yw_p = np.array([p[0] for p in welt_prof])[:, None]
        sw_p = np.array([p[1] for p in welt_prof])[:, None]
        V_welt = local(X_perim * sw_p, 7.2 + (hh + 2.4 - 7.2) * yw_p, (ZZ - 78.) * sw_p + 78.)
        panel('德比沿条鞋底', V_welt, welt_m, 1, col, 0., flip=True)
        running('沿条压线', [V_welt[-2] + local_vec(0., 0.3, 0.)], stitch_m, .20, 2.8, col)

        # Padded leather collar opening + dark navy dress sock rising smoothly inside chino hem
        tc, uc = np.meshgrid(np.linspace(-pi, pi, 89), np.linspace(0., 1., 14))
        yc = 68.0 + uc * 14.0 - 8.0 * bell(sin(tc), .55) * (1. - uc)
        xc_in = (28.0 + 4.5 * (1. - uc)) * sin(tc)
        zc_in = 8.0 + (46.0 + 4.0 * (1. - uc)) * cos(tc)
        panel('德比鞋口皮内衬', local(xc_in, yc, zc_in), lining, 1, col, 1.2, ring=True)

        ta, ua = np.meshgrid(np.linspace(-pi, pi, 73), np.linspace(0., 1., 22))
        ya = 68.0 + ua * 56.0
        xa = (30.5 + 3.0 * ua) * sin(ta)
        za = 10.0 + (34.5 + 2.0 * ua) * cos(ta)
        panel('深藏青短袜筒', local(xa, ya, za), sock_m, 1, col, 0., ring=True)

        # Sculpted calfskin Derby tongue tucked cleanly beneath the waxed laces
        ut_g, vt_g = np.meshgrid(np.linspace(-1., 1., 19), np.linspace(0., 1., 26))
        zt_g = 132. - vt_g * 74.
        bt_g = ut_g * (.28 + .06 * vt_g)
        Vt = upper_pt(bt_g, zt_g, lift=1.0 + 1.8 * (vt_g ** 1.4))
        Vt[:, :, 1] += 2.5 * (vt_g ** 1.6)
        panel('德比牛皮鞋舌', Vt, calf_blk, 2, col, 1.2)

        # 4 pairs of subtle dark-gunmetal Derby eyelets placed prominently across the instep + waxed laces + neat bow!
        z_eyes = [128., 112., 96., 80.]
        eye_L, eye_R, nrm_L, nrm_R = [], [], [], []
        for idx_e, ze in enumerate(z_eyes):
            b_e = 0.34 + 0.02 * idx_e
            for se, elist, nlist in [(-1, eye_L, nrm_L), (1, eye_R, nrm_R)]:
                pe = upper_pt(se * b_e, ze, lift=2.1)
                ne = upper_nrm(se * b_e, ze)
                elist.append(pe)
                nlist.append(ne)
                eyelet_grommet(f'德比鞋眼 · {idx_e+1}', pe, ne, 2.35, 1.25, 0.75, eye_m, hole_m, col)

        # Bottom horizontal bar + 3 crisp criss-cross waxed lace passes arcing cleanly OVER the leather tongue!
        def lace_pass(p0, n0, p1, n1, arch=5.8, npts=22, nm='德比鞋带'):
            tt = np.linspace(0., 1., npts)[:, None]
            mid_n = (n0 + n1) * 0.5
            mid_n /= np.maximum(np.linalg.norm(mid_n), 1e-8)
            pts = (1. - tt) * (p0 + n0 * 1.4) + tt * (p1 + n1 * 1.4) + mid_n * (arch * sin(tt * pi))
            flat_ribbon(nm, pts, np.broadcast_to(mid_n, pts.shape), width=3.8, thick=1.9, mat=lace_m, col=col)

        lace_pass(eye_L[0], nrm_L[0], eye_R[0], nrm_R[0], arch=4.5, nm='德比底带')
        for k in range(len(z_eyes) - 1):
            lace_pass(eye_L[k], nrm_L[k], eye_R[k + 1], nrm_R[k + 1], arch=5.6, nm=f'德比交叉鞋带A{k}')
            lace_pass(eye_R[k], nrm_R[k], eye_L[k + 1], nrm_L[k + 1], arch=7.2, nm=f'德比交叉鞋带B{k}')

        # Neat compact knot & flat Derby bow sitting cleanly on top of the tongue below the chino cuff!
        knot_c = 0.5 * (eye_L[-1] + eye_R[-1]) + 0.5 * (nrm_L[-1] + nrm_R[-1]) * 6.5
        ellipsoid('德比鞋带结', knot_c, [4.2, 3.2, 3.4], lace_m, col, 18, 12)
        for se in (-1, 1):
            tl = np.linspace(0., 2. * pi, 36)
            lx = se * (12.0 * (1. - cos(tl)) + 4.0 * sin(tl))
            ly = 2.5 * sin(tl) - 3.0 * (1. - cos(tl)) * 0.5
            lz = -7.0 * sin(tl) + 3.0 * (1. - cos(tl))
            loop_pts = knot_c + local_vec(lx, ly, lz)
            flat_ribbon(f'德比鞋带环{se}', loop_pts, np.tile(np.array([0., 1., 0.]), (len(tl), 1)), 3.2, 1.5, lace_m, col)

            tt = np.linspace(0., 1., 18)
            tx = se * (3.0 + 18.0 * tt)
            ty = -2.0 - 11.0 * (tt ** 1.4)
            tz = 1.0 + 14.0 * tt
            tail_pts = knot_c + local_vec(tx, ty, tz)
            flat_ribbon(f'德比鞋带垂尾{se}', tail_pts[:-3], np.tile(np.array([0., 1., 0.]), (len(tt) - 3, 1)), 3.1, 1.5, lace_m, col)
            tubes(f'德比鞋带头{se}', [tail_pts[-4:]], 1.15, aglet_m, col)


def build():
    hands()
    navy_chinos()
    derby_shoes()
