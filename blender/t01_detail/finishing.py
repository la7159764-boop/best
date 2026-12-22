"""Teacher Lin's sculpted graceful female hands (10 natural nails), deep navy high-waist slim-straight cigarette
dress trousers (#1F2D42, using common_rig matte woven twill), and black low block-heel classic square-toe pumps."""
import sys
from tailor import *
from surface import *
sys.path.insert(0, str(HERE.parent))
from common_rig import woven_trouser_material


def mix(a, b, t):
    return np.asarray(a) * (1. - t[..., None]) + np.asarray(b) * t[..., None]


def flesh():
    g = Graph('手部 · 女性自然皮纹')
    vec = g.node('TexCoord', -1260, -146).outputs['Object']
    c = g.attrib('Dermis', -795, 586)
    pores = g.node('TexVoronoi', -1020, -560, '皮丘微网')
    g.link(vec, pores, 0)
    pores.feature = 'DISTANCE_TO_EDGE'
    pores.inputs['Scale'].default_value = 920.
    p_ramp = g.ramp(pores.outputs[0], [(0., (.18, .18, .18, 1)), (.14, (.68, .68, .68, 1)), (.48, (.95, .95, .95, 1))], -740, -560)
    micro = g.noise(vec, 1900, -664, -310, 3.4)
    fine_crease = g.noise(vec, 340, -753, -90, 4.5)
    n = g.noise(vec, 42., -753, 110, 4.)
    pigment = g.ramp(n, [(.18, (.86, .80, .77, 1)), (.84, (1.08, 1.03, 1.01, 1))], -416, 120)
    tone = g.mix(c, pigment, .42, 66, 531, 'MULTIPLY')
    h_micro = g.mix(p_ramp, micro, .38, -420, -420)
    b1 = g.bump(fine_crease, .00028, .20, -243, -180)
    b = g.bump(h_micro, .00016, .48, 86, -142, b1)
    r_var = g.op(g.op(n, .22, 'MULTIPLY', -320, 250), .34, 'ADD', -80, 250)
    bs = g.bs(tone, r_var, sub=.26, scale=.00130, spec=.28, coat=.03, bump=b)
    bs.inputs['Coat Roughness'].default_value = .28
    return g.mat


def nail_shader():
    g = Graph('半透明优雅指甲板')
    uv = g.node('UVMap', -1180, 320)
    uv.uv_map = 'Cut'
    sep = g.node('SeparateXYZ', -960, 320)
    g.link(uv.outputs[0], sep, 0)
    t_len = g.op(sep.outputs['Y'], 105., 'MULTIPLY', -740, 380)
    col = g.ramp(t_len, [(0.0, lin([.94, .89, .85])), (.14, lin([.90, .76, .73])), (.74, lin([.88, .69, .66])),
                         (.88, lin([.93, .84, .80])), (1.0, lin([.90, .78, .74]))], -460, 420)
    ridge = g.node('TexWave', -740, -120)
    ridge.wave_type = 'BANDS'
    ridge.bands_direction = 'X'
    g.link(uv.outputs[0], ridge, 0)
    ridge.inputs['Scale'].default_value = 1400.
    ridge.inputs['Distortion'].default_value = .35
    b = g.bump(ridge.outputs[0], .000040, .14, -220, -120)
    bs = g.bs(col, .24, spec=.42, sub=.22, scale=.00065, coat=.34, bump=b)
    bs.inputs['Coat Roughness'].default_value = .14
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
            P += off * factor[:, None] * [.22, .12, .08]
            P[:, 1] -= .38 * factor
        x, y, z = P.T.copy()
        wrist = smooth((y + 36.) / 34.)
        # Graceful slender female hand proportions (1.652 m, aligned to blazer cuff at C = 218 mm, y = 852 mm)
        xx = (x * .98 + .14 * z + 1.8 + 4.2 * smooth((-y - 31) / 49.) + 2.2 * bell(y + 64, 29))
        xx += 2.4 * bell(y + 109, 19) * smooth((z + 15) / 24)
        zz = (z * .88 - .30 * x)
        xx += wrist * 3.2
        X = 5.0 + side * (218. + xx)
        Y = 860. + y * .94 - 11.5 * bell(z - 67., 13.) * smooth((-y - 36) / 32)
        Z = 10.0 + zz - .08 * y
        V = xyz(X, Y, Z)
        V[:, 0] += side * 3.4 * bell(z - 44, 8.5) * smooth((-y - 81) / 54.)
        V[:, 2] -= 3.2 * bell(z + 32, 7.9) * smooth((-y - 68) / 45.)
        if side < 0:
            Q = Q[:, ::-1]
        hand = mesh('掌指 · ' + ('左' if side > 0 else '右'), V, Q, flesh_mat, '08  手与指甲', 2)
        a = np.clip((x + 11.) / 20., 0., 1.)
        hot = bell(y + 87, 8) + .68 * bell(y + 111., 5.5) + .52 * bell(y + 139., 6.8)
        col = mix([.825, .648, .545], [.785, .598, .502], .30 + .28 * a)
        col = mix(col, [.815, .535, .488], np.clip(.45 * hot + .38 * bell(y + 152, 9.5), 0, 1))
        col = mix(col, [.745, .565, .475], .28 * wrist)
        for j in range(5):
            tip = J[j, -1]
            delta = J[j, -2] - tip
            delta /= np.linalg.norm(delta)
            offset = P - tip
            orient = np.array([.68, 0, .74]) if j == 0 else np.array([1., .0, -.077])
            width = np.cross(delta, orient)
            width /= np.linalg.norm(width)
            span = offset @ width
            nail = smooth((4.6 - np.abs(span)) / .9) * smooth(((offset @ delta) - 1.35) / .95) * smooth((11.5 - offset @ delta) / 1.35)
            nail *= smooth(((offset @ orient) - .65) / 2.6) * smooth((16 - np.linalg.norm(offset, axis=1)) / 3.)
            col = mix(col, [.88, .70, .66], nail)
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
            size = [3.65, 3.05, 3.20, 3.00, 2.55][k]
            s0 = size * (.97 - .30 * (2 * t - 1) ** 4) * u
            h0 = 1.75 + t * (9.2 if k != 4 else 7.6) + .70 * u * u * (1 - 2.15 * t)
            if k == 0:
                h0 += 1.0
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


def cigarette_trousers():
    mat = woven_trouser_material(Graph, lin, wave, 'navy_twill', '深藏蓝烟管西裤 · 精纺羊毛', [.105, .150, .232])
    stitch = material('西裤细线 · 深藏蓝', [.18, .24, .34], .68, sheen=.35)
    col = '07  深藏蓝高腰烟管西裤'
    sim = dict(np.load(W / 'cloth_sim_result.npz'))

    for side in [-1, 1]:
        s = side
        K = '左烟管裤管' if side < 0 else '右烟管裤管'
        V = sim['pant_L' if side < 0 else 'pant_R'].copy()
        V[:, -1] = V[:, 0]
        N = grid_normals(V)
        panel(K, V, mat, 2, col, 1.35, flip=s < 0, ring=True)
        running('西裤侧缝暗线', [V[:, 58] + N[:, 58] * .72], stitch, .15, 3.0, col)

    # High-waist tailored trouser waistband + clean hidden hook-and-bar front placket
    t_w, u_w = np.meshgrid(np.linspace(0., 2. * pi, 129), np.linspace(0., 1., 12))
    yw = 964.0 + u_w * 42.0
    rx_w = 158.0 - 8.0 * u_w
    rz_w = 104.0 - 4.0 * u_w
    panel('烟管西裤高腰头', xyz(5.0 + rx_w * sin(t_w), yw, -4.0 + rz_w * sp(cos(t_w), .72)), mat, 2, col, 1.9, ring=True)

    uf, vf = np.meshgrid(np.linspace(-1., 1., 13), np.linspace(0., 1., 22))
    yf = 875.0 + vf * 95.0
    xf = 5.0 + uf * 18.0
    zf = 94.0 + 3.2 * vf + 1.2 * (1. - uf * uf)
    panel('西裤前门襟护片', xyz(xf, yf, zf), mat, 2, col, 1.1)


def calfskin_pump_mat(name='头层小牛皮 · 经典哑黑', base=(.085, .088, .096)):
    g = Graph(name)
    v = g.node('TexCoord', -1260, 0).outputs['Object']
    grain = g.node('TexVoronoi', -960, -240, '小牛皮细纹')
    g.link(v, grain, 0)
    grain.inputs['Scale'].default_value = 1250.
    scuff = g.noise(v, 28., -960, 260, 3.4)
    ao = g.node('AmbientOcclusion', -640, 820)
    ao.samples = 10
    ao.inputs['Distance'].default_value = .014
    ao_fac = g.ramp(ao.outputs['AO'], [(.18, (.44, .45, .48, 1)), (.88, (1., 1., 1., 1))], -340, 820)
    c0 = g.ramp(scuff, [(.15, lin(np.array(base) * .88)), (.85, lin(np.array(base) * 1.12))], -420, 260)
    col = g.mix(c0, ao_fac, .78, 120, 420, 'MULTIPLY')
    b = g.bump(grain.outputs[0], .00009, .34, 100, -220)
    bs = g.bs(col, .21, spec=.54, coat=.34, bump=b)
    bs.inputs['Coat Roughness'].default_value = .14
    g.mat.diffuse_color = lin(base)
    return g.mat


def square_toe_pumps():
    """Black low block-heel classic square-toe leather pumps (#1D1E22) sized for 1.652 m female stature (EU37, ~244 mm)."""
    calf = calfskin_pump_mat('头层小牛皮 · 经典哑黑', (.085, .088, .096))
    heel_m = calfskin_pump_mat('低粗鞋跟 · 哑黑皮包跟', (.075, .078, .086))
    sole_m = material('皮鞋真皮大底 · 深炭黑', [.07, .07, .08], .48)
    insole_m = material('单鞋羊皮垫脚 · 暖驼米', [.76, .66, .56], .52)
    derm = flesh()
    col = '09  黑色低粗跟方头单鞋'

    for s in [-1, 1]:
        offset = -84.0 if s < 0 else 90.0
        a_yaw = .085 * s
        ca, sa = cos(a_yaw), sin(a_yaw)

        def local(x, y, z):
            return xyz(offset + x * ca + z * sa, y, z * ca - x * sa)

        def pump_last(z):
            # Feminine EU37 square-toe pump last (~244 mm, elevated heel pitch: heel base y=30mm, ball y=7mm!)
            return spline([
                [-54, .001, 31.0, 86.], [-48, 17.5, 31.0, 87.], [-36, 26.0, 30.5, 86.], [-16, 28.5, 29.0, 72.],
                [12, 29.0, 24.5, 58.], [44, 32.0, 17.5, 50.], [80, 36.8, 10.5, 44.], [116, 40.2, 7.5, 41.],
                [146, 39.2, 7.2, 37.], [168, 34.5, 7.6, 32.5], [182, 27.5, 8.2, 27.5],
                [189, 20.5, 8.8, 22.0], [191.5, .001, 9.2, 16.5]
            ], z)

        # Classic chic square-toe pump shell with deep open feminine topline scoop exposing the instep!
        b_g, u_g = np.meshgrid(np.linspace(-pi / 2, pi / 2, 95), np.linspace(0., 1., 128))
        z_g = -54. + u_g * 245.5
        w_g, h_g, t_g = pump_last(z_g)
        # Squared-off front toe box: superellipse exponent softens at z > 155!
        sq_k = 0.86 - 0.34 * smooth((z_g - 150.) / 38.)
        xc = w_g * sp(sin(b_g), sq_k) - s * 2.0 * bell(z_g - 155., 38.)
        hh = h_g + (t_g - h_g) * np.maximum(0., cos(b_g)) ** (.52 + .18 * bell(z_g - 65., 68.))
        # Carve classic deep open pump scoop neckline across mid-foot (z in [-28, 118], |b| < 0.72)
        scoop = smooth((124. - z_g) / 18.) * smooth((z_g + 34.) / 18.) * smooth((0.80 - np.abs(b_g)) / 0.24)
        hh = hh * (1. - 0.82 * scoop) + (h_g + 4.0) * (0.82 * scoop)
        # Trim invisible depressed interior polygons cleanly by clamping above insole
        hh = np.maximum(hh, h_g + 1.5)
        V_pump = local(xc, hh, z_g)
        panel('黑色小牛皮方头鞋面', V_pump, calf, 2, col, 1.3)

        # Slim sole plate hugging arch & forefoot cleanly onto floor y = 0 at ball of foot!
        th = np.linspace(0., 2. * pi, 181)
        ZZ = -54. + 122.75 * (1. - cos(th))
        ww, hh_s, _ = pump_last(ZZ)
        X_p = ww * np.tanh(sin(th) * 32.) - s * 2.0 * bell(ZZ - 155., 38.)
        sole_prof = [(0., .001), (0., .98), (.25, 1.045), (.85, 1.045), (1., .985)]
        ys = np.array([p[0] for p in sole_prof])[:, None]
        ss = np.array([p[1] for p in sole_prof])[:, None]
        y_bot = np.maximum(0.0, hh_s - 7.5)
        V_sole = local(X_p * ss, y_bot + (hh_s + 1.5 - y_bot) * ys, (ZZ - 68.) * ss + 68.)
        panel('方头单鞋薄大底', V_sole, sole_m, 1, col, 0., flip=True)

        # Sculpted 31mm low block heel (低粗跟) seated flush on floor y = 0!
        th_h, u_h = np.meshgrid(np.linspace(0., 2. * pi, 65), np.linspace(0., 1., 14))
        yh = 0.0 + u_h * 32.5
        rx_h = 20.5 + 3.5 * u_h
        rz_h = 21.0 + 3.0 * u_h
        xh = rx_h * sp(sin(th_h), .58)
        zh = -28.0 + rz_h * sp(cos(th_h), .58)
        panel('低粗鞋跟', local(xh, yh, zh), heel_m, 1, col, 0., ring=True)

        # Warm beige sheepskin insole pad + graceful exposed female foot arch & ankle skin!
        ui, vi = np.meshgrid(np.linspace(-1., 1., 21), np.linspace(0., 1., 38))
        zi = -44. + vi * 165.
        wi, hi, _ = pump_last(zi)
        panel('单鞋羊皮垫脚', local(ui * wi * 0.78, hi + 3.0, zi), insole_m, 1, col, 0.8)

        # Sculpted female ankle & graceful exposed foot instep inside the open pump scoop!
        a_an, y_an = np.meshgrid(np.arange(66) * 2 * pi / 66, np.linspace(38, 128, 30))
        w_an, r_an, c_an = spline([[38, 22.0, 44.0, 26], [62, 21.5, 34.0, 12], [90, 21.0, 28.0, 2], [128, 24.5, 29.0, -2]], y_an)
        ankles = local(w_an * sin(a_an), y_an, c_an + r_an * cos(a_an))
        ao = mesh('踝部与脚背', ankles, grid(*a_an.shape), derm, '08  手与指甲', 2)
        point_color(ao.data, 'Dermis', lin(np.broadcast_to([.81, .63, .53], ankles.shape).reshape(-1, 3)))


def build():
    hands()
    cigarette_trousers()
    square_toe_pumps()
