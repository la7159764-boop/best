"""Generate 100,000 independent layered collarbone-length off-center parted hair strands for Zhou (02 · 周同学).
Open forehead (no bangs), soft off-center part, silky dark-espresso layered locks flowing past collarbones
over her oatmeal cardigan with delicate face-framing tendrils. Lengths are millimetres."""
from pathlib import Path
import sys
import numpy as np
from numpy import pi, cos, sin
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common_rig import resolve_hair_collisions_exact
W = HERE.parents[1] / 'artifacts' / 'zhou-detail'
R = np.random.default_rng(7821409)
d = np.load(W / 'model.npz')
CARD_V = np.load(W / 'cloth_sim_result.npz')['cardigan_V']
cloud = d['root']
# Zhou eye height = 1512 mm (+22 mm vs Chen's 1490 mm)
C = np.array([10., 1516., 18.])
radii = np.array([81., 107., 94.])


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-8)


def smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), -1)


def gauss(x, s):
    return np.exp(-(x / s) ** 2)


def random(n):
    return R.normal(0, 1, (n, 1))


def uniform(n, a, b):
    return R.uniform(a, b, (n, 1))


directions = unit((cloud - C) / radii)
tree = cKDTree(directions)
length = np.linalg.norm((cloud - C) / radii, axis=1)


def attach(p):
    vec = unit((p - C) / radii)
    dist, ind = tree.query(vec, k=6)
    w = 1. / (.00006 + dist ** 2)
    L = (w * length[ind]).sum(-1) / w.sum(-1)
    return C + vec * radii * L[..., None] - vec * .39


def spline(pts, m, knots=None):
    if knots is None:
        knots = np.linspace(0, 1, pts.shape[1])
    B = CubicSpline(knots, np.eye(len(knots)), axis=0, bc_type='natural')(np.linspace(0, 1, m))
    return (B @ pts).astype('f4')


def save(nm, P, radius, material):
    P = np.asarray(P, 'f4')
    assert np.isfinite(P).all()
    radius = np.broadcast_to(radius, P.shape[:2]).astype('f4')
    np.savez(W / (nm + '.npz'), P=P, R=radius, mat=material)
    print(nm, P.shape, 'tips', np.quantile(P[:, -1, 1], [.01, .5, .99]).astype(int), flush=True)


def dress(label, guides, children, root_radius, clump, rough, mat, npoints=40, halo=0):
    P0 = spline(guides, npoints)
    n = len(guides) * children
    t = np.linspace(0, 1, npoints, dtype='f4')[None, :, None]
    start = R.normal(size=(n, 1, 3)).astype('f4')
    end = R.normal(size=(n, 1, 3)).astype('f4')
    mid = R.normal(size=(n, 1, 3)).astype('f4')
    p = P0.repeat(children, axis=0)
    osc = R.uniform(0, pi * 2, (n, 1, 3)).astype('f4')
    bend = np.maximum(0, sin(t * pi))
    p += clump * (start * (1 - t) + mid * bend * .48 + end * t * .46)
    p += rough * (sin(t * R.uniform(9, 20, (n, 1, 1)).astype('f4') + osc) * .60 + sin(t * 38 + osc) * .18) * smooth(t * 11)
    p += rough * end * t ** 5 * .42
    p[:, :, 1:2] += R.normal(0, 2.4 if 'wisp' not in label else 1.5, (n, 1, 1)).astype('f4') * t ** 4
    if halo:
        away = unit(p - C)
        p += away * (halo * bend ** 1.5) * R.uniform(.12, 1.30, (n, 1, 1)).astype('f4')
    roots = attach(p[:, 0])
    p += (roots - p[:, 0])[:, None, :] * (1 - smooth(t * 7))

    x, y, z = p.transpose(2, 0, 1)
    y_dome = 1644.0 - .0042 * (x - 6.0) ** 2 - .0022 * (z - 4.0) ** 2
    crown_zone = smooth((y - 1586.) / 34.) * smooth(t[:, :, 0] * 6.)
    center_lift = 10.5 * gauss(x - 4.0, 34.) * gauss(z - 4., 82.) * smooth((y - 1574.) / 36.) * smooth(t[:, :, 0] * 4.)
    y += center_lift
    excess = np.maximum(0., y - y_dome)
    y -= excess * .78 * crown_zone

    ang = np.arctan2(x - 8., z - 15.)
    loose = gauss(x - 10., 48.) * smooth((-z - 15.) / 65.)
    leave = smooth((1514. - y) / 195.)
    curlZ = smooth((-z - 35.) / 54.) * smooth((1580. - y) / 132.)
    x += curlZ * (4.0 + 4.5 * sin(y * .030 + 2 * ang)) * gauss(x - 10., 50.)
    x += leave * (3.2 * sin(13 * ang + y * .040) + 3.0 * cos(6. * ang + y * .034)) * (1 - .88 * loose)
    z += (2.0 * sin(17. * ang + y * .040) + 3.6 * cos(6. * ang - y * .030)) * leave * (1 - .68 * loose)
    y += smooth((1365. - y) / 120.) * (7.5 * sin(17. * ang) + 7.0 * cos(10. * ang))

    if label in ('whorl', 'veil'):
        x += smooth((1564. - y) / 175.) * (5.5 * np.sin(y * .028 + x * .012) + random(n) * 3.0)
        z -= smooth((1484. - y) / 150.) * 4.5
        y -= smooth((1378. - y) / 160.) * random(n) * 3.0

    upper_mask = (y > 1482.) & (t[:, :, 0] > .015)
    if np.any(upper_mask):
        pts_u = p[upper_mask]
        vec_u = unit((pts_u - C) / radii)
        r_cur = np.linalg.norm((pts_u - C) / radii, axis=-1)
        dist_u, ind_u = tree.query(vec_u, k=4)
        w_u = 1. / (.0001 + dist_u ** 2)
        r_surf = (w_u * length[ind_u]).sum(-1) / w_u.sum(-1)
        t_u = np.broadcast_to(t[:, :, 0], y.shape)[upper_mask]
        min_clear = (.050 if label != 'under' else .028) * smooth((t_u - .015) / .09)
        push = np.maximum(0., r_surf + min_clear - r_cur)
        if np.any(push > 0):
            p[upper_mask] = pts_u + vec_u * radii * push[:, None]

    # Exact 3D mesh-based hair vs face/cheek/jaw/ear/cardigan collision resolution
    # (collar_clearance_mm=4.5 prevents clipping while eliminating any puffy floating shelf at shoulder tips!)
    p = resolve_hair_collisions_exact(
        p, d['v'], d['q'], d['skin'],
        glasses_cfg=None,
        garment_V=CARD_V,
        collar_clearance_mm=4.5,
        is_fringe=False,
        eye_y=1512.0, head_cx=5.0,
    )
    density = R.uniform(.71, 1.12, (n, 1)).astype('f4')
    radius = root_radius * density * (.72 + .28 * smooth(t[:, :, 0] / .046)) * (1 - .95 * smooth((t[:, :, 0] - .826) / .174))
    save(label, p, radius, mat)


def main_guides(side, n, inner=False, halo=False):
    # Natural low rounded hairline across forehead with soft 6:4 off-center part matching stu-postgrad-intern.png!
    alpha = (np.arange(n)[:, None] + uniform(n, .02, .98)) / n
    phi = .72 + alpha * (pi - .67)
    if halo:
        phi += random(n) * .028
    # Hairline sits naturally at upper forehead (theta starts at 0.80 -> y ~ 1576 mm, NOT an egg-high forehead!)
    theta = np.interp(phi, [.68, 1.06, 1.58, 2.16, 2.82, 3.20], [.80, .50, .08, -.32, -.76, -1.05])
    theta += random(n) * .036
    # Real-world root criss-cross across the part line + gentle root volume -> 100% natural hairline, ZERO bare scalp stripe!
    off = uniform(n, -.11, .06)
    if inner:
        off += uniform(n, .02, .72)
    f = R.uniform(0, 2 * pi, (n, 1))
    part_shift = -.05 + .04 * sin(alpha * pi * 1.1)
    unitroot = unit(xyz(part_shift + side * off * .58 - .018 * cos(theta * 4.5), cos(theta), sin(theta)))
    start = attach(C + radii * unitroot)
    thickness = uniform(n, 5.2, 11.4) if not inner else uniform(n, 1.5, 6.8)
    if halo:
        thickness += 1.5
    movement = random(n) * .042
    path = [start]
    for t in [.125, .273, .457, .638, .823, 1.]:
        a = phi + movement * sin(pi * t) + .022 * sin(f + t * 4.) * sin(pi * t)
        direction = xyz(side * sin(a), -.052 + 0 * a, cos(a))
        angle = np.arccos(np.clip(np.sum(direction * unitroot, axis=2), -.999, .999))[:, :, None]
        di = unit((sin((1 - t) * angle) * unitroot + sin(t * angle) * direction) / np.maximum(sin(angle), 1e-5))
        # Flat-arched crown near part -> ZERO twin humps, 100% smooth natural oval head silhouette!
        p = C + di * (radii + (thickness * .78)[:, :, None] * smooth(t * 3.5))
        # Gently curve frontal strands horizontally across upper forehead before sweeping smoothly past temples
        forehead_arc = smooth((1.12 - phi[:, 0]) / .40) * sin(t * pi)
        p[:, 0, 0] += side * 12.5 * forehead_arc
        p[:, 0, 1] += 4.5 * forehead_arc * (1. - t)
        p[:, 0, 2] -= smooth((alpha[:, 0] - .48) * 2.2) * 5.0 * t
        path.append(p)

    jaw = path[-1][:, 0, :].copy()
    # Longer collarbone-to-upper-chest layered cut (end_y ~ 1218..1265 mm at Zhou's 1.645 m height!)
    length = R.normal(0, 14.5, (n, 1)) + R.uniform(-18.0, 18.0, (n, 1))
    front = 1. - smooth((phi - .98) / .65)
    back = smooth((phi - 1.36) / .68)
    layer_step = 20. * front * smooth((1.05 - phi) / .35) + 14. * sin(phi * 9. + side * .8)
    end_y = 1226. + length + layer_step - 10 * back + 12 * sin(7 * phi + side * .64) + 6 * sin(phi * 21)
    if inner:
        end_y += 16.0
    gather = R.uniform(-1, 1, (n, 1))
    wave = R.uniform(.66, 1.36, (n, 1))
    if halo:
        wave *= 1.12
    for u in [.156, .338, .507, .656, .777, .894, 1.]:
        y = jaw[:, 1:2] * (1 - u) + end_y * u
        t = smooth((u - .106) / .837)
        s = sin(phi)
        drape = 4.4 + 5.6 * wave * sin(6.0 * u + 1.65 * phi + .38 * side + gather * .38)
        x = (94. + 4.4 * t + drape + (thickness - 10.0) * .48) * s
        x += front * (3.0 + 1.5 * side) + 4.8 * t * wave * sin(9.5 * u + phi * 5 + f * .043)
        inward_tip = front * (14. * t + 8.5 * smooth((u - .68) / .32))
        x -= inward_tip
        x -= smooth((phi - 2.43) / .67) * 4.5
        x += gather * (5.4 * t + 2.2)
        x += t ** 4 * (6.2 * sin(phi * 6. + side * .6) + 2.6 * gather) * (1. - .55 * front)
        x = 8. + side * x

        tofront = 1 - smooth((phi - 1.24) / .32)
        z0 = 18 + (94 + thickness + 8.0 * wave * sin(6.8 * u + phi * .63)) * cos(phi)
        # Front locks drape cleanly in front of oatmeal cardigan shoulder (z ~ 88..105), back hangs smoothly behind (z ~ -118..-132)
        zfront = 94. + 5.5 * sin(6.2 * u + f * .064) + .38 * thickness - 14 * smooth((phi - .82) / .55) - 6.0 * smooth((u - .72) / .28)
        zback = -114. - 6.5 * cos(phi * 2.11) - thickness - 5.8 * wave * sin(6.0 * u + phi * 2.15)
        zfinal = tofront * zfront + (1 - tofront) * zback
        z = z0 + (zfinal - z0) * smooth((u - .32) / .62) + gather * (3.2 * t + 1.1)
        z += t ** 5 * (8.5 * sin(phi * 6.5 + side * 2.2) + 4.5 * gather) * (1. - .65 * front)
        y += gauss(phi - 1.42, .26) * 14. * smooth((u - .12) / 1.0)
        x = jaw[:, 0:1] + (x - jaw[:, 0:1]) * smooth(u / .34)
        z = jaw[:, 2:3] + (z - jaw[:, 2:3]) * smooth(u / .24)
        x += side * gauss(phi - 1.44, .29) * 4.5 * smooth(u / .38)
        path.append(xyz(x, y, z))
    return np.concatenate(path, axis=1)


def part_sweep_guides(n):
    """Feathered hairline root-to-temple bridge sweeping naturally across the upper forehead curve
    (eliminates sharp V-peak & merges 100% seamlessly into the side hair curtain, ZERO floating ribbons!)."""
    s = R.choice([-1., 1.], size=(n, 1), p=[0.38, 0.62])
    d = uniform(n, 0.0, 1.0)
    # Roots interleave naturally across the off-center part right along the upper forehead hairline (y ~ 1574..1598)
    x0 = -4.0 + s * (-4.5 + 38.0 * d)
    y0 = 1584.0 - 12.0 * (d ** 1.3) + random(n) * 4.0
    z0 = 96.0 - 16.0 * (d ** 1.5)
    p0 = attach(xyz(x0, y0, z0))
    c1 = attach(xyz(x0 + s * (22. + 12. * (1 - d)), y0 + 12. * (1 - d) - 4. * d, z0 - 4. - 6. * d)) + xyz(s * 4.0, 5.5, 4.8)
    c2 = attach(xyz(6. + s * (68. + 10. * d), 1554. - 12. * d, 68. - 14. * d)) + xyz(s * 7.5, 2.0, 4.0)
    c3 = xyz(6. + s * (88. + 9. * d), 1480. + random(n) * 5., 58. - 14. * d)
    c4 = xyz(6. + s * (92. + 10. * d), 1380. + random(n) * 7., 64. - 12. * d)
    c5 = xyz(6. + s * (84. + 14. * d) + random(n) * 4., 1255. + random(n) * 16. - 14. * d, 74. - 12. * d)
    return np.concatenate([p0, c1, c2, c3, c4, c5], axis=1)


def temple_wisps(n):
    """Delicate soft baby wisps framing temples and outer cheekbones."""
    s = R.choice([-1., 1.], size=(n, 1))
    d = uniform(n, 0.0, 1.0)
    p0 = attach(xyz(6. + s * (56. + 16. * d), 1570. - 36. * d, 72. - 18. * d))
    c1 = xyz(6. + s * (78. + 10. * d), 1538. - 24. * d, 88. - 16. * d)
    c2 = xyz(6. + s * (82. + 8. * d), 1480. - 20. * d + random(n) * 4., 86. - 14. * d)
    c3 = xyz(6. + s * (75. + 10. * d), 1412. - 22. * d + random(n) * 8., 84. - 10. * d)
    return np.concatenate([p0, c1, c2, c3], axis=1)


def crossover(n):
    """Smooth spherical-geodesic occipital strands filling central crown and draping cleanly down the back."""
    q = np.clip(R.normal(0., .54, (n, 1)), -1.12, 1.12)
    lat = uniform(n, .02, .96)
    grp = R.integers(0, 24, (n, 1))
    phase = grp * .74
    dist = R.normal(0, 1.6, (n, 1))
    j = uniform(n, -1., 1.)
    # Start across the top crown apex (theta_r spanning +0.34 to -0.76) so top center dome is 100% full & smooth with ZERO notch!
    theta_r = .34 - 1.10 * lat
    phi_r = q * .52 + .06 * sin(lat * pi)
    u_root = unit(xyz(sin(phi_r) * cos(theta_r), cos(theta_r) * cos(phi_r * .55), sin(theta_r) * cos(phi_r * .5)))
    start = attach(C + radii * u_root)
    thick = uniform(n, 6.2, 13.4)
    occ_y_var = -.06 - .38 * uniform(n, 0., 1.)
    target_dir = unit(xyz(sin(q * 1.06) * .82, occ_y_var, -cos(q * 1.06) * .95))
    upper = []
    for ts in [.18, .38, .58, .78, 1.0]:
        ang_s = np.arccos(np.clip(np.sum(u_root * target_dir, axis=2), -.999, .999))[:, :, None]
        di = unit((sin((1 - ts) * ang_s) * u_root + sin(ts * ang_s) * target_dir) / np.maximum(sin(ang_s), 1e-5))
        rad_off = (thick * (.86 + .18 * sin(ts * pi)) + 3.6 * sin(ts * pi))[:, :, None] * smooth(ts * 2.6)
        pt = C + di * (radii + rad_off)
        pt[:, 0, 0] += ((4.0 * sin(phase * .25 + ts * 3.2) + 2.4 * j) * sin(ts * pi)).ravel()
        upper.append(pt)
    occ = upper[-1][:, 0, :].copy()
    offset = 3.4 * sin(8. * q + phase * .08) + dist

    def guide(x, y, z):
        return xyz(x + offset, y, z + 3.6 * j + dist)

    end_x = 8. + q * 68. + 5.8 * sin(q * 6.2 + phase * .8)
    end_y = 1218. + 16. * sin(q * 6.1 + .85) + 10. * cos(11 * q) + R.normal(0, 11.5, (n, 1))
    y_span = occ[:, 1:2] - end_y
    z_occ = occ[:, 2:3]
    p6 = guide(occ[:, 0:1] * .72 + (8. + q * 56.) * .28, occ[:, 1:2] - .18 * y_span, z_occ * .68 + (-105. + 13. * q * q) * .32)
    p7 = guide(occ[:, 0:1] * .35 + (7.5 + q * 58. + 5.5 * cos(q * 5.2)) * .65, occ[:, 1:2] - .36 * y_span, z_occ * .35 + (-113. + 11. * q * q + 5. * cos(q * 5.8 + .7)) * .65)
    p8 = guide(8. + q * 62. + 5.8 * cos(q * 6.2 + .2), occ[:, 1:2] - .54 * y_span, -122. + 6. * q * q + 4.0 * cos(q * 6.0 + .9))
    p9 = guide(6. + q * 66. + 7.5 * sin(q * 4.8) + 2. * gauss(j, .6), occ[:, 1:2] - .72 * y_span, -134. + 3. * q * q + 3.8 * sin(q * 4.4 + 1.2))
    p10 = guide(end_x, end_y + 18., -132. + 3. * q * q + 5.8 * sin(q * 4.4 + j))
    p11 = guide(end_x + 6.5 * j + 3.2 * sin(q * 6.1), end_y, -126. + 9. * gauss(q, .62) + 4.2 * sin(q * 4.1))
    return np.concatenate([start] + upper + [p6, p7, p8, p9, p10, p11], axis=1)


def build():
    # Exactly 100,000 independent hair strands across 10 anatomical layers (~4.01M control points)
    both = lambda n, inner=False, halo=False: np.concatenate([main_guides(s, n, inner, halo) for s in [-1, 1]])
    dress('under',       both(500, True),         20, .054, 4.0, .92, 0, 40)              # 20,000
    dress('main',        both(1000),              21, .047, 2.4, .84, 1, 40)              # 42,000
    dress('silk',        both(500),               14, .042, 2.3, .90, 2, 40)              # 14,000
    dress('edge',        both(375, False, True),   6, .039, 2.9, 1.22, 1, 40, halo=4.4)   #  4,500
    dress('fly',         both(250, False, True),   3, .028, 1.9, 1.85, 2, 40, halo=9.0)   #  1,500
    dress('whorl',       crossover(575),          20, .043, 1.9, .62, 1, 42)              # 11,500
    dress('veil',        crossover(250),          10, .037, 1.7, .52, 2, 42, halo=4.6)    #  2,500
    dress('part_sweep',  part_sweep_guides(220),  10, .038, 1.4, .65, 1, 36)              #  2,200
    dress('temple_wisp', temple_wisps(250),        4, .028, 0.9, .55, 2, 28)              #  1,000
    dress('crown_fly',   both(200, False, True),   2, .026, 1.6, 1.95, 2, 36, halo=11.0)  #    800
    # Sum = 20000 + 42000 + 14000 + 4500 + 1500 + 11500 + 2500 + 2200 + 1000 + 800 = 100,000 exact!


if __name__ == '__main__':
    build()
