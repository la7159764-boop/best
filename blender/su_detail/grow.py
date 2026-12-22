"""Generate EXACTLY 100,000 independent rooted hair strands for Su (04 · 苏同学, high ponytail + wispy Korean bangs + side tendrils).
Full anatomical hairline wrapping naturally across forehead, temples, above/around ears, and down to the nape (zero bare scalp gaps!)."""
from pathlib import Path
import sys
import numpy as np
from numpy import pi, cos, sin
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common_rig import resolve_hair_collisions_exact
W = HERE.parents[1] / 'artifacts' / 'su-detail'
R = np.random.default_rng(7894561)
d = np.load(W / 'model.npz')
JACKET_V = np.load(W / 'cloth_sim_result.npz')['jacket_V']
cloud = d['root']

C = np.array([10., 1502., 16.])
radii = np.array([80., 106., 93.])
# Natural relaxed campus high ponytail anchor (matches stu-freshman-explore.png silhouette!)
TIE = np.array([6.0, 1582.0, -64.0])


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), -1)


def gauss(x, s):
    return np.exp(-(x / s) ** 2)


def uniform(n, a, b):
    return R.uniform(a, b, (n, 1))


def normal(n, s=1.):
    return R.normal(0., s, (n, 1))


directions = unit((cloud - C) / radii)
tree = cKDTree(directions)
length_surf = np.linalg.norm((cloud - C) / radii, axis=1)


def attach(p):
    vec = unit((p - C) / radii)
    dist, ind = tree.query(vec, k=6)
    w = 1. / (.00006 + dist ** 2)
    L = (w * length_surf[ind]).sum(-1) / w.sum(-1)
    return C + vec * radii * L[..., None] - vec * .35


def push_outside_scalp(p, min_clear_base=0.028):
    N, K, _ = p.shape
    t = np.linspace(0., 1., K, dtype='f4')[None, :]
    y = p[:, :, 1]
    mask = (y > 1435.) & (t > .04)
    if np.any(mask):
        pts_u = p[mask]
        vec_u = unit((pts_u - C) / radii)
        r_cur = np.linalg.norm((pts_u - C) / radii, axis=-1)
        dist_u, ind_u = tree.query(vec_u, k=4)
        w_u = 1. / (.0001 + dist_u ** 2)
        r_surf = (w_u * length_surf[ind_u]).sum(-1) / w_u.sum(-1)
        t_u = np.broadcast_to(t, (N, K))[mask]
        min_clear = min_clear_base * smooth((t_u - .04) / .14)
        push = np.maximum(0., (r_surf + min_clear) - r_cur)
        if np.any(push > 0):
            p[mask] = pts_u + vec_u * radii * push[:, None]
    return p


def spline_pts(pts, m):
    knots = np.linspace(0, 1, pts.shape[1])
    B = CubicSpline(knots, np.eye(len(knots)), axis=0, bc_type='natural')(np.linspace(0, 1, m))
    return (B @ pts).astype('f4')


def save(nm, P, radius, mat):
    P = np.asarray(P, 'f4')
    assert np.isfinite(P).all(), f'NaN in {nm}'
    radius = np.broadcast_to(radius, P.shape[:2]).astype('f4')
    np.savez(W / (nm + '.npz'), P=P, R=radius, mat=mat)
    print(f'[Su Hair] {nm:14s} {P.shape} | y_tips={np.quantile(P[:, -1, 1], [.05, .5, .95]).astype(int)}', flush=True)


def dress_scalp_to_tie(label, guides, children, root_rad, clump, rough, mat, npoints=30, halo=0.):
    P0 = spline_pts(guides, npoints)
    n = len(guides) * children
    t = np.linspace(0., 1., npoints, dtype='f4')[None, :, None]
    p = P0.repeat(children, axis=0)
    s0 = R.normal(size=(n, 1, 3)).astype('f4')
    m0 = R.normal(size=(n, 1, 3)).astype('f4')
    e0 = R.normal(size=(n, 1, 3)).astype('f4')
    bend = np.maximum(0., sin(t * pi))
    p += clump * (s0 * (1 - t) * .85 + m0 * bend * .55 + e0 * t * .22)
    osc = R.uniform(0., 2 * pi, (n, 1, 3)).astype('f4')
    p += rough * sin(t * R.uniform(8., 16., (n, 1, 1)).astype('f4') + osc) * bend
    if halo:
        away = unit(p - C)
        p += away * (halo * (bend ** 1.4)) * R.uniform(.15, 1.30, (n, 1, 1)).astype('f4')
    roots = attach(p[:, 0])
    p += (roots - p[:, 0])[:, None, :] * (1. - smooth(t * 7.))
    p = push_outside_scalp(p, 0.032 if halo == 0 else 0.048)
    p = resolve_hair_collisions_exact(p, d['v'], d['q'], d['skin'], glasses_cfg=None, garment_V=None, is_fringe=False, eye_y=1496.0, head_cx=5.0)
    density = R.uniform(.76, 1.15, (n, 1)).astype('f4')
    rad = root_rad * density * (.80 + .20 * smooth(t[:, :, 0] / .05)) * (1. - .30 * t[:, :, 0])
    save(label, p, rad, mat)


def hairline_theta_max(phi_abs):
    """Soft, natural East Asian female hairline envelope with gentle organic temple transition."""
    return np.interp(
        phi_abs,
        [0.0, 0.35, 0.72, 1.12, 1.52, 1.95, 2.45, pi],
        [0.98, 1.04, 1.28, 1.58, 1.76, 1.94, 2.06, 2.14],
    )


def scalp_guides(n, zone='front'):
    """Generate full, natural scalp-hugging guides with soft feathered hairline (zero jagged comb edge!)."""
    if zone == 'front':
        phi = uniform(n, -1.32, 1.32)
        t_max = hairline_theta_max(np.abs(phi))
        # Smooth organic distribution (less clumping right on a hard line -> soft natural hairline!)
        u_rad = uniform(n, 0.0, 1.0) ** 0.88
        theta = 0.05 + u_rad * (t_max - 0.05) + normal(n, 0.048)
        theta = np.clip(theta, 0.04, t_max + 0.05)
        u_root = unit(xyz(sin(phi) * sin(theta), cos(theta), cos(phi) * sin(theta)))
    elif zone == 'side':
        side = R.choice([-1., 1.], size=(n, 1))
        phi_a = uniform(n, 1.02, 2.38)
        phi = side * phi_a
        t_max = hairline_theta_max(phi_a)
        u_rad = uniform(n, 0.0, 1.0) ** 0.80
        theta = 0.14 + u_rad * (t_max - 0.14) + normal(n, 0.042)
        theta = np.clip(theta, 0.10, t_max + 0.04)
        u_root = unit(xyz(sin(phi) * sin(theta), cos(theta), cos(phi) * sin(theta)))
    else:
        side = R.choice([-1., 1.], size=(n, 1))
        phi_a = uniform(n, 2.10, pi)
        phi = side * phi_a
        t_max = hairline_theta_max(phi_a)
        u_rad = uniform(n, 0.0, 1.0) ** 0.78
        theta = 0.25 + u_rad * (t_max - 0.25) + normal(n, 0.035)
        u_root = unit(xyz(sin(phi) * sin(theta), cos(theta), cos(phi) * sin(theta)))

    start = attach(C + radii * u_root)
    u_tie = unit((TIE - C) / radii)
    thick = uniform(n, 4.5, 12.2)
    path = [start]
    ang = np.arccos(np.clip(np.sum(u_root * u_tie, axis=2), -.999, .999))[:, :, None]
    for ts in [.18, .38, .58, .78, .92]:
        di = unit((sin((1 - ts) * ang) * u_root + sin(ts * ang) * u_tie) / np.maximum(sin(ang), 1e-5))
        lift = (thick * (.68 + .32 * sin(ts * pi)) + 3.8 * sin(ts * pi))[:, :, None] * smooth(ts * 2.4)
        pt = C + di * (radii + lift)
        path.append(pt)
    tie_jitter = TIE + xyz(normal(n, 6.4), normal(n, 5.2), normal(n, 5.8))
    path.append(tie_jitter)
    return np.concatenate(path, axis=1)


def ponytail_guides(n, layer='core'):
    """Effortless natural campus high ponytail arching softly out of TIE and cascading gracefully behind neck & upper back."""
    ang = R.uniform(0., 2 * pi, (n, 1))
    rad_r = np.sqrt(R.uniform(0., 1., (n, 1))) * (10.5 if layer == 'core' else 13.5)
    x0 = TIE[0] + rad_r * cos(ang)
    y0 = TIE[1] + rad_r * sin(ang) * 0.72
    z0 = TIE[2] + rad_r * sin(ang) * 0.55

    # Relaxed, natural crown arch (not a stiff vertical fountain!)
    arch_h = uniform(n, 14., 32.) if layer != 'core' else uniform(n, 10., 24.)
    arch_back = uniform(n, 28., 52.)
    splay_x = (rad_r / 13.5) * cos(ang) * uniform(n, 26., 58.) + normal(n, 10.)
    # Soft natural drape behind right-side neck (viewer right, matching stu-freshman-explore.png!)
    neck_peek = R.uniform(0., 1., (n, 1))
    peek_shift = np.where(neck_peek < 0.28, uniform(n, 26., 56.), normal(n, 12.))
    tip_y = uniform(n, 1245., 1345.) if layer != 'wisp' else uniform(n, 1225., 1355.)
    wave_ph = R.uniform(0., 2 * pi, (n, 1))
    wave_amp = uniform(n, 5., 13.) if layer != 'wisp' else uniform(n, 8., 18.)

    p0 = xyz(x0, y0, z0)
    p1 = xyz(x0 + splay_x * .25, y0 + arch_h * .76, z0 - arch_back * .48)
    p2 = xyz(x0 + splay_x * .62 + peek_shift * .15, y0 + arch_h * .72, z0 - arch_back * 1.08 - 10.)
    p3 = xyz(x0 + splay_x * .95 + peek_shift * .35 + wave_amp * .5 * sin(wave_ph),
             y0 * .62 + tip_y * .38 + arch_h * .22, z0 - arch_back * 1.48 - 20. + 6. * cos(wave_ph))
    p4 = xyz(x0 + splay_x * 1.15 + peek_shift * .65 + wave_amp * sin(wave_ph + 1.4),
             y0 * .35 + tip_y * .65, z0 - arch_back * 1.62 - 24. + 9. * cos(wave_ph + 1.1))
    p5 = xyz(x0 + splay_x * 1.25 + peek_shift * .88 + wave_amp * .9 * sin(wave_ph + 2.8),
             y0 * .14 + tip_y * .86, z0 - arch_back * 1.56 - 22. + 10. * cos(wave_ph + 2.4))
    p6 = xyz(x0 + splay_x * 1.32 + peek_shift + wave_amp * 1.1 * sin(wave_ph + 4.1),
             tip_y, z0 - arch_back * 1.42 - 16. + 12. * cos(wave_ph + 3.6))
    return np.concatenate([p0, p1, p2, p3, p4, p5, p6], axis=1)


def dress_ponytail(label, guides, children, root_rad, clump, rough, mat, npoints=44):
    P0 = spline_pts(guides, npoints)
    n = len(guides) * children
    t = np.linspace(0., 1., npoints, dtype='f4')[None, :, None]
    p = P0.repeat(children, axis=0)
    s0 = R.normal(size=(n, 1, 3)).astype('f4')
    m0 = R.normal(size=(n, 1, 3)).astype('f4')
    e0 = R.normal(size=(n, 1, 3)).astype('f4')
    bend = np.maximum(0., sin(t * pi))
    p += clump * (s0 * (1. - t) * .35 + m0 * bend * .65 + e0 * t * .75)
    osc = R.uniform(0., 2 * pi, (n, 1, 3)).astype('f4')
    p += rough * (sin(t * R.uniform(9., 19., (n, 1, 1)).astype('f4') + osc) * .65) * smooth(t * 7.)
    p[:, :, 1:2] += R.normal(0., 4.2, (n, 1, 1)).astype('f4') * (t ** 3)
    p = push_outside_scalp(p, 0.025)
    p = resolve_hair_collisions_exact(p, d['v'], d['q'], d['skin'], glasses_cfg=None, garment_V=JACKET_V, is_fringe=False, is_ponytail=True, eye_y=1496.0, head_cx=5.0)
    density = R.uniform(.72, 1.14, (n, 1)).astype('f4')
    rad = root_rad * density * (.75 + .25 * smooth(t[:, :, 0] / .05)) * (1. - .94 * smooth((t[:, :, 0] - .78) / .22))
    save(label, p, rad, mat)


def bangs_guides(n, thin=False):
    """Full-width wispy Korean curtain/airy bangs staying strictly IN FRONT OF Su's forehead & temples (zero skull clipping!)."""
    side = R.choice([-1., 1.], size=(n, 1))
    d_x = uniform(n, .01, 1.0)
    phi_r = side * (0.02 + 0.88 * d_x)
    theta_r = uniform(n, 0.34, 0.86)
    u_r = unit(xyz(sin(phi_r) * sin(theta_r), cos(theta_r), cos(phi_r) * sin(theta_r)))
    p0 = attach(C + radii * u_r)

    end_x = 5.0 + side * (2.5 + 68. * (d_x ** 0.90)) + normal(n, 4.2)
    # Wispy brow-grazing Korean bangs across forehead (y~1508), sweeping smoothly down into temple curtain framing (y~1455)!
    end_y = 1508. - 52. * (d_x ** 2.0) + normal(n, 5.2) + 5.5 * sin(d_x * 5.2)
    if thin:
        end_y -= 7.0
    al = uniform(n, 0., 1.)
    # Generous forward Z arch clearing forehead (Z_forehead ~ 118..122 mm) cleanly across full width!
    c1 = xyz(5. + side * (3. + 26. * d_x), 1592. - 12. * d_x + 4. * al, 92. + 6. * al - 10. * d_x ** 2)
    c2 = xyz(5. + side * (3. + 42. * d_x), 1574. - 15. * d_x + 4. * al, 116. + 6. * al - 18. * d_x ** 2)
    c3 = xyz(5. + side * (3. + 55. * d_x), 1550. - 20. * d_x + 3. * al, 128. + 5. * al - 24. * d_x ** 2)
    c4 = xyz(5. + side * (2.5 + 64. * d_x), 1526. - 32. * (d_x ** 1.7), 130. + 5. * al - 28. * d_x ** 2)
    c5 = xyz(end_x, end_y, 124. + 6. * al - 30. * d_x ** 2)
    return np.concatenate([p0, c1, c2, c3, c4, c5], axis=1)


def side_tendril_guides(n):
    """Delicate, airy wispy cheek/ear tendrils rooted cleanly INSIDE the temple/sideburn hairline."""
    s = R.choice([-1., 1.], size=(n, 1))
    d_t = uniform(n, .05, 1.0)
    phi_r = s * (0.85 + 0.55 * d_t)
    theta_r = hairline_theta_max(np.abs(phi_r)) - uniform(n, 0.08, 0.30)
    u_r = unit(xyz(sin(phi_r) * sin(theta_r), cos(theta_r), cos(phi_r) * sin(theta_r)))
    p0 = attach(C + radii * u_r)

    tip_y = uniform(n, 1372., 1445.)
    z_var = uniform(n, -1., 1.)
    p1 = xyz(p0[:, 0, 0:1] + s * 7., p0[:, 0, 1:2] - 18., p0[:, 0, 2:3] + 12. + 5. * z_var)
    p2 = xyz(5. + s * (77. + 8. * d_t + normal(n, 3.5)), 1478. - 10. * d_t, 68. - 14. * d_t + 8. * z_var)
    p3 = xyz(5. + s * (78. + 8. * d_t + normal(n, 4.0)), 1440. - 8. * d_t, 62. - 12. * d_t + 9. * z_var)
    p4 = xyz(5. + s * (74. + 7. * d_t + normal(n, 4.5)), tip_y + 18., 56. - 10. * d_t + 10. * z_var)
    p5 = xyz(5. + s * (68. + 8. * d_t + normal(n, 5.5)), tip_y, 50. - 8. * d_t + 12. * z_var)
    return np.concatenate([p0, p1, p2, p3, p4, p5], axis=1)


def dress_free(label, guides, children, root_rad, clump, rough, mat, npoints=28):
    P0 = spline_pts(guides, npoints)
    n = len(guides) * children
    t = np.linspace(0., 1., npoints, dtype='f4')[None, :, None]
    p = P0.repeat(children, axis=0)
    s0 = R.normal(size=(n, 1, 3)).astype('f4')
    m0 = R.normal(size=(n, 1, 3)).astype('f4')
    e0 = R.normal(size=(n, 1, 3)).astype('f4')
    bend = np.maximum(0., sin(t * pi))
    p += clump * (s0 * (1 - t) * .55 + m0 * bend * .55 + e0 * t * .65)
    osc = R.uniform(0., 2 * pi, (n, 1, 3)).astype('f4')
    p += rough * sin(t * R.uniform(10., 20., (n, 1, 1)).astype('f4') + osc) * smooth(t * 9.)
    roots = attach(p[:, 0])
    p += (roots - p[:, 0])[:, None, :] * (1. - smooth(t * 7.))
    # Strictly keep bangs & tendrils outside cranial/forehead surface!
    p = push_outside_scalp(p, 0.030)
    p = resolve_hair_collisions_exact(p, d['v'], d['q'], d['skin'], glasses_cfg=None, garment_V=JACKET_V, is_fringe=('fringe' in label), eye_y=1496.0, head_cx=5.0)
    density = R.uniform(.70, 1.08, (n, 1)).astype('f4')
    rad = root_rad * density * (.72 + .28 * smooth(t[:, :, 0] / .05)) * (1. - .95 * smooth((t[:, :, 0] - .78) / .22))
    save(label, p, rad, mat)


def build():
    # EXACTLY 100,000 independent hair strands across 10 anatomical layers!
    dress_scalp_to_tie('scalp_front', scalp_guides(3680, 'front'), 5, .046, 3.0, .42, 0, 30)                # 18,400 (ultra-fine seamless hairline!)
    dress_scalp_to_tie('scalp_side', scalp_guides(3600, 'side'), 5, .046, 3.0, .42, 1, 30)                  # 18,000
    dress_scalp_to_tie('scalp_nape', scalp_guides(3000, 'nape'), 5, .047, 3.0, .42, 0, 30)                  # 15,000
    dress_scalp_to_tie('scalp_fly', scalp_guides(900, 'front'), 3, .026, 2.2, 1.25, 2, 30, halo=4.0)        #  2,700
    dress_ponytail('pony_core', ponytail_guides(850, 'core'), 20, .050, 3.2, .95, 0, 44)                    # 17,000
    dress_ponytail('pony_outer', ponytail_guides(930, 'outer'), 20, .045, 2.6, 1.15, 1, 44)                 # 18,600
    dress_ponytail('pony_wisp', ponytail_guides(650, 'wisp'), 10, .033, 2.4, 1.85, 2, 44)                   #  6,500
    dress_free('fringe', bangs_guides(352, False), 5, .029, 1.05, .65, 1, 28)                               #  1,760
    dress_free('fringe_wisp', bangs_guides(300, True), 3, .024, .95, .74, 2, 28)                            #    900
    dress_free('side_tendril', side_tendril_guides(380), 3, .025, 1.45, .95, 2, 36)                         #  1,140
    # Total = 18400+18000+15000+2700+17000+18600+6500+1760+900+1140 = 100,000!


if __name__ == '__main__':
    build()
