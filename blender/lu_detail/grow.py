"""Generate EXACTLY 50,000 cohesive lock-clumped executive side-parted short hair strands for Lu (05 · 陆同学, 1.785 m).
Strictly modeled against generated studio design views lu_01/02/03/04/09/10:
- Crisp side-part on viewer-right (phi_part = +0.52), top combed cleanly diagonally toward viewer-left (-X) & slightly up-back
- ZERO hanging temple bangs (clean open forehead + tight barber clipper fade above ears & natural pre-auricular sideburns)
- Continuous graduated occipital-to-nape barber taper (ZERO horizontal bowl-cut ledge!)."""
from pathlib import Path
import sys
import numpy as np
from numpy import pi, cos, sin
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common_rig import resolve_hair_collisions_exact
from hair_locks import (
    unit, smooth, xyz, lock_clump_offsets, strand_radius_50k, male_graduated_taper_length,
)

W = HERE.parents[1] / 'artifacts' / 'lu-detail'
R = np.random.default_rng(5058923)
d = np.load(W / 'model.npz')
cloud = d['root']
HEAD_V, HEAD_Q, HEAD_SKIN = d['v'], d['q'], d['skin']
C = np.array([9., 1648., 22.])
radii = np.array([85., 113., 99.])

directions = unit((cloud - C) / radii)
tree = cKDTree(directions)
length = np.linalg.norm((cloud - C) / radii, axis=1)


def surf_r(vec):
    dist, ind = tree.query(vec, k=6)
    w = 1. / (.00006 + dist ** 2)
    return (w * length[ind]).sum(-1) / w.sum(-1)


def attach(p):
    vec = unit((p - C) / radii)
    L = surf_r(vec)
    return C + vec * radii * L[..., None] - vec * .35


def spline(pts, m):
    knots = np.linspace(0, 1, pts.shape[1])
    B = CubicSpline(knots, np.eye(len(knots)), axis=0, bc_type='natural')(np.linspace(0, 1, m))
    return (B @ pts).astype('f4')


def save(nm, P, radius, material):
    P = np.asarray(P, 'f4')
    assert np.isfinite(P).all()
    radius = np.broadcast_to(radius, P.shape[:2]).astype('f4')
    np.savez(W / (nm + '.npz'), P=P, R=radius, mat=material)
    print(f'[Lu 50k Hair] {nm:12s} {P.shape} y_tips={np.quantile(P[:, -1, 1], [.01, .5, .99]).astype(int)}', flush=True)


def push_outside_scalp(p, min_clear=0.018):
    N, K, _ = p.shape
    t = np.linspace(0., 1., K, dtype='f4')[None, :]
    pts = p[:, 1:, :].reshape(-1, 3)
    vec = unit((pts - C) / radii)
    r_cur = np.linalg.norm((pts - C) / radii, axis=-1)
    r_surf = surf_r(vec)
    t_flat = np.broadcast_to(t[:, 1:], (N, K - 1)).ravel()
    clr = min_clear * smooth((t_flat - 0.04) / 0.14)
    push = np.maximum(0.0, r_surf + clr - r_cur)
    if np.any(push > 0):
        pts = pts + vec * radii * push[:, None]
        p[:, 1:, :] = pts.reshape(N, K - 1, 3)
    return p


def dress(label, guides, children, root_radius, clump, rough, mat, npoints=22, clear=0.018, tip_pinch=0.24, fly=0.07):
    P0 = spline(guides, npoints)
    n = len(guides) * children
    t = np.linspace(0, 1, npoints, dtype='f4')[None, :, None]
    p = lock_clump_offsets(
        R, P0, children, clump_mm=clump, rough_mm=rough,
        tip_pinch=tip_pinch, flyaway_frac=fly, len_jitter_mm=1.8,
    )
    roots = attach(p[:, 0])
    p += (roots - p[:, 0])[:, None, :] * (1 - smooth(t * 7))
    p = push_outside_scalp(p, min_clear=clear)
    p = resolve_hair_collisions_exact(
        p, HEAD_V, HEAD_Q, HEAD_SKIN,
        glasses_cfg=None,
        is_fringe=('quiff' in label),
        eye_y=1642.0, head_cx=5.0,
        short_hair=('side' in label or 'back' in label),
    )
    radius = strand_radius_50k(R, n, npoints, root_radius, tip_start=0.72, min_tip_scale=0.06)
    save(label, p, radius, mat)


def swept_crown_guides(n, theta_range, phi_range, len_mm, lift_mm, mode='crown_sidepart', side_sign=0):
    th0, th1 = theta_range
    ph0, ph1 = phi_range
    # Area-weighted theta sampling near crown apex avoids top-down pinwheel pole pinching!
    u_th = R.uniform(0.0, 1.0, n)
    if th0 < 0.15:
        u_th = np.sqrt(u_th)
    theta = th0 + (th1 - th0) * u_th
    phi = ph0 + (ph1 - ph0) * R.uniform(0.0, 1.0, n)
    if side_sign != 0:
        phi = side_sign * np.abs(phi)

    u_root = unit(xyz(sin(theta) * sin(phi), cos(theta), sin(theta) * cos(phi)))
    p0 = attach(C + radii * u_root)

    e_down = unit(xyz(cos(theta) * sin(phi), -sin(theta), cos(theta) * cos(phi)))
    e_az = unit(xyz(cos(phi), np.zeros(n), -sin(phi)))
    e_out = u_root

    L = R.uniform(len_mm[0], len_mm[1], n)
    lf = R.uniform(lift_mm[0], lift_mm[1], n)

    if mode == 'crown_sidepart':
        # Matches lu_09_top_down & lu_02: crisp side part at viewer-right (phi_part = +0.52);
        # broad top section combs smoothly diagonally toward viewer-left (-X) & slightly back (-Z),
        # right-of-part section lies smoothly down-back toward right ear!
        part_phi = 0.52
        rel = np.arctan2(sin(phi - part_phi), cos(phi - part_phi)) + R.normal(0, 0.05, n)
        left_of_part = smooth((-rel) / 0.14)
        front_w = smooth((cos(phi) + 0.35) / 0.72)
        e_sweep = unit(xyz(
            -left_of_part * 0.80 + (1. - left_of_part) * 0.42 + R.normal(0, 0.07, n),
            0.14 * left_of_part - 0.35 * (1. - left_of_part) + R.normal(0, 0.06, n),
            -0.56 * left_of_part - 0.38 * (1. - left_of_part) + R.normal(0, 0.07, n),
        ))
        # Natural occipital crown flow behind the part (no center swirl hole!)
        e_back = unit(xyz(
            -0.25 * left_of_part + 0.18 * (1. - left_of_part) + R.normal(0, 0.10, n),
            -0.55 - 0.30 * smooth((theta - 0.40) / 0.55),
            -0.78 + R.normal(0, 0.10, n),
        ))
        t_dir = unit(e_sweep * front_w[:, None] + e_back * (1.0 - front_w)[:, None])
        L = L * (0.68 + 0.32 * left_of_part * front_w + 0.32 * (1.0 - front_w))
        lf = lf * (0.58 + 0.42 * smooth((0.80 - theta) / 0.48))
    elif mode == 'side_taper':
        # Tight executive barber fade strictly BEHIND temple hairline (sweeps slightly BACK & down around ear, ZERO bangs!)
        taper = male_graduated_taper_length(theta, phi, 'executive_fade')
        back_pull = -np.sign(phi) * 0.34
        t_dir = unit(e_down * 0.84 + e_az * back_pull[:, None] + xyz(R.normal(0, 0.05, n), np.zeros(n), -0.18 + R.normal(0, 0.05, n)))
        L = L * taper
        lf = lf * (0.35 + 0.65 * taper)
    elif mode == 'back_taper':
        # Continuous graduated barber taper from occipital crown down to tight nape hairline (lu_03/lu_04!)
        taper = male_graduated_taper_length(theta, phi, 'executive_fade')
        t_dir = unit(e_down * 0.96 + e_az * R.normal(0, 0.08, n)[:, None])
        L = L * taper
        lf = lf * (0.30 + 0.70 * taper)
    else:
        t_dir = e_down

    pts = [p0]
    for s_t in [0.16, 0.34, 0.54, 0.76, 1.0]:
        arc_out = (lf * (sin(s_t * pi * 0.85) ** 0.78) * (1.0 - 0.34 * s_t))[:, None]
        grav_y = -L * (0.03 if mode == 'crown_sidepart' else 0.12) * (s_t ** 2.0)
        disp = t_dir * (L * s_t)[:, None] + e_out * arc_out + xyz(np.zeros(n), grav_y, np.zeros(n))
        pt = p0 + disp
        vec_p = unit((pt - C) / radii)
        r_p = np.linalg.norm((pt - C) / radii, axis=-1)
        r_max = 1.0 + (lf + 5.0) / 100.0
        excess = np.maximum(0.0, r_p - r_max)
        pt = pt - vec_p * radii * (excess * 0.88)[:, None]
        pts.append(pt)
    return np.stack(pts, axis=1)


def quiff_front_guides(n, wisp=False):
    """Crisp brushed-up executive side-part wave matching lu_02, lu_03, lu_09:
    Clean open forehead hairline swept diagonally up & across toward viewer-left (-X), ZERO downward temple drape!"""
    u = R.uniform(0.0, 1.0, n)
    theta_r = 0.20 + 0.70 * R.uniform(0.0, 1.0, n)
    phi_r = 0.56 - 1.32 * u
    u_root = unit(xyz(sin(theta_r) * sin(phi_r), cos(theta_r), sin(theta_r) * cos(phi_r)))
    p0 = attach(C + radii * u_root)

    left_w = smooth((u - 0.08) / 0.14)
    sweep_L = R.uniform(34., 56., n) * (0.78 + 0.22 * (1. - u)) + (4.0 if wisp else 0.0)
    hairline_w = smooth((theta_r - 0.48) / 0.42)
    lift_h = R.uniform(9.0, 15.0, n) * (0.52 + 0.48 * hairline_w) * (0.78 + 0.22 * sin(u * pi))
    x_dir = (-left_w * 0.78 + (1. - left_w) * 0.32) + R.normal(0, 0.08, n)
    z_dir = (-0.56 - 0.14 * u) + R.normal(0, 0.07, n)

    c1 = p0 + xyz(sweep_L * 0.22 * x_dir, lift_h * 0.86, 4.0 * hairline_w + sweep_L * 0.18 * z_dir)
    c2 = p0 + xyz(sweep_L * 0.52 * x_dir, lift_h * 0.96, 1.5 * hairline_w + sweep_L * 0.46 * z_dir)
    c3 = p0 + xyz(sweep_L * 0.80 * x_dir, lift_h * 0.52 - 3. * u, sweep_L * 0.76 * z_dir)
    c4 = p0 + xyz(sweep_L * 1.00 * x_dir, -5. * u + R.normal(0, 2.5, n), sweep_L * 0.98 * z_dir)
    return np.stack([p0, c1, c2, c3, c4], axis=1)


def build():
    # Sum = 50,000 EXACT! More evenly spaced follicles on sides/nape (children=4) -> zero bald dots, zero porcupine spikes!
    dress('top_under',  swept_crown_guides(1125, (0.01, 0.90), (-pi, pi), (40, 62), (4.5, 8.2),  'crown_sidepart'), 6, .074, 1.9, .42, 0, 22, 0.014, 0.28, 0.04)  # 6,750
    dress('top_main',   swept_crown_guides(1300, (0.01, 0.92), (-pi, pi), (44, 66), (6.0, 10.5), 'crown_sidepart'), 6, .066, 1.8, .46, 1, 24, 0.017, 0.24, 0.06)  # 7,800
    dress('top_silk',   swept_crown_guides(650,  (0.03, 0.86), (-pi, pi), (44, 68), (6.8, 11.5), 'crown_sidepart'), 5, .056, 1.5, .52, 2, 24, 0.020, 0.22, 0.10)  # 3,250
    dress('top_wisp',   swept_crown_guides(400,  (0.05, 0.80), (-pi, pi), (38, 58), (7.5, 12.2), 'crown_sidepart'), 2, .042, 1.2, .76, 2, 22, 0.023, 0.30, 0.25)  #   800
    dress('quiff_main', quiff_front_guides(800,  False),                                                            6, .062, 1.7, .42, 1, 24, 0.017, 0.22, 0.06)  # 4,800
    dress('quiff_wisp', quiff_front_guides(400,  True),                                                             3, .048, 1.4, .56, 2, 22, 0.020, 0.26, 0.16)  # 1,200
    # Dense smoothly-shingled barber fade on sides & back (children=4, L=24..44mm shingled down -> ZERO gaps & ZERO spikes!)
    dress('side_crop',  np.concatenate([swept_crown_guides(1050, (0.42, 1.46), (0.86, 2.18), (28, 44), (1.4, 3.0), 'side_taper', s) for s in (-1, 1)]), 4, .072, 1.1, .24, 1, 18, 0.009, 0.32, 0.03)  # 8,400
    dress('side_taper', np.concatenate([swept_crown_guides(625,  (0.94, 1.72), (0.94, 2.16), (20, 32), (0.9, 1.8), 'side_taper', s) for s in (-1, 1)]), 4, .066, 0.9, .18, 0, 16, 0.007, 0.34, 0.02)  # 5,000
    dress('back_upper', swept_crown_guides(1600, (0.42, 1.60), (1.66, 2*pi - 1.66), (38, 58), (2.4, 4.8), 'back_taper'), 4, .072, 1.3, .30, 1, 20, 0.012, 0.26, 0.04)  # 6,400
    dress('back_nape',  swept_crown_guides(1400, (1.10, 2.08), (1.72, 2*pi - 1.72), (22, 38), (0.9, 2.0), 'back_taper'), 4, .066, 0.9, .20, 0, 16, 0.007, 0.32, 0.02)  # 5,600
    # Sum = 6750 + 7800 + 3250 + 800 + 4800 + 1200 + 8400 + 5000 + 6400 + 5600 = 50,000 EXACT!


if __name__ == '__main__':
    build()
