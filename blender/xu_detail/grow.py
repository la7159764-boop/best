"""Generate EXACTLY 50,000 cohesive lock-clumped soft 5:5 curtain-parted short hair strands for Xu (06 · 许同学, 1.732 m).
Strictly modeled against generated studio design views xu_01/03/05/10/11:
- Airy voluminous 5:5 center-parted S-curve comma curtain locks framing forehead above silver wire-frame glasses
- Natural full rounded occipital volume tapering cleanly into a neat V-nape right above white Oxford collar (ZERO bowl-cut shelf!)
- Clean crown dome coverage with ZERO top-down pinwheel hole."""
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

W = HERE.parents[1] / 'artifacts' / 'xu-detail'
R = np.random.default_rng(6063211)
d = np.load(W / 'model.npz')
cloud = d['root']
HEAD_V, HEAD_Q, HEAD_SKIN = d['v'], d['q'], d['skin']
XU_GLASSES = dict(eye_y=1587.2, cx=5.0, z_lens=137.4, lens_rx=27.2, lens_ry=19.8, lens_dx=34.4, temple_x=75.5)
C = np.array([10., 1598., 19.])
radii = np.array([83., 110., 97.])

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
    print(f'[Xu 50k Hair] {nm:12s} {P.shape} y_tips={np.quantile(P[:, -1, 1], [.01, .5, .99]).astype(int)}', flush=True)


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


def dress(label, guides, children, root_radius, clump, rough, mat, npoints=22, clear=0.019, tip_pinch=0.22, fly=0.08):
    P0 = spline(guides, npoints)
    n = len(guides) * children
    t = np.linspace(0, 1, npoints, dtype='f4')[None, :, None]
    p = lock_clump_offsets(
        R, P0, children, clump_mm=clump, rough_mm=rough,
        tip_pinch=tip_pinch, flyaway_frac=fly, len_jitter_mm=2.2,
    )
    roots = attach(p[:, 0])
    p += (roots - p[:, 0])[:, None, :] * (1 - smooth(t * 7))
    p = push_outside_scalp(p, min_clear=clear)
    p = resolve_hair_collisions_exact(
        p, HEAD_V, HEAD_Q, HEAD_SKIN,
        glasses_cfg=XU_GLASSES,
        is_fringe=('fringe' in label),
        eye_y=1592.0, head_cx=5.0,
        short_hair=('side' in label or 'back' in label),
    )
    radius = strand_radius_50k(R, n, npoints, root_radius, tip_start=0.72, min_tip_scale=0.05)
    save(label, p, radius, mat)


def fluffy_crown_guides(n, theta_range, phi_range, len_mm, lift_mm, mode='crown_curtain', side_sign=0):
    th0, th1 = theta_range
    ph0, ph1 = phi_range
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

    if mode == 'crown_curtain':
        # Soft airy 5:5 center-parted curtain crown flowing smoothly outward & back without pole swirl!
        front_w = smooth((cos(phi) + 0.18) / 0.62)
        rel = phi + R.normal(0, 0.06, n)
        lat_s = np.tanh(rel * 3.4)
        e_fwd = unit(xyz(lat_s * 0.80 + R.normal(0, 0.09, n), np.full(n, -0.14), np.full(n, 0.54) + R.normal(0, 0.09, n)))
        e_back = unit(xyz(lat_s * 0.24 + R.normal(0, 0.10, n), -0.52 - 0.34 * smooth((theta - 0.38) / 0.50), -0.78 + R.normal(0, 0.10, n)))
        t_dir = unit(e_fwd * front_w[:, None] + e_back * (1.0 - front_w)[:, None])
        center_gap = np.exp(-(phi / 0.36) ** 2) * front_w
        L = L * (1.0 - 0.34 * center_gap)
        lf = lf * (0.64 + 0.36 * smooth((0.82 - theta) / 0.48))
    elif mode == 'side_sweep':
        # Soft layered campus sides tapering neatly around the ears (matches xu_03!)
        taper = male_graduated_taper_length(theta, phi, 'soft_curtain')
        t_dir = unit(e_down * 0.88 + e_az * (np.sign(phi) * -0.22)[:, None] + xyz(R.normal(0, 0.06, n), np.zeros(n), -0.10 + R.normal(0, 0.06, n)))
        L = L * taper
        lf = lf * (0.38 + 0.62 * taper)
    elif mode == 'back_taper':
        # Rounded occipital fullness transitioning into a clean V-tapered nape (matches xu_03 & xu_05!)
        taper = male_graduated_taper_length(theta, phi, 'soft_curtain')
        t_dir = unit(e_down * 0.96 + e_az * R.normal(0, 0.09, n)[:, None])
        L = L * taper
        lf = lf * (0.32 + 0.68 * taper)
    else:
        t_dir = e_down

    pts = [p0]
    for s_t in [0.16, 0.34, 0.54, 0.76, 1.0]:
        arc_out = (lf * (sin(s_t * pi * 0.85) ** 0.78) * (1.0 - 0.30 * s_t))[:, None]
        disp = t_dir * (L * s_t)[:, None] + e_out * arc_out + xyz(np.zeros(n), -L * 0.16 * (s_t ** 2.0), np.zeros(n))
        pt = p0 + disp
        vec_p = unit((pt - C) / radii)
        r_p = np.linalg.norm((pt - C) / radii, axis=-1)
        r_max = 1.0 + (lf + 6.5) / 100.0
        excess = np.maximum(0.0, r_p - r_max)
        pt = pt - vec_p * radii * (excess * 0.84)[:, None]
        pts.append(pt)
    return np.stack(pts, axis=1)


def curtain_comma_guides(n, thin=False):
    """Voluminous 5:5 center-parted comma curtain locks strictly matching xu_01, xu_03, xu_11:
    - Discrete structured lock clusters arching UP & OUTWARD from center part (x=5)
    - Wide crisp open inverted-V forehead triangle between inner comma arches
    - Smooth S-curve wrap framing temples cleanly above silver wire-frame glasses."""
    # Structured discrete lock clusters (x_tip_offset_from_center, y_tip, side_sign, weight)
    lock_specs = [
        (-74., 1602., -1., 1.10), (-64., 1612., -1., 1.15), (-53., 1622., -1., 1.15),
        (-42., 1634., -1., 1.05), (-32., 1646., -1., 0.90), (-23., 1656., -1., 0.55),
        (23.,  1656.,  1., 0.55), (32.,  1646.,  1., 0.90), (42.,  1634.,  1., 1.05),
        (53.,  1622.,  1., 1.15), (64.,  1612.,  1., 1.15), (74.,  1602.,  1., 1.10),
    ]
    ws = np.array([k[3] for k in lock_specs], float)
    ws /= ws.sum()
    idx = R.choice(len(lock_specs), size=n, p=ws)
    xc = np.array([lock_specs[i][0] for i in idx])
    yc = np.array([lock_specs[i][1] for i in idx])
    s = np.array([lock_specs[i][2] for i in idx])
    d_n = np.clip((np.abs(xc) - 20.0) / 56.0, 0.0, 1.0)

    theta_r = 0.34 + 0.36 * R.uniform(0.0, 1.0, n)
    phi_r = s * (0.04 + 0.78 * d_n) + R.normal(0, 0.035, n)
    u_root = unit(xyz(sin(theta_r) * sin(phi_r), cos(theta_r), sin(theta_r) * cos(phi_r)))
    p0 = attach(C + radii * u_root)

    # Subtle 2 delicate center comma wisps matching xu_11
    is_wisp = (R.uniform(0., 1., n) < (0.12 if thin else 0.02))
    x_end = 5. + np.where(is_wisp, s * (14. + 10. * d_n), xc) + R.normal(0, 2.8 if not thin else 4.0, n)
    y_end = np.where(is_wisp, 1634. - 10. * d_n, yc) + R.normal(0, 4.5 if not thin else 7.0, n) + (0.0 if not thin else -4.0)
    d_z = np.clip(np.abs(x_end - 5.0) / 80.0, 0.0, 1.0)
    z_end = 123. - 36. * (d_z ** 1.45) + R.uniform(0., 5.0, n)

    c1 = p0 + xyz(s * (15. + 10. * d_n), 17. * (1. - 0.35 * theta_r), 15. + 5. * (1. - d_n))
    c2 = xyz(p0[:, 0] * .36 + x_end * .64 + s * 15., p0[:, 1] * .44 + y_end * .56 + 21., 118. - 20. * (d_z ** 1.35) + R.uniform(2., 6., n))
    c3 = xyz(p0[:, 0] * .14 + x_end * .86 + s * 7., p0[:, 1] * .18 + y_end * .82 + 9., 124. - 30. * (d_z ** 1.45) + R.uniform(0., 5., n))
    c4 = xyz(x_end, y_end, z_end)
    return np.stack([p0, c1, c2, c3, c4], axis=1)


def build():
    # EXACTLY 50,000 independent structured lock strands matching xu_01/03/05/11 (dense shingled sides/nape, ZERO dots/spikes!)
    dress('top_under',   fluffy_crown_guides(1200, (0.01, 0.86), (-pi, pi), (50, 74), (6.0, 10.5), 'crown_curtain'), 6, .074, 2.0, .46, 0, 22, 0.015, 0.27, 0.05)  # 7,200
    dress('top_main',    fluffy_crown_guides(1300, (0.01, 0.88), (-pi, pi), (52, 80), (7.8, 13.5), 'crown_curtain'), 6, .066, 1.9, .52, 1, 24, 0.018, 0.23, 0.07)  # 7,800
    dress('top_silk',    fluffy_crown_guides(640,  (0.03, 0.84), (-pi, pi), (54, 82), (8.8, 15.0), 'crown_curtain'), 5, .056, 1.6, .62, 2, 24, 0.022, 0.21, 0.11)  # 3,200
    dress('top_wisp',    fluffy_crown_guides(400,  (0.05, 0.78), (-pi, pi), (46, 72), (10., 16.5), 'crown_curtain'), 2, .042, 1.3, .88, 2, 22, 0.025, 0.30, 0.26)  #   800
    dress('fringe_main', curtain_comma_guides(680, False),                                                           6, .056, 1.6, .46, 1, 24, 0.019, 0.20, 0.06)  # 4,080
    dress('fringe_wisp', curtain_comma_guides(380, True),                                                            3, .044, 1.2, .60, 2, 22, 0.022, 0.25, 0.16)  # 1,140
    # Dense shingled tapered sides & continuous V-nape taper matching xu_03 & xu_05 (children=4 -> 100% full, ZERO spikes!)
    dress('side_crop',   np.concatenate([fluffy_crown_guides(980,  (0.46, 1.52), (0.72, 2.14), (34, 56), (2.0, 4.4), 'side_sweep', s) for s in (-1, 1)]), 4, .070, 1.3, .30, 1, 20, 0.011, 0.28, 0.04)  # 7,840
    dress('side_taper',  np.concatenate([fluffy_crown_guides(560,  (0.98, 1.74), (0.98, 2.12), (24, 38), (1.0, 2.2), 'side_sweep', s) for s in (-1, 1)]), 4, .064, 1.0, .22, 0, 16, 0.008, 0.32, 0.03)  # 4,480
    dress('back_upper',  fluffy_crown_guides(1760, (0.42, 1.62), (1.66, 2*pi - 1.66), (44, 72), (3.8, 7.6), 'back_taper'), 4, .072, 1.5, .36, 1, 22, 0.014, 0.25, 0.05)  # 7,040
    dress('back_nape',   fluffy_crown_guides(1605, (1.10, 2.08), (1.72, 2*pi - 1.72), (24, 42), (1.1, 2.4), 'back_taper'), 4, .066, 1.0, .24, 0, 16, 0.008, 0.30, 0.03)  # 6,420
    # Sum = 7200 + 7800 + 3200 + 800 + 4080 + 1140 + 7840 + 4480 + 7040 + 6420 = 50,000 EXACT!


if __name__ == '__main__':
    build()
