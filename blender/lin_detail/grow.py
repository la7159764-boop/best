"""Generate EXACTLY 50,000 cohesive lock-clumped layered short campus hair strands for Lin (01 · 林同学, 1.755 m).
Strictly modeled against generated studio design views lin_01/02/03/04/11:
- Soft airy 6:4 off-center parted textured campus bangs with crisp separated lock tips over forehead & round glasses
- Clean exposed ears with neat pre-auricular sideburns + graduated two-block occipital-to-nape taper (ZERO bowl-cut ledge!)
- Smooth dome crown flow with ZERO top-down pinwheel hole."""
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

W = HERE.parents[1] / 'artifacts' / 'lin-detail'
R = np.random.default_rng(9104229)
d = np.load(W / 'model.npz')
cloud = d['root']
HEAD_V, HEAD_Q, HEAD_SKIN = d['v'], d['q'], d['skin']
LIN_GLASSES = dict(eye_y=1608.5, cx=5.2, z_lens=138.8, lens_rx=26.5, lens_ry=22.0, lens_dx=34.5, temple_x=76.0)
C = np.array([10., 1620., 20.])
radii = np.array([84., 111., 98.])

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
    print(f'[Lin 50k Hair] {nm:12s} {P.shape} y_tips={np.quantile(P[:, -1, 1], [.01, .5, .99]).astype(int)}', flush=True)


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
        tip_pinch=tip_pinch, flyaway_frac=fly, len_jitter_mm=2.0,
    )
    roots = attach(p[:, 0])
    p += (roots - p[:, 0])[:, None, :] * (1 - smooth(t * 7))
    p = push_outside_scalp(p, min_clear=clear)
    p = resolve_hair_collisions_exact(
        p, HEAD_V, HEAD_Q, HEAD_SKIN,
        glasses_cfg=LIN_GLASSES,
        is_fringe=('fringe' in label),
        eye_y=1614.0, head_cx=5.2,
        short_hair=('side' in label or 'back' in label),
    )
    radius = strand_radius_50k(R, n, npoints, root_radius, tip_start=0.72, min_tip_scale=0.05)
    save(label, p, radius, mat)


def short_crop_guides(n, theta_range, phi_range, len_mm, lift_mm, flow_mode='down', side_sign=0):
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

    if flow_mode == 'crown_radial':
        # Natural 6:4 off-center parted campus crown (no top-down pinwheel hole!)
        part_phi = -0.26
        rel = np.arctan2(sin(phi - part_phi), cos(phi - part_phi)) + R.normal(0, 0.10, n)
        front_w = smooth((cos(phi) + 0.12) / 0.68)
        part_s = np.tanh(rel * 2.4)
        e_fwd = unit(xyz(part_s * 0.50 + R.normal(0, 0.10, n), np.full(n, -0.30), np.full(n, 0.78) + R.normal(0, 0.10, n)))
        e_back = unit(xyz(part_s * 0.16 + R.normal(0, 0.10, n), -0.52 - 0.34 * smooth((theta - 0.38) / 0.50), -0.78 + R.normal(0, 0.10, n)))
        t_dir = unit(e_fwd * front_w[:, None] + e_back * (1.0 - front_w)[:, None])
        L = L * (1.0 - 0.32 * front_w * smooth((theta - 0.32) / 0.45))
        lf = lf * (0.58 + 0.42 * smooth((0.76 - theta) / 0.48))
    elif flow_mode == 'side_sweep':
        # Clean campus two-block tapered sides exposing ears cleanly with neat sideburns (lin_03!)
        taper = male_graduated_taper_length(theta, phi, 'campus_twoblock')
        t_dir = unit(e_down * 0.88 + e_az * (np.sign(phi) * -0.22)[:, None] + xyz(R.normal(0, 0.06, n), np.zeros(n), -0.10 + R.normal(0, 0.06, n)))
        L = L * taper
        lf = lf * (0.36 + 0.64 * taper)
    elif flow_mode == 'back_taper':
        # Graduated two-block occipital -> clean tapered nape (lin_03 & lin_04!)
        taper = male_graduated_taper_length(theta, phi, 'campus_twoblock')
        t_dir = unit(e_down * 0.96 + e_az * R.normal(0, 0.09, n)[:, None])
        L = L * taper
        lf = lf * (0.32 + 0.68 * taper)
    else:
        t_dir = e_down

    pts = [p0]
    for s_t in [0.16, 0.34, 0.54, 0.76, 1.0]:
        arc_out = (lf * (sin(s_t * pi * 0.85) ** 0.80) * (1.0 - 0.34 * s_t))[:, None]
        disp = t_dir * (L * s_t)[:, None] + e_out * arc_out + xyz(np.zeros(n), -L * 0.16 * (s_t ** 2.0), np.zeros(n))
        pt = p0 + disp
        vec_p = unit((pt - C) / radii)
        r_p = np.linalg.norm((pt - C) / radii, axis=-1)
        r_max = 1.0 + (lf + 5.0) / 100.0
        excess = np.maximum(0.0, r_p - r_max)
        pt = pt - vec_p * radii * (excess * 0.85)[:, None]
        pts.append(pt)
    return np.stack(pts, axis=1)


def curtain_bangs_guides(n, thin=False):
    """Crisp separated wispy 6:4 campus bangs strictly matching lin_01, lin_02, lin_11:
    Cohesive tapered lock clusters with clear forehead breathing spaces above round glasses."""
    lock_specs = [
        (-74., 1626., -1., 1.15), (-63., 1638., -1., 1.15), (-52., 1648., -1., 1.10),
        (-40., 1658., -1., 1.00), (-30., 1668., -1., 0.80), (-22., 1678., -1., 0.50),
        (-5.,  1656.,  1., 0.28), (5.,   1648.,  1., 0.54),
        (17.,  1652.,  1., 0.76), (28.,  1648.,  1., 0.90), (39.,  1645.,  1., 1.02),
        (51.,  1640.,  1., 1.12), (63.,  1634.,  1., 1.15), (74.,  1624.,  1., 1.15),
    ]
    ws = np.array([k[3] for k in lock_specs], float)
    ws /= ws.sum()
    idx = R.choice(len(lock_specs), size=n, p=ws)
    xc = np.array([lock_specs[i][0] for i in idx])
    yc = np.array([lock_specs[i][1] for i in idx])
    sd = np.array([lock_specs[i][2] for i in idx])

    theta_r = 0.34 + 0.38 * R.uniform(0.0, 1.0, n)
    d_mag = np.clip(np.abs(xc - (-16.0)) / 88.0, 0.04, 1.0)
    phi_r = -0.24 + sd * (0.04 + 0.86 * d_mag) + R.normal(0, 0.04, n)
    u_root = unit(xyz(sin(theta_r) * sin(phi_r), cos(theta_r), sin(theta_r) * cos(phi_r)))
    p0 = attach(C + radii * u_root)

    spread_x = 2.4 if not thin else 3.6
    x_end = xc + R.normal(0, spread_x, n)
    y_end = yc + R.normal(0, 4.5 if not thin else 7.2, n) + (0.0 if not thin else -5.0)
    d_z = np.clip(np.abs(x_end - 5.0) / 80.0, 0.0, 1.0)
    z_end = 123.0 - 30.0 * (d_z ** 1.5) + R.uniform(0., 5.0, n)

    c1 = p0 + xyz(sd * (4. + 7. * d_mag), 8.5 * (1. - 0.5 * theta_r), 13. + 5. * (1. - d_mag))
    c2 = xyz(p0[:, 0] * .55 + x_end * .45 + sd * 4.0, p0[:, 1] * .50 + y_end * .50 + 11., 117. - 20. * (d_z ** 1.4) + R.uniform(2., 6., n))
    c3 = xyz(p0[:, 0] * .20 + x_end * .80 + sd * 2.5, p0[:, 1] * .22 + y_end * .78 + 5., 123. - 28. * (d_z ** 1.5) + R.uniform(0., 5., n))
    c4 = xyz(x_end, y_end, z_end)
    return np.stack([p0, c1, c2, c3, c4], axis=1)


def build():
    # EXACTLY 50,000 independent structured lock strands matching lin_01/02/03/04/11 (dense shingled sides/nape, ZERO dots/spikes!)
    dress('top_under',   short_crop_guides(1200, (0.01, 0.86), (-pi, pi), (48, 72), (5.5, 9.8),  'crown_radial'), 6, .074, 1.9, .44, 0, 22, 0.015, 0.27, 0.05)  # 7,200
    dress('top_main',    short_crop_guides(1300, (0.01, 0.88), (-pi, pi), (52, 78), (7.2, 12.5), 'crown_radial'), 6, .066, 1.8, .50, 1, 24, 0.018, 0.23, 0.07)  # 7,800
    dress('top_silk',    short_crop_guides(640,  (0.03, 0.84), (-pi, pi), (52, 80), (8.2, 14.0), 'crown_radial'), 5, .056, 1.5, .60, 2, 24, 0.022, 0.21, 0.11)  # 3,200
    dress('top_wisp',    short_crop_guides(400,  (0.05, 0.78), (-pi, pi), (46, 70), (9.0, 15.0), 'crown_radial'), 2, .042, 1.3, .86, 2, 22, 0.025, 0.30, 0.26)  #   800
    dress('fringe_main', curtain_bangs_guides(520, False),                                                        6, .054, 1.3, .42, 1, 24, 0.019, 0.20, 0.06)  # 3,120
    dress('fringe_wisp', curtain_bangs_guides(360, True),                                                         3, .042, 1.0, .56, 2, 22, 0.022, 0.25, 0.16)  # 1,080
    # Dense shingled two-block sides (exposing ears cleanly) + smooth tapered nape (children=4 -> ZERO bald dots & ZERO spikes!)
    dress('side_crop',   np.concatenate([short_crop_guides(1000, (0.46, 1.50), (0.68, 2.14), (32, 52), (1.8, 3.8), 'side_sweep', s) for s in (-1, 1)]), 4, .070, 1.2, .28, 1, 20, 0.011, 0.28, 0.04)  # 8,000
    dress('side_taper',  np.concatenate([short_crop_guides(575,  (0.96, 1.74), (0.96, 2.12), (22, 36), (1.0, 2.0), 'side_sweep', s) for s in (-1, 1)]), 4, .064, 0.9, .20, 0, 16, 0.008, 0.32, 0.03)  # 4,600
    dress('back_upper',  short_crop_guides(1850, (0.42, 1.62), (1.66, 2*pi - 1.66), (44, 70), (3.6, 7.2), 'back_taper'), 4, .072, 1.4, .34, 1, 22, 0.014, 0.25, 0.05)  # 7,400
    dress('back_nape',   short_crop_guides(1700, (1.08, 2.06), (1.72, 2*pi - 1.72), (24, 40), (1.0, 2.4), 'back_taper'), 4, .066, 0.9, .22, 0, 16, 0.008, 0.30, 0.03)  # 6,800
    # Sum = 7200 + 7800 + 3200 + 800 + 3120 + 1080 + 8000 + 4600 + 7400 + 6800 = 50,000 EXACT!


if __name__ == '__main__':
    build()
