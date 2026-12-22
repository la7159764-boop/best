"""Generate 100,000 independent sleek chin-length off-center parted dark-brown bob hair strands for Teacher Lin (07 · 林老师, 1.652 m).
Sweeps gracefully from viewer-left 7:3 side part around her temples and curves softly inward at jawline (y ~ 1398..1432 mm),
with exact zero-penetration 3D collision resolution against her GNM face, glasses, and blazer collar."""
from pathlib import Path
import sys
import numpy as np
from numpy import pi, cos, sin
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common_rig import resolve_hair_collisions_exact

W = HERE.parents[1] / 'artifacts' / 't01-detail'
R = np.random.default_rng(7015521)
d = np.load(W / 'model.npz')
HEAD_V, HEAD_Q, HEAD_SKIN = d['v'], d['q'], d['skin']
cloud = d['root']
T01_GLASSES = dict(eye_y=1512.5, cx=5.0, z_lens=132.0, lens_rx=26.5, lens_ry=22.0, lens_dx=33.4, temple_x=73.5)

# Teacher Lin female cranial center (eye height = 1518 mm -> skull peak ~ 1632 mm, bob tips ~ 1396..1430 mm)
C = np.array([9., 1524., 18.])
radii = np.array([80., 106., 94.])


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-8)


def smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), -1)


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
    print(nm, P.shape, 'y_tips', np.quantile(P[:, -1, 1], [.01, .5, .99]).astype(int), flush=True)


def bob_guides(n, phi_range, y_end_range, lift_mm, curl_in=14.0, side_bias=0.0):
    """Generate sleek chin-length bob parent guides sweeping smoothly from a 7:3 off-center crown part
    down around the skull and curving softly inward at jawline/nape."""
    # Off-center 7:3 side part sits at x_part ~ -14 mm (viewer-left, phi ~ -0.32)
    u = R.uniform(0.0, 1.0, n)
    ph0, ph1 = phi_range
    phi = ph0 + (ph1 - ph0) * u
    # Distribute roots across crown & upper scalp (criss-crossing slightly across part so zero bare scalp stripe!)
    theta_r = R.uniform(0.03, 0.78, n)
    phi_r = phi + R.normal(0.0, 0.14, n)
    u_root = unit(xyz(sin(theta_r) * sin(phi_r), cos(theta_r), sin(theta_r) * cos(phi_r)))
    p0 = attach(C + radii * u_root)

    # Outer drape trajectory sweeping cleanly outside temples/ears/jaw and curving softly INWARD at chin tips!
    y_end = R.uniform(y_end_range[0], y_end_range[1], n)
    lf = R.uniform(lift_mm[0], lift_mm[1], n)
    # Slightly longer in front than back (classic polished A-line executive bob!)
    y_end -= 12.0 * np.maximum(0.0, cos(phi))

    # Mid-curve passes cleanly OUTSIDE skull + ears + cheeks
    s_lat = np.where(sin(phi) >= -0.22, 1.0, -1.0)
    r_mid_x = 95.0 + lf + 10.0 * np.abs(sin(phi))
    r_mid_z = 98.0 + lf * 0.85
    # End tips tuck softly inward (C-curl bob finish!)
    r_end_x = r_mid_x - curl_in * (0.65 + 0.35 * np.abs(sin(phi)))
    r_end_z = r_mid_z - curl_in * 0.80

    # Keep front bangs swept cleanly to the sides of the forehead (exposing forehead & glasses cleanly!)
    phi_mid = np.where(np.abs(phi) < 0.72, np.sign(phi + 0.22) * np.maximum(np.abs(phi), 0.78), phi)
    phi_end = np.where(np.abs(phi) < 0.85, np.sign(phi + 0.22) * np.maximum(np.abs(phi), 0.92), phi)

    p1 = p0 + xyz((r_mid_x * sin(phi_mid) - (p0[:, 0] - C[0])) * 0.42, lf * 0.75 + 6.0 * (1. - theta_r), (r_mid_z * cos(phi_mid) - (p0[:, 2] - C[2])) * 0.42)
    p2 = xyz(C[0] + r_mid_x * sin(phi_mid) + side_bias, 1528.0 + R.normal(0, 8., n), C[2] + r_mid_z * cos(phi_mid))
    p3 = xyz(C[0] + (r_mid_x * 0.96) * sin(phi_end) + side_bias * 0.5, 1468.0 + R.normal(0, 8., n), C[2] + (r_mid_z * 0.96) * cos(phi_end))
    p4 = xyz(C[0] + r_end_x * sin(phi_end), y_end, C[2] + r_end_z * cos(phi_end))
    return np.stack([p0, p1, p2, p3, p4], axis=1)


def nape_under_guides(n):
    """Dense short-to-medium under-bob nape layer hugging the occipital curve down to y ~ 1425 mm."""
    theta = R.uniform(0.88, 1.92, n)
    phi = R.uniform(1.65, 2 * pi - 1.65, n)
    u_root = unit(xyz(sin(theta) * sin(phi), cos(theta), sin(theta) * cos(phi)))
    p0 = attach(C + radii * u_root)
    y_end = R.uniform(1418., 1458., n)
    r_x = 84.0 + R.uniform(4., 11., n)
    r_z = 92.0 + R.uniform(4., 11., n)
    p1 = p0 + xyz(0., -18., -8.)
    p2 = xyz(C[0] + r_x * sin(phi), 0.55 * p0[:, 1] + 0.45 * y_end, C[2] + r_z * cos(phi))
    p3 = xyz(C[0] + (r_x - 8.) * sin(phi), y_end, C[2] + (r_z - 10.) * cos(phi))
    return np.stack([p0, p1, p2, p3], axis=1)


def dress(label, guides, children, root_radius, clump, rough, mat, npoints=28, is_fringe=False):
    P0 = spline(guides, npoints)
    n = len(guides) * children
    t = np.linspace(0, 1, npoints, dtype='f4')[None, :, None]
    start = R.normal(size=(n, 1, 3)).astype('f4')
    end = R.normal(size=(n, 1, 3)).astype('f4')
    mid = R.normal(size=(n, 1, 3)).astype('f4')
    p = P0.repeat(children, axis=0)
    osc = R.uniform(0, pi * 2, (n, 1, 3)).astype('f4')
    bend = np.maximum(0, sin(t * pi))
    p += clump * (start * (1 - t) + mid * bend * .55 + end * t * .60)
    p += rough * (sin(t * R.uniform(5, 12, (n, 1, 1)).astype('f4') + osc) * .55 + sin(t * 22 + osc) * .18) * smooth(t * 8)
    roots = attach(p[:, 0])
    p += (roots - p[:, 0])[:, None, :] * (1 - smooth(t * 7))
    p = resolve_hair_collisions_exact(
        p, HEAD_V, HEAD_Q, HEAD_SKIN,
        glasses_cfg=T01_GLASSES,
        is_fringe=is_fringe,
        eye_y=1518.0, head_cx=5.0,
    )
    density = R.uniform(.74, 1.16, (n, 1)).astype('f4')
    radius = root_radius * density * (.78 + .22 * smooth(t[:, :, 0] / .06)) * (1 - .92 * smooth((t[:, :, 0] - .82) / .18))
    save(label, p, radius, mat)


def build():
    # Exactly 100,000 independent sleek chin-length executive bob strands across 10 anatomical layers!
    dress('crown_under',  bob_guides(1500, (-pi, pi),       (1408, 1438), (8, 14),  16.0),  8, .054, 2.2, .72, 0, 28)  # 12,000
    dress('crown_main',   bob_guides(1800, (-pi, pi),       (1400, 1432), (12, 19), 15.0),  8, .046, 1.9, .78, 1, 28)  # 14,400
    dress('crown_silk',   bob_guides(1100, (-pi, pi),       (1396, 1428), (15, 22), 13.0),  6, .038, 1.6, .88, 2, 28)  #  6,600
    dress('crown_wisp',   bob_guides(500,  (-pi, pi),       (1404, 1442), (17, 25), 10.0),  2, .028, 1.4, 1.3, 2, 26)  #  1,000
    dress('sweep_right',  bob_guides(1400, (-0.30, 1.45),   (1394, 1426), (12, 20), 16.0, +4.0), 8, .046, 1.6, .70, 1, 28)  # 11,200
    dress('sweep_left',   bob_guides(1100, (-1.45, -0.30),  (1398, 1430), (10, 17), 15.0, -3.0), 8, .046, 1.6, .70, 1, 28)  #  8,800
    dress('side_frame',   bob_guides(1250, (-1.85, 1.85),   (1392, 1424), (11, 18), 18.0),  8, .048, 1.7, .68, 1, 28)  # 10,000
    dress('back_outer',   bob_guides(1750, (1.55, 2*pi-1.55),(1406, 1434),(12, 20), 16.0),  8, .052, 1.8, .68, 1, 28)  # 14,000
    dress('back_inner',   bob_guides(1500, (1.55, 2*pi-1.55),(1412, 1442),(8, 14),  18.0),  8, .054, 1.8, .64, 0, 26)  # 12,000
    dress('nape_under',   nape_under_guides(1250),                                           8, .050, 1.4, .52, 0, 22)  # 10,000
    # Sum = 12000 + 14400 + 6600 + 1000 + 11200 + 8800 + 10000 + 14000 + 12000 + 10000 = 100,000 EXACT!


if __name__ == '__main__':
    build()
