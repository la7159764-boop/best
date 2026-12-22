"""NVIDIA Warp GPU XPBD + LRA cloth mechanics solver for Lu (05 · 陆同学, stu-job-sprint, male, height 1.785 m).
Simulates:
1. Charcoal-black minimalist open-zip Harrington cotton-twill jacket torso & sleeves.
2. Light heather-gray pure-cotton piqué inner POLO shirt torso.
3. Deep navy slim-straight cotton twill chinos (#222E40) draping cleanly above black Derby shoes.
Outputs solved vertex fields in mm to artifacts/lu-detail/cloth_sim_result.npz.
"""
from pathlib import Path
import sys
import time
import numpy as np
from numpy import sin, cos, pi
from scipy.ndimage import zoom as nd_zoom
import warp as wp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from warp_lean_drape import LeanBodyDrapeModel, xpbd_collide_lean_body_mesh, measure_gnm_neck, build_human_trouser_grids, build_anatomical_sleeve_grids
WORK = ROOT / 'artifacts' / 'lu-detail'
WORK.mkdir(parents=True, exist_ok=True)
LEAN = LeanBodyDrapeModel(WORK / 'lean_body.npz', gender='male')
NECK = measure_gnm_neck(WORK / 'model.npz', 1492.0)
WP_TORSO_MESH = None
WP_LEGS_MESH = None


def bell(x, s):
    return np.exp(-(x / s) ** 2)


def smooth(t):
    h = np.clip(t, 0.0, 1.0)
    return h * h * (3.0 - 2.0 * h)


def sp(x, k):
    return np.sign(x) * np.abs(x) ** k


def xyz(*a):
    return np.stack(np.broadcast_arrays(*a), -1)


def spline(knots, x):
    a = np.array(knots, float)
    t = np.clip(x, a[0, 0], a[-1, 0])
    ix = np.searchsorted(a[:, 0], t, side='right').clip(1, len(a) - 1)
    h = a[ix, 0] - a[ix - 1, 0]
    u = ((t - a[ix - 1, 0]) / h)[..., None]
    slope = np.gradient(a[:, 1:], a[:, 0], axis=0)
    b = (1 - 3 * u * u + 2 * u ** 3) * a[ix - 1, 1:] + (3 * u * u - 2 * u ** 3) * a[ix, 1:]
    b += ((u ** 3 - 2 * u * u + u) * slope[ix - 1] + (u ** 3 - u * u) * slope[ix]) * h[..., None]
    return np.moveaxis(b, -1, 0)


@wp.kernel
def xpbd_predict(pos: wp.array(dtype=wp.vec3), prev_pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3),
                 inv_mass: wp.array(dtype=float), dt: float, gravity_y: float, damping: float):
    i = wp.tid()
    w = inv_mass[i]
    p = pos[i]
    prev_pos[i] = p
    if w <= 0.0:
        return
    v = vel[i] * damping + wp.vec3(0.0, gravity_y * dt, 0.0)
    vel[i] = v
    pos[i] = p + v * dt


@wp.kernel
def xpbd_solve_color(pos: wp.array(dtype=wp.vec3), inv_mass: wp.array(dtype=float),
                     e0: wp.array(dtype=int), e1: wp.array(dtype=int),
                     rest_len: wp.array(dtype=float), compliance: wp.array(dtype=float), dt2: float):
    e = wp.tid()
    i0 = e0[e]
    i1 = e1[e]
    w0 = inv_mass[i0]
    w1 = inv_mass[i1]
    wsum = w0 + w1
    if wsum <= 0.0:
        return
    p0 = pos[i0]
    p1 = pos[i1]
    diff = p0 - p1
    d = wp.length(diff)
    if d < 1.0e-7:
        return
    C = d - rest_len[e]
    alpha = compliance[e] / dt2
    lam = -C / (wsum + alpha)
    corr = (diff / d) * lam
    if w0 > 0.0:
        pos[i0] = p0 + corr * w0
    if w1 > 0.0:
        pos[i1] = p1 - corr * w1


@wp.kernel
def xpbd_solve_seam_weld(pos: wp.array(dtype=wp.vec3), inv_mass: wp.array(dtype=float),
                         weld_row: wp.array(dtype=int), W: int):
    r = wp.tid()
    if weld_row[r] == 0:
        return
    i0 = r * W
    i1 = r * W + (W - 1)
    w0 = inv_mass[i0]
    w1 = inv_mass[i1]
    if w0 <= 0.0 and w1 <= 0.0:
        return
    mid = (pos[i0] + pos[i1]) * 0.5
    if w0 > 0.0 and w1 > 0.0:
        pos[i0] = mid
        pos[i1] = mid
    elif w0 > 0.0:
        pos[i0] = pos[i1]
    else:
        pos[i1] = pos[i0]


@wp.kernel
def xpbd_lra_tether(pos: wp.array(dtype=wp.vec3), inv_mass: wp.array(dtype=float),
                    anchor_idx: wp.array(dtype=int), max_dist: wp.array(dtype=float)):
    i = wp.tid()
    if inv_mass[i] <= 0.0:
        return
    ai = anchor_idx[i]
    if ai < 0:
        return
    md = max_dist[i]
    p = pos[i]
    pa = pos[ai]
    diff = p - pa
    d = wp.length(diff)
    if d > md and d > 1.0e-7:
        pos[i] = pa + diff * (md / d)


@wp.kernel
def xpbd_collide_height_body(pos: wp.array(dtype=wp.vec3), prev_pos: wp.array(dtype=wp.vec3),
                             inv_mass: wp.array(dtype=float), body_grid: wp.array(dtype=wp.vec3),
                             nrm_grid: wp.array(dtype=wp.vec3), H: int, W: int,
                             y_min: float, y_max: float, clearance: wp.array(dtype=float), friction: float):
    i = wp.tid()
    if inv_mass[i] <= 0.0:
        return
    col = i % W
    p = pos[i]
    u = wp.clamp((p[1] - y_min) / wp.max(y_max - y_min, 1.0e-5), 0.0, 1.0)
    rf = u * float(H - 1)
    r0 = wp.min(int(rf), H - 2)
    frac = rf - float(r0)
    idx0 = r0 * W + col
    idx1 = (r0 + 1) * W + col
    bp = body_grid[idx0] * (1.0 - frac) + body_grid[idx1] * frac
    n = wp.normalize(nrm_grid[idx0] * (1.0 - frac) + nrm_grid[idx1] * frac)
    sd = wp.dot(p - bp, n)
    clr = clearance[i]
    if sd < clr:
        p_new = p + n * (clr - sd)
        disp = p_new - prev_pos[i]
        disp_n = n * wp.dot(disp, n)
        disp_t = disp - disp_n
        pos[i] = prev_pos[i] + disp_n + disp_t * (1.0 - friction)


@wp.kernel
def xpbd_soft_anchor(pos: wp.array(dtype=wp.vec3), target_pos: wp.array(dtype=wp.vec3),
                     anchor_weight: wp.array(dtype=float), inv_mass: wp.array(dtype=float)):
    i = wp.tid()
    aw = anchor_weight[i]
    if aw > 0.0 and inv_mass[i] > 0.0:
        pos[i] = pos[i] * (1.0 - aw) + target_pos[i] * aw


@wp.kernel
def xpbd_clamp_floor(pos: wp.array(dtype=wp.vec3), inv_mass: wp.array(dtype=float), y_floor: float):
    i = wp.tid()
    if inv_mass[i] > 0.0 and pos[i][1] < y_floor:
        p = pos[i]
        pos[i] = wp.vec3(p[0], y_floor, p[2])


@wp.kernel
def xpbd_update_vel(pos: wp.array(dtype=wp.vec3), prev_pos: wp.array(dtype=wp.vec3),
                    vel: wp.array(dtype=wp.vec3), inv_mass: wp.array(dtype=float),
                    inv_dt: float, max_speed: float):
    i = wp.tid()
    if inv_mass[i] <= 0.0:
        vel[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    v = (pos[i] - prev_pos[i]) * inv_dt
    spd = wp.length(v)
    if spd > max_speed:
        v = v * (max_speed / spd)
    vel[i] = v


def build_colored_batches(H, W, rest_V, stretch_c, shear_c, bend_c, extra_rest_y=1.0, extra_rest_x=1.0):
    idx = np.arange(H * W, dtype=np.int32).reshape(H, W)
    pts = rest_V.reshape(-1, 3)
    batches = []

    def add_batch(a, b, comp, scale=1.0):
        if a.size == 0:
            return
        e0 = a.ravel().astype(np.int32)
        e1 = b.ravel().astype(np.int32)
        rl = (np.linalg.norm(pts[e0] - pts[e1], axis=1) * scale).astype(np.float32)
        cp = np.full(e0.size, comp, dtype=np.float32)
        batches.append((e0, e1, rl, cp))

    add_batch(idx[0:H - 1:2, :], idx[1:H:2, :], stretch_c, extra_rest_y)
    add_batch(idx[1:H - 1:2, :], idx[2:H:2, :], stretch_c, extra_rest_y)
    add_batch(idx[:, 0:W - 1:2], idx[:, 1:W:2], stretch_c, extra_rest_x)
    add_batch(idx[:, 1:W - 1:2], idx[:, 2:W:2], stretch_c, extra_rest_x)
    add_batch(idx[0:H - 1:2, :-1], idx[1:H:2, 1:], shear_c, 1.0)
    add_batch(idx[1:H - 1:2, :-1], idx[2:H:2, 1:], shear_c, 1.0)
    add_batch(idx[0:H - 1:2, 1:], idx[1:H:2, :-1], shear_c, 1.0)
    add_batch(idx[1:H - 1:2, 1:], idx[2:H:2, :-1], shear_c, 1.0)
    r_idx = np.arange(H - 2)
    add_batch(idx[r_idx[(r_idx % 4) < 2], :], idx[r_idx[(r_idx % 4) < 2] + 2, :], bend_c, extra_rest_y)
    add_batch(idx[r_idx[(r_idx % 4) >= 2], :], idx[r_idx[(r_idx % 4) >= 2] + 2, :], bend_c, extra_rest_y)
    c_idx = np.arange(W - 2)
    add_batch(idx[:, c_idx[(c_idx % 4) < 2]], idx[:, c_idx[(c_idx % 4) < 2] + 2], bend_c, extra_rest_x)
    add_batch(idx[:, c_idx[(c_idx % 4) >= 2]], idx[:, c_idx[(c_idx % 4) >= 2] + 2], bend_c, extra_rest_x)
    return batches


def grid_normals(V):
    du = np.gradient(V, axis=1)
    dv = np.gradient(V, axis=0)
    n = np.cross(dv, du)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    return (n / np.maximum(norm, 1e-8)).astype(np.float32)


def build_lra_tethers(H, W, V_m, inv_mass_grid, lra_slack=1.016):
    anchor_idx = np.full((H, W), -1, dtype=np.int32)
    max_dist = np.zeros((H, W), dtype=np.float32)
    for c in range(W):
        pinned = np.where(inv_mass_grid[:, c] <= 0.0)[0]
        if len(pinned) == 0:
            continue
        top_pin = pinned[pinned >= H // 2]
        a_row = int(top_pin.min()) if len(top_pin) else int(pinned.max())
        pa = V_m[a_row, c]
        for r in range(H):
            if inv_mass_grid[r, c] > 0.0:
                anchor_idx[r, c] = a_row * W + c
                lo, hi = (r, a_row) if r < a_row else (a_row, r)
                arc = np.sum(np.linalg.norm(np.diff(V_m[lo:hi + 1, c], axis=0), axis=1))
                chord = np.linalg.norm(V_m[r, c] - pa)
                max_dist[r, c] = float(max(arc, chord) * lra_slack)
    return anchor_idx.ravel(), max_dist.ravel()


def solve_panel_warp(name, V_rest_mm, V_body_mm, inv_mass_grid, clearance_mm, anchor_weight_grid,
                     wrap_x=True, weld_rows=None, stretch_c=5.0e-7, shear_c=2.2e-5, bend_c=3.0e-4,
                     gravity_scale=1.0, n_steps=115, substeps=6, iters=10, friction=0.42,
                     dt=1.0 / 90.0, extra_rest_y=1.0, extra_rest_x=1.0, lra_slack=1.016,
                     y_floor_mm=-1e6, seed=42, body_mesh=None, p_amp=0.00080):
    H, W, _ = V_rest_mm.shape
    N = H * W
    V_m = (V_rest_mm * 0.001).astype(np.float32)
    B_m = (V_body_mm * 0.001).astype(np.float32)

    N_body = grid_normals(B_m)
    center_est = B_m.mean(axis=1, keepdims=True)
    if np.sum(N_body * (B_m - center_est), axis=-1).mean() < 0:
        N_body = -N_body

    batches = build_colored_batches(H, W, V_m, stretch_c, shear_c, bend_c, extra_rest_y, extra_rest_x)
    anchor_idx, max_dist = build_lra_tethers(H, W, V_m, inv_mass_grid, lra_slack=lra_slack)

    rng = np.random.default_rng(seed)
    V_init = V_m.copy()
    coarse = rng.normal(0.0, p_amp, size=(max(4, H // 8), max(4, W // 8), 3))
    pert = nd_zoom(coarse, (H / coarse.shape[0], W / coarse.shape[1], 1.0), order=1).astype(np.float32)
    V_init += pert * (inv_mass_grid[..., None] > 0)

    device = 'cuda:0'
    d_pos = wp.array(V_init.reshape(-1, 3), dtype=wp.vec3, device=device)
    d_prev = wp.array(V_init.reshape(-1, 3), dtype=wp.vec3, device=device)
    d_vel = wp.zeros(N, dtype=wp.vec3, device=device)
    d_inv_m = wp.array(inv_mass_grid.astype(np.float32).ravel(), dtype=float, device=device)
    d_body = wp.array(B_m.reshape(-1, 3), dtype=wp.vec3, device=device)
    d_nrm = wp.array(N_body.reshape(-1, 3), dtype=wp.vec3, device=device)
    d_clr = wp.array((clearance_mm * 0.001).astype(np.float32).ravel(), dtype=float, device=device)
    d_tgt = wp.array(V_m.reshape(-1, 3), dtype=wp.vec3, device=device)
    d_aw = wp.array(anchor_weight_grid.astype(np.float32).ravel(), dtype=float, device=device)
    d_aidx = wp.array(anchor_idx, dtype=int, device=device)
    d_mdist = wp.array(max_dist, dtype=float, device=device)
    weld_mask_np = np.ones(H, dtype=np.int32) if weld_rows is None else np.asarray(weld_rows, dtype=np.int32)
    d_weld = wp.array(weld_mask_np, dtype=int, device=device)

    gpu_batches = [(len(e0), wp.array(e0, dtype=int, device=device), wp.array(e1, dtype=int, device=device),
                    wp.array(rl, dtype=float, device=device), wp.array(cp, dtype=float, device=device))
                   for e0, e1, rl, cp in batches]

    y_min = float(B_m[..., 1].min())
    y_max = float(B_m[..., 1].max())
    sub_dt = dt / substeps
    dt2 = sub_dt * sub_dt
    inv_dt = 1.0 / sub_dt
    g_y = -9.81 * gravity_scale
    y_floor_m = float(y_floor_mm * 0.001)

    t0 = time.time()
    for step in range(n_steps):
        progress = step / max(1, n_steps - 1)
        damp = 0.990 - 0.045 * smooth((progress - 0.62) / 0.38)
        for _ in range(substeps):
            wp.launch(xpbd_predict, dim=N, inputs=[d_pos, d_prev, d_vel, d_inv_m, sub_dt, g_y, damp], device=device)
            for _ in range(iters):
                for m_cnt, de0, de1, drl, dcp in gpu_batches:
                    wp.launch(xpbd_solve_color, dim=m_cnt, inputs=[d_pos, d_inv_m, de0, de1, drl, dcp, dt2], device=device)
                if wrap_x:
                    wp.launch(xpbd_solve_seam_weld, dim=H, inputs=[d_pos, d_inv_m, d_weld, W], device=device)
                wp.launch(xpbd_lra_tether, dim=N, inputs=[d_pos, d_inv_m, d_aidx, d_mdist], device=device)
                wp.launch(xpbd_collide_height_body, dim=N,
                          inputs=[d_pos, d_prev, d_inv_m, d_body, d_nrm, H, W, y_min, y_max, d_clr, friction],
                          device=device)
                if body_mesh is not None:
                    wp.launch(xpbd_collide_lean_body_mesh, dim=N,
                              inputs=[d_pos, d_prev, d_inv_m, body_mesh.id, d_clr, friction],
                              device=device)
                wp.launch(xpbd_soft_anchor, dim=N, inputs=[d_pos, d_tgt, d_aw, d_inv_m], device=device)
                if y_floor_mm > -1e5:
                    wp.launch(xpbd_clamp_floor, dim=N, inputs=[d_pos, d_inv_m, y_floor_m], device=device)
            wp.launch(xpbd_update_vel, dim=N, inputs=[d_pos, d_prev, d_vel, d_inv_m, inv_dt, 1.2], device=device)

    wp.synchronize()
    solved_m = d_pos.numpy().reshape(H, W, 3)
    vel_end = np.linalg.norm(d_vel.numpy(), axis=1)
    disp_mm = np.linalg.norm((solved_m - V_m) * 1000.0, axis=-1)
    assert np.isfinite(solved_m).all(), f'Non-finite cloth vertices in {name}'
    if wrap_x:
        w_idx = weld_mask_np > 0
        seam_mid = 0.5 * (solved_m[w_idx, 0] + solved_m[w_idx, -1])
        solved_m[w_idx, 0] = seam_mid
        solved_m[w_idx, -1] = seam_mid

    pts_end = solved_m.reshape(-1, 3)
    strains = [np.abs(np.linalg.norm(pts_end[e0] - pts_end[e1], axis=1) - rl) / np.maximum(rl, 1e-6)
               for e0, e1, rl, _ in batches[:4]]
    strain_pct = float(np.median(np.concatenate(strains)) * 100.0)
    print(f'[Lu Warp Cloth] {name:12s} | verts={N:5d} | time={time.time()-t0:.2f}s | '
          f'disp_mm: med={np.median(disp_mm):.2f} max={disp_mm.max():.2f} | strain={strain_pct:.3f}% | '
          f'v_med={np.median(vel_end)*1000:.2f}mm/s', flush=True)
    return solved_m * 1000.0


def polo_surface(t, y, y1_neck, ease_x_mm=14.0, ease_z_mm=15.0, waist_taper=0.90, collar_ease=4.5):
    """Trim athletic '薄肌' lean-muscle torso for Lu's inner heather-gray cotton polo shirt,
    with 360-deg neckline locked snugly onto Lu's EXACT rendered GNM neck."""
    return LEAN.sample_torso_surface(
        t, y, ease_x_mm=ease_x_mm, ease_z_mm=ease_z_mm,
        bridge_grooves=True, tailored_drape=True, waist_taper=waist_taper,
        collar_y_mm=y1_neck,
        collar_cx_mm=NECK['cx'], collar_cz_mm=NECK['cz'] - 1.5,
        collar_rx_mm=NECK['rx'] + collar_ease,
        collar_rz_mm=NECK['rz'] + collar_ease * 0.85,
    )


def simulate_polo_body():
    t, u = np.meshgrid(np.linspace(0, 2 * pi, 145), np.linspace(0, 1, 140))
    y0 = 900.0 + 3.0 * np.abs(sin(t)) ** 2
    # Unbuttoned top-button POLO V-placket opening exposing lower throat/clavicle cleanly (stu-job-sprint.png!)
    dt_front = np.minimum(t, 2 * pi - t)
    v_open = 66.0 * np.maximum(0.0, 1.0 - dt_front / 0.36) ** 1.15
    y1_neck = 1492.0 - 16.0 * (np.maximum(0.0, cos(t)) ** 1.6) - 6.0 * np.abs(sin(t)) ** 2.0 + 2.0 * np.maximum(0.0, -cos(t))
    y1 = 1492.0 - v_open - 6.0 * np.abs(sin(t)) ** 2.0 + 2.0 * np.maximum(0.0, -cos(t))
    y = y0 + u * (y1 - y0)

    w_neck = smooth((y - 1445.0) / 55.0)
    ease_x = 13.0 - 5.0 * w_neck
    ease_z = 15.0 - 6.0 * w_neck
    V_polo = polo_surface(t, y, y1_neck, ease_x_mm=ease_x, ease_z_mm=ease_z, waist_taper=0.90, collar_ease=4.5)

    hip_sup = smooth((1005.0 - y) / 70.0)
    V_body = polo_surface(t, y, y1_neck, ease_x_mm=7.0 + 4.0 * hip_sup, ease_z_mm=9.0 + 8.0 * hip_sup, waist_taper=0.89, collar_ease=1.5)

    inv_mass = np.ones((140, 145), dtype=np.float32)
    inv_mass *= (1.0 - 0.72 * smooth((y - 1398.0) / 75.0))
    inv_mass[-4:, :] = 0.0

    aw = np.zeros((140, 145), dtype=np.float32)
    aw = np.maximum(aw, 0.24 * smooth((y - 1385.0) / 75.0))
    aw = np.maximum(aw, 0.08 * smooth((945.0 - y) / 40.0))

    clearance = np.full((140, 145), 8.0, dtype=np.float32)
    V_solved = solve_panel_warp(
        'polo_inner', V_polo, V_body, inv_mass, clearance, aw,
        wrap_x=True,
        stretch_c=4.0e-7, shear_c=1.8e-5, bend_c=2.8e-4,
        gravity_scale=0.96, n_steps=95, substeps=6, iters=10, friction=0.45,
        extra_rest_y=1.005, extra_rest_x=1.000, lra_slack=1.010, y_floor_mm=892.0, seed=501,
        body_mesh=WP_TORSO_MESH,
    )
    return V_solved, t, y


def jacket_surface(t, y, y1_col, ease_x_mm=26.0, ease_z_mm=30.0, waist_taper=0.93, collar_ease=10.5):
    """Structured tailored charcoal-black Harrington jacket shell draping cleanly OUTSIDE Lu's lean-muscle inner polo,
    with its collar seam locked snugly onto Lu's real GNM neck + POLO collar."""
    return LEAN.sample_torso_surface(
        t, y, ease_x_mm=ease_x_mm, ease_z_mm=ease_z_mm,
        bridge_grooves=True, tailored_drape=True, waist_taper=waist_taper,
        collar_y_mm=y1_col,
        collar_cx_mm=NECK['cx'], collar_cz_mm=NECK['cz'] - 1.5,
        collar_rx_mm=NECK['rx'] + collar_ease,
        collar_rz_mm=NECK['rz'] + collar_ease * 0.90,
    )


def simulate_harrington_body():
    # Open-zip front channel: t in [open_t, 2*pi - open_t] leaves ~118mm crisp opening showing the gray POLO & collar!
    open_t = 0.325
    t, u = np.meshgrid(np.linspace(open_t, 2 * pi - open_t, 169), np.linspace(0, 1, 168))
    y0 = 924.0 + 3.0 * np.abs(sin(t)) ** 2
    y1 = 1488.0 - 24.0 * (np.maximum(0.0, cos(t)) ** 1.4) - 6.0 * np.abs(sin(t)) ** 2.0 + 2.0 * np.maximum(0.0, -cos(t))
    y = y0 + u * (y1 - y0)

    w_top = smooth((y - 1358.0) / 115.0)
    w_hem_in = smooth((995.0 - y) / 70.0)
    ease_x = 26.0 - 11.0 * w_top + 2.0 * w_hem_in
    ease_z = 30.0 - 12.0 * w_top + 5.0 * w_hem_in
    V_jk = jacket_surface(t, y, y1, ease_x_mm=ease_x, ease_z_mm=ease_z, waist_taper=0.93, collar_ease=10.5)

    hip_sup = smooth((1020.0 - y) / 75.0)
    V_body = jacket_surface(t, y, y1, ease_x_mm=19.0 - 5.0 * w_top + 5.0 * hip_sup,
                            ease_z_mm=23.0 - 6.0 * w_top + 10.0 * hip_sup, waist_taper=0.91, collar_ease=6.5)

    inv_mass = np.ones((168, 169), dtype=np.float32)
    inv_mass *= (1.0 - 0.72 * smooth((y - 1398.0) / 75.0))
    inv_mass[-4:, :] = 0.0   # Collar seam pinned cleanly at anatomical neck base
    inv_mass[:2, :] = 0.0    # Bottom seam joined to elastic ribbed jacket hem (soft hold above -> ZERO shelf bunching!)

    aw = np.zeros((168, 169), dtype=np.float32)
    aw = np.maximum(aw, 0.24 * smooth((y - 1385.0) / 75.0))
    aw = np.maximum(aw, 0.09 * smooth((975.0 - y) / 55.0))
    # Gentle stiffening along front zipper tape edges so open edges hang clean & straight!
    edge_z = smooth((0.06 - np.minimum(t - open_t, (2 * pi - open_t) - t)) / 0.06)
    aw = np.maximum(aw, 0.24 * edge_z)
    armhole = bell(y - 1325.0, 52.0) * smooth((np.abs(sin(t)) - 0.90) / 0.08)
    aw = np.maximum(aw, 0.14 * armhole)

    clearance = np.full((168, 169), 18.0, dtype=np.float32)
    V_solved = solve_panel_warp(
        'harrington', V_jk, V_body, inv_mass, clearance, aw,
        wrap_x=False,
        stretch_c=3.8e-7, shear_c=1.8e-5, bend_c=3.8e-4,  # crisp structured cotton gabardine jacket
        gravity_scale=1.00, n_steps=115, substeps=6, iters=10, friction=0.40,
        extra_rest_y=1.008, extra_rest_x=1.003, lra_slack=1.014, y_floor_mm=918.0, seed=509,
        body_mesh=WP_TORSO_MESH,
    )
    return V_solved, t, y


def simulate_sleeve(side):
    V_slv, V_arm, inv_mass, aw, clearance = build_anatomical_sleeve_grids(
        LEAN, side, y_bot=922.0, y_top=1450.0, hand_cx_mm=252.0, ease_mm=15.0, cx_center=5.0,
    )
    V_solved = solve_panel_warp(
        f'sleeve_{"L" if side > 0 else "R"}', V_slv, V_arm, inv_mass, clearance, aw,
        wrap_x=True,
        stretch_c=3.8e-7, shear_c=1.6e-5, bend_c=3.6e-4,
        gravity_scale=1.02, n_steps=115, substeps=6, iters=10, friction=0.44,
        extra_rest_y=1.026, extra_rest_x=0.998, lra_slack=1.030, y_floor_mm=916.0,
        seed=517 if side > 0 else 523,
        body_mesh=None,
    )
    return V_solved


def simulate_chino_leg(side):
    # Modern relaxed-straight deep navy cotton chinos (+18..22 mm real air space — NEVER skin-tight leggings!)
    V_leg, V_body, inv_mass, aw, clearance = build_human_trouser_grids(
        side, LEAN.H, gender='male', style='chino', y_bot=95.0, y_top=985.0, cx_center=5.0,
    )
    V_solved = solve_panel_warp(
        f'chino_{"R" if side > 0 else "L"}', V_leg, V_body, inv_mass, clearance, aw,
        wrap_x=True,
        stretch_c=3.4e-7, shear_c=1.6e-5, bend_c=5.4e-4,  # crisp combed cotton twill — natural vertical drape!
        gravity_scale=0.96, n_steps=115, substeps=6, iters=10, friction=0.44,
        extra_rest_y=1.005, extra_rest_x=1.000, lra_slack=1.009, y_floor_mm=91.0,
        seed=531 if side > 0 else 539,
        body_mesh=None, p_amp=0.00030,
    )
    return V_solved


def main():
    global WP_TORSO_MESH, WP_LEGS_MESH
    wp.init()
    WP_TORSO_MESH = LEAN.create_warp_mesh('cuda:0', part='torso')
    WP_LEGS_MESH = LEAN.create_warp_mesh('cuda:0', part='legs')
    t_all = time.time()
    polo_V, polo_t, polo_y = simulate_polo_body()
    jk_V, jk_t, jk_y = simulate_harrington_body()
    sleeve_L = simulate_sleeve(1)
    sleeve_R = simulate_sleeve(-1)
    pant_L = simulate_chino_leg(-1)
    pant_R = simulate_chino_leg(1)

    out_path = WORK / 'cloth_sim_result.npz'
    np.savez_compressed(
        out_path,
        polo_V=polo_V.astype('f4'),
        polo_t=polo_t.astype('f4'),
        polo_y=polo_y.astype('f4'),
        jk_V=jk_V.astype('f4'),
        jk_t=jk_t.astype('f4'),
        jk_y=jk_y.astype('f4'),
        sleeve_L=sleeve_L.astype('f4'),
        sleeve_R=sleeve_R.astype('f4'),
        pant_L=pant_L.astype('f4'),
        pant_R=pant_R.astype('f4'),
    )
    print(f'LU_ALL_CLOTH_SIM_DONE in {time.time() - t_all:.2f}s -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
