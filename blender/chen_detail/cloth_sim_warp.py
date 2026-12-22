"""GPU-accelerated XPBD + Long-Range Attachment (LRA) cloth mechanics simulation (NVIDIA Warp).
Implements Red-Black Gauss-Seidel XPBD (stretch, diagonal shear, 2-hop bending) + LRA inextensibility
(Kim et al. / NVIDIA Flex / Chaos Cloth standard) + height-accurate anatomical body collision with
Coulomb friction for Chen's Oxford shirt torso, sleeves, and khaki cropped twill trousers.
Outputs physically solved vertex fields in mm to artifacts/chen-detail/cloth_sim_result.npz.
"""
from pathlib import Path
import sys
import time
import numpy as np
from numpy import sin, cos, pi
import warp as wp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from warp_lean_drape import LeanBodyDrapeModel, xpbd_collide_lean_body_mesh, measure_gnm_neck, build_human_trouser_grids, build_anatomical_sleeve_grids
WORK = ROOT / 'artifacts' / 'chen-detail'
WORK.mkdir(parents=True, exist_ok=True)
LEAN = LeanBodyDrapeModel(WORK / 'lean_body.npz', gender='female')
NECK = measure_gnm_neck(WORK / 'model.npz', 1356.0)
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


# -------------------- NVIDIA Warp CUDA Red-Black Gauss-Seidel XPBD Kernels --------------------

@wp.kernel
def xpbd_predict(
    pos: wp.array(dtype=wp.vec3),
    prev_pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    dt: float,
    gravity_y: float,
    damping: float,
):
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
def xpbd_solve_color(
    pos: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    e0: wp.array(dtype=int),
    e1: wp.array(dtype=int),
    rest_len: wp.array(dtype=float),
    compliance: wp.array(dtype=float),
    dt2: float,
):
    """Exact conflict-free Gauss-Seidel XPBD distance solve for one graph color batch."""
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
def xpbd_solve_seam_weld(
    pos: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    weld_row: wp.array(dtype=int),
    W: int,
):
    """Exactly weld periodic seam column 0 and column W-1 only on closed rows (keeps V-neck open!)."""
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
def xpbd_lra_tether(
    pos: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    anchor_idx: wp.array(dtype=int),
    max_dist: wp.array(dtype=float),
):
    """Long-Range Attachment (LRA) constraint: prevents unnatural rubber-band over-stretching under gravity."""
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
def xpbd_collide_height_body(
    pos: wp.array(dtype=wp.vec3),
    prev_pos: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    body_grid: wp.array(dtype=wp.vec3),
    nrm_grid: wp.array(dtype=wp.vec3),
    H: int,
    W: int,
    y_min: float,
    y_max: float,
    clearance: wp.array(dtype=float),
    friction: float,
):
    """Height-accurate collision against the anatomical body surface at the cloth vertex's actual Y height."""
    i = wp.tid()
    if inv_mass[i] <= 0.0:
        return
    col = i % W
    p = pos[i]
    # Look up the anatomical body point at the vertex's current vertical height p[1]
    u = (p[1] - y_min) / wp.max(y_max - y_min, 1.0e-5)
    u = wp.clamp(u, 0.0, 1.0)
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
def xpbd_soft_anchor(
    pos: wp.array(dtype=wp.vec3),
    target_pos: wp.array(dtype=wp.vec3),
    anchor_weight: wp.array(dtype=float),
    inv_mass: wp.array(dtype=float),
):
    i = wp.tid()
    aw = anchor_weight[i]
    if aw > 0.0 and inv_mass[i] > 0.0:
        pos[i] = pos[i] * (1.0 - aw) + target_pos[i] * aw


@wp.kernel
def xpbd_clamp_floor(
    pos: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    y_floor: float,
):
    i = wp.tid()
    if inv_mass[i] > 0.0 and pos[i][1] < y_floor:
        p = pos[i]
        pos[i] = wp.vec3(p[0], y_floor, p[2])


@wp.kernel
def xpbd_update_vel(
    pos: wp.array(dtype=wp.vec3),
    prev_pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    inv_dt: float,
    max_speed: float,
):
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
    """Partition cloth edges into conflict-free Red-Black Gauss-Seidel batches (zero race conditions)."""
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

    # 1. Vertical warp structural (2 colors: even rows, odd rows)
    add_batch(idx[0:H - 1:2, :], idx[1:H:2, :], stretch_c, extra_rest_y)
    add_batch(idx[1:H - 1:2, :], idx[2:H:2, :], stretch_c, extra_rest_y)

    # 2. Horizontal weft structural (2 colors: even cols, odd cols)
    add_batch(idx[:, 0:W - 1:2], idx[:, 1:W:2], stretch_c, extra_rest_x)
    add_batch(idx[:, 1:W - 1:2], idx[:, 2:W:2], stretch_c, extra_rest_x)

    # 3. Diagonal shear (4 conflict-free colors)
    add_batch(idx[0:H - 1:2, :-1], idx[1:H:2, 1:], shear_c, 1.0)
    add_batch(idx[1:H - 1:2, :-1], idx[2:H:2, 1:], shear_c, 1.0)
    add_batch(idx[0:H - 1:2, 1:], idx[1:H:2, :-1], shear_c, 1.0)
    add_batch(idx[1:H - 1:2, 1:], idx[2:H:2, :-1], shear_c, 1.0)

    # 4. 2-hop bending (4 conflict-free colors: vertical & horizontal)
    # For stride-2 edges (r -> r+2), groups r%4 in {0,1} vs {2,3} are strictly vertex-disjoint!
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


def build_lra_tethers(H, W, V_m, inv_mass_grid, lra_slack=1.010):
    """For each free vertex, anchor LRA tether to the nearest pinned vertex above it along its warp column."""
    anchor_idx = np.full((H, W), -1, dtype=np.int32)
    max_dist = np.zeros((H, W), dtype=np.float32)
    for c in range(W):
        # Find pinned rows in this column (usually top rows)
        pinned = np.where(inv_mass_grid[:, c] <= 0.0)[0]
        if len(pinned) == 0:
            continue
        top_pin = pinned[pinned >= H // 2]
        a_row = int(top_pin.min()) if len(top_pin) else int(pinned.max())
        pa = V_m[a_row, c]
        for r in range(H):
            if inv_mass_grid[r, c] > 0.0:
                anchor_idx[r, c] = a_row * W + c
                # Compute true arc-length along rest column so curved panels don't get pulled straight!
                lo, hi = (r, a_row) if r < a_row else (a_row, r)
                arc = np.sum(np.linalg.norm(np.diff(V_m[lo:hi + 1, c], axis=0), axis=1))
                chord = np.linalg.norm(V_m[r, c] - pa)
                max_dist[r, c] = float(max(arc, chord) * lra_slack)
    return anchor_idx.ravel(), max_dist.ravel()


def solve_panel_warp(
    name,
    V_rest_mm,
    V_body_mm,
    inv_mass_grid,
    clearance_mm,
    anchor_weight_grid,
    wrap_x=True,
    weld_rows=None,
    stretch_c=8.0e-7,
    shear_c=2.8e-5,
    bend_c=6.0e-4,
    gravity_scale=1.0,
    n_steps=110,
    substeps=6,
    iters=10,
    friction=0.42,
    dt=1.0 / 90.0,
    extra_rest_y=1.0,
    extra_rest_x=1.0,
    lra_slack=1.012,
    y_floor_mm=-1e6,
    seed=42,
    body_mesh=None,
    p_amp=0.00075,
):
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

    # Organic low-frequency micro-perturbation to break symmetry so gravity initiates natural asymmetric buckling
    rng = np.random.default_rng(seed)
    V_init = V_m.copy()
    coarse = rng.normal(0.0, p_amp, size=(max(4, H // 8), max(4, W // 8), 3))
    from scipy.ndimage import zoom as nd_zoom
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
    if weld_rows is None:
        weld_mask_np = np.ones(H, dtype=np.int32)
    else:
        weld_mask_np = np.asarray(weld_rows, dtype=np.int32)
    d_weld = wp.array(weld_mask_np, dtype=int, device=device)

    gpu_batches = []
    total_edges = 0
    for e0, e1, rl, cp in batches:
        gpu_batches.append((
            len(e0),
            wp.array(e0, dtype=int, device=device),
            wp.array(e1, dtype=int, device=device),
            wp.array(rl, dtype=float, device=device),
            wp.array(cp, dtype=float, device=device),
        ))
        total_edges += len(e0)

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
                wp.launch(
                    xpbd_collide_height_body, dim=N,
                    inputs=[d_pos, d_prev, d_inv_m, d_body, d_nrm, H, W, y_min, y_max, d_clr, friction],
                    device=device,
                )
                if body_mesh is not None:
                    wp.launch(
                        xpbd_collide_lean_body_mesh, dim=N,
                        inputs=[d_pos, d_prev, d_inv_m, body_mesh.id, d_clr, friction],
                        device=device,
                    )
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

    # Measure structural stretch accuracy (first 4 batches = vertical & horizontal warp/weft)
    pts_end = solved_m.reshape(-1, 3)
    strains = []
    for e0, e1, rl, _ in batches[:4]:
        cur_l = np.linalg.norm(pts_end[e0] - pts_end[e1], axis=1)
        strains.append(np.abs(cur_l - rl) / np.maximum(rl, 1e-6))
    strain_pct = float(np.median(np.concatenate(strains)) * 100.0)
    dy_min = float((solved_m[..., 1].min() - V_m[..., 1].min()) * 1000.0)
    print(
        f'[Warp Cloth] {name:12s} | verts={N:5d} edges={total_edges:6d} | time={time.time()-t0:.2f}s | '
        f'disp_mm: med={np.median(disp_mm):.2f} max={disp_mm.max():.2f} dy_hem={dy_min:+.1f}mm | '
        f'strain={strain_pct:.3f}% | v_med={np.median(vel_end)*1000:.2f}mm/s',
        flush=True,
    )
    return solved_m * 1000.0


def opening(y):
    return np.interp(y, [760, 1228, 1247, 1261, 1284, 1310, 1330, 1347, 1364], [0, 0, 0.4, 4.88, 21.0, 36.0, 44.0, 55.0, 59.0])


def seamx(y):
    return 4.5 + 1.467 * sin(y * 0.024) + 0.995 * cos(y * 0.009)


def base_torso_surface(t, y, y1_col, ease_x_mm=16.0, ease_z_mm=16.0, waist_taper=0.90, collar_ease=5.5):
    """Tailored female '紧致薄肌' lean-athletic Oxford shirt pattern extracted from Chen's 53k-quad lean body,
    with 360-deg neckline locked snugly onto Chen's EXACT rendered GNM neck."""
    return LEAN.sample_torso_surface(
        t, y, ease_x_mm=ease_x_mm, ease_z_mm=ease_z_mm,
        bridge_grooves=True, tailored_drape=True, waist_taper=waist_taper,
        collar_y_mm=y1_col,
        collar_cx_mm=NECK['cx'], collar_cz_mm=NECK['cz'] - 1.5,
        collar_rx_mm=NECK['rx'] + collar_ease,
        collar_rz_mm=NECK['rz'] + collar_ease * 0.85,
    )


def simulate_shirt_body():
    t, u = np.meshgrid(np.linspace(0, 2 * pi, 181), np.linspace(0, 1, 172))
    y0 = 785.0 + 54.0 * np.abs(sin(t)) ** 3
    y1 = 1359.0 - 15.0 * np.abs(sin(t)) ** 1.95 + 4.0 * np.maximum(0.0, -cos(t))
    y = y0 + u * (y1 - y0)

    ax = opening(y)
    t_eff = t + np.where(t < pi, 1.0, -1.0) * np.arcsin(
        np.clip(ax / np.maximum(62.0, np.interp(y, [1260, 1295, 1318, 1340, 1360], [160, 166, 152, 96, 62])), 0, 0.893)
    ) * smooth((cos(t) - 0.07) / 0.93)

    # Tailored slim-relaxed Oxford shirt ease over Chen's slender lean-muscle shoulders, bust & waist
    w_top = smooth((y - 1235.0) / 105.0)
    w_hip = smooth((925.0 - y) / 80.0)
    ease_x = 16.0 - 9.0 * w_top + 9.0 * w_hip
    ease_z = 16.0 - 9.0 * w_top + 10.0 * w_hip
    V_shirt = base_torso_surface(t_eff, y, y1, ease_x_mm=ease_x, ease_z_mm=ease_z, waist_taper=0.90, collar_ease=5.5)
    mod = seamx(y) - (5.0 + 1.5 * sin(y * 0.014))
    V_shirt[..., 0] += mod * smooth((cos(t_eff) - 0.39) / 0.61)

    hip_support = smooth((925.0 - y) / 70.0)
    rear_mask = np.maximum(0.0, -cos(t_eff))
    V_body = base_torso_surface(t_eff, y, y1, ease_x_mm=8.0 - 4.0 * w_top + 8.0 * hip_support,
                                ease_z_mm=9.0 - 4.0 * w_top + 12.0 * hip_support, waist_taper=0.88, collar_ease=2.0)
    V_body[..., 2] -= 8.0 * hip_support * (rear_mask ** 1.2)
    V_body[..., 0] += mod * smooth((cos(t_eff) - 0.39) / 0.61) + 2.0 * bell(y - 960.0, 140.0)

    inv_mass = np.ones((172, 181), dtype=np.float32)
    inv_mass *= (1.0 - 0.72 * smooth((y - 1265.0) / 70.0))
    inv_mass[-4:, :] = 0.0  # Collar seam pinned strictly
    # Keep V-neck lapel/placket opening (y >= 1244 along col 0 & col -1) strictly open & cleanly shaped!
    vneck_rows = y[:, 0] >= 1244.0
    inv_mass[vneck_rows, :3] = 0.0
    inv_mass[vneck_rows, -3:] = 0.0
    weld_rows = (y[:, 0] < 1244.0).astype(np.int32)

    aw = np.zeros((172, 181), dtype=np.float32)
    aw = np.maximum(aw, 0.24 * smooth((y - 1255.0) / 70.0))
    armhole = bell(y - 1218.0, 44.0) * smooth((np.abs(sin(t_eff)) - 0.90) / 0.08)
    aw = np.maximum(aw, 0.14 * armhole)
    near_placket = smooth((cos(t) - 0.988) / 0.010) * smooth((1254.0 - y) / 12.0)
    for by in (806.0, 879.0, 953.0, 1028.0, 1101.0, 1176.0, 1248.0):
        aw = np.maximum(aw, 0.22 * near_placket * bell(y - by, 9.0))

    clearance = np.full((172, 181), 8.0, dtype=np.float32)
    V_solved = solve_panel_warp(
        'shirt_body', V_shirt, V_body, inv_mass, clearance, aw,
        wrap_x=True, weld_rows=weld_rows,
        stretch_c=6.0e-7, shear_c=3.0e-5, bend_c=6.0e-4,
        gravity_scale=1.0, n_steps=115, substeps=6, iters=10, friction=0.38,
        extra_rest_y=1.007, extra_rest_x=1.006, lra_slack=1.014, seed=101,
        body_mesh=WP_TORSO_MESH,
    )
    return V_solved, t_eff, y


def simulate_sleeve(side):
    V_sleeve, V_arm, inv_mass, aw, clearance = build_anatomical_sleeve_grids(
        LEAN, side, y_bot=830.0, y_top=1322.0, hand_cx_mm=204.0, ease_mm=11.0, cx_center=4.3,
    )
    V_solved = solve_panel_warp(
        f'sleeve_{"L" if side > 0 else "R"}', V_sleeve, V_arm, inv_mass, clearance, aw,
        wrap_x=True,
        stretch_c=6.0e-7, shear_c=3.0e-5, bend_c=5.2e-4,
        gravity_scale=1.02, n_steps=115, substeps=6, iters=10, friction=0.45,
        extra_rest_y=1.026, extra_rest_x=0.998, lra_slack=1.030, y_floor_mm=826.0,
        seed=201 if side > 0 else 209,
        body_mesh=None,
    )
    return V_solved


def simulate_trouser_leg(side):
    # Relaxed straight-tapered female cropped khaki chinos (+15..18 mm real air space — NEVER skin-tight leggings!)
    V_leg, V_body, inv_mass, aw, clearance = build_human_trouser_grids(
        side, LEAN.H, gender='female', style='cropped_chino', y_bot=154.0, y_top=892.0, cx_center=4.0,
    )
    V_solved = solve_panel_warp(
        f'trouser_{"R" if side > 0 else "L"}', V_leg, V_body, inv_mass, clearance, aw,
        wrap_x=True,
        stretch_c=4.2e-7, shear_c=1.6e-5, bend_c=5.4e-4,  # crisp combed khaki twill — natural relaxed vertical drape!
        gravity_scale=0.96, n_steps=115, substeps=6, iters=10, friction=0.44,
        extra_rest_y=1.005, extra_rest_x=1.000, lra_slack=1.009, y_floor_mm=150.0,
        seed=301 if side > 0 else 309,
        body_mesh=None, p_amp=0.00030,
    )
    return V_solved


def main():
    global WP_TORSO_MESH, WP_LEGS_MESH
    wp.init()
    WP_TORSO_MESH = LEAN.create_warp_mesh('cuda:0', part='torso')
    WP_LEGS_MESH = LEAN.create_warp_mesh('cuda:0', part='legs')
    t_all = time.time()
    shirt_V, shirt_t, shirt_y = simulate_shirt_body()
    sleeve_L = simulate_sleeve(1)
    sleeve_R = simulate_sleeve(-1)
    leg_L = simulate_trouser_leg(-1)
    leg_R = simulate_trouser_leg(1)

    out_path = WORK / 'cloth_sim_result.npz'
    np.savez_compressed(
        out_path,
        shirt_V=shirt_V.astype('f4'),
        shirt_t=shirt_t.astype('f4'),
        shirt_y=shirt_y.astype('f4'),
        sleeve_L=sleeve_L.astype('f4'),
        sleeve_R=sleeve_R.astype('f4'),
        leg_L=leg_L.astype('f4'),
        leg_R=leg_R.astype('f4'),
    )
    print(f'ALL_CLOTH_SIM_DONE in {time.time() - t_all:.2f}s -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
