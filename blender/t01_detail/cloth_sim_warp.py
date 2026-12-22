"""NVIDIA Warp GPU XPBD + LRA cloth mechanics solver for Teacher Lin (07 · 林老师, T01_positioning, female 1.652 m).
Simulates:
1. Deep navy tailored slim-fit women's blazer torso & sleeves (#1B273A).
2. Ivory-white matte silk crew-neck blouse tucked into high-waist trousers.
3. Deep navy high-waist slim-straight cigarette dress trousers (#1F2D42) with sharp pressed crease.
Outputs solved vertex fields in mm to artifacts/t01-detail/cloth_sim_result.npz.
"""
from pathlib import Path
import time
import numpy as np
from numpy import sin, cos, pi
from scipy.ndimage import zoom as nd_zoom
import warp as wp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / 'artifacts' / 't01-detail'
WORK.mkdir(parents=True, exist_ok=True)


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
                     y_floor_mm=-1e6, seed=42):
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
    coarse = rng.normal(0.0, 0.00075, size=(max(4, H // 8), max(4, W // 8), 3))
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
    print(f'[T01 Warp Cloth] {name:12s} | verts={N:5d} | time={time.time()-t0:.2f}s | '
          f'disp_mm: med={np.median(disp_mm):.2f} max={disp_mm.max():.2f} | strain={strain_pct:.3f}% | '
          f'v_med={np.median(vel_end)*1000:.2f}mm/s', flush=True)
    return solved_m * 1000.0


def blouse_surface(t, y, ease_x=1.0, ease_z=1.0):
    """Graceful tailored female silhouette for ivory silk crew-neck blouse (1.652 m)."""
    w, rf, rb = spline([
        [948, 146, 100, 102], [1025, 138, 98, 98], [1110, 146, 114, 104], [1195, 158, 124, 108],
        [1270, 166, 116, 106], [1330, 168, 100, 96], [1368, 142, 82, 78], [1396, 86, 65, 62], [1416, 62, 56, 54],
    ], y)
    a = sin(t)
    c = cos(t)
    x = 5.0 + (w * ease_x) * a
    z = np.where(c > 0, rf, rb) * ease_z * sp(c, 0.80)
    return xyz(x, y, z)


def simulate_silk_blouse():
    t, u = np.meshgrid(np.linspace(0, 2 * pi, 145), np.linspace(0, 1, 132))
    y0 = 955.0 + 2.0 * np.abs(sin(t)) ** 2
    front_dip = 42.0 * (np.maximum(0.0, cos(t)) ** 1.5)
    y1 = 1412.0 - front_dip - 6.0 * np.abs(sin(t)) ** 2.0 + 3.0 * np.maximum(0.0, -cos(t))
    y = y0 + u * (y1 - y0)

    V_bl = blouse_surface(t, y, ease_x=1.02, ease_z=1.02)
    V_body = blouse_surface(t, y, ease_x=0.92, ease_z=0.92)

    inv_mass = np.ones((132, 145), dtype=np.float32)
    inv_mass[-5:, :] = 0.0
    inv_mass[:4, :] = 0.0  # Tucked cleanly inside high-waist trouser waistband!
    sh_pin = smooth((y - 1352.0) / 20.0) * smooth((np.abs(sin(t)) - 0.45) / 0.22)
    inv_mass = np.where(sh_pin > 0.65, 0.0, inv_mass)

    aw = np.zeros((132, 145), dtype=np.float32)
    aw = np.maximum(aw, 0.16 * smooth((y - 1330.0) / 28.0))

    clearance = np.full((132, 145), 2.2, dtype=np.float32)
    V_solved = solve_panel_warp(
        'silk_blouse', V_bl, V_body, inv_mass, clearance, aw,
        wrap_x=True,
        stretch_c=3.2e-7, shear_c=1.2e-5, bend_c=9.0e-5,  # fluid lustrous ivory silk drape!
        gravity_scale=1.0, n_steps=95, substeps=6, iters=10, friction=0.38,
        extra_rest_y=1.020, extra_rest_x=1.006, lra_slack=1.024, y_floor_mm=948.0, seed=701,
    )
    return V_solved, t, y


def blazer_surface(t, y, ease_x=1.0, ease_z=1.0):
    """Structured slim-tailored women's deep navy blazer (nipped waist at y=1040, sculpted hip flare down to y=832)."""
    w, rf, rb = spline([
        [830, 184, 134, 138], [895, 178, 132, 136], [965, 164, 122, 124], [1045, 152, 114, 114],
        [1135, 166, 132, 118], [1220, 178, 136, 120], [1295, 186, 126, 116], [1352, 186, 110, 106],
        [1385, 158, 90, 86], [1406, 98, 72, 68], [1422, 70, 62, 60],
    ], y)
    a = sin(t)
    c = cos(t)
    x = 5.0 + (w * ease_x) * a
    z = np.where(c > 0, rf, rb) * ease_z * sp(c, 0.78)
    return xyz(x, y, z)


def simulate_navy_blazer():
    # Open tailored blazer front: narrower at waist (~0.24 rad), opening gracefully into a V up to chest & slightly flaring at hem!
    u_g = np.linspace(0., 1., 168)
    s_g = np.linspace(0., 1., 169)
    ss, uu = np.meshgrid(s_g, u_g)
    # Front opening half-angle varies with height u: wider at chest & hem, closer near waist (u ~ 0.40)!
    open_t = 0.24 + 0.16 * smooth((uu - 0.36) / 0.50) + 0.14 * smooth((0.36 - uu) / 0.36)
    t = open_t + ss * (2. * pi - 2. * open_t)
    y0 = 834.0 + 18.0 * smooth((0.35 - np.minimum(t - open_t, (2 * pi - open_t) - t)) / 0.35)  # classic curved blazer front hem!
    y1 = 1418.0 - 16.0 * (np.maximum(0.0, cos(t)) ** 1.4) - 6.0 * np.abs(sin(t)) ** 2.0 + 4.0 * np.maximum(0.0, -cos(t))
    y = y0 + uu * (y1 - y0)

    V_blz = blazer_surface(t, y, ease_x=1.02, ease_z=1.02)
    V_body = blazer_surface(t, y, ease_x=0.91, ease_z=0.91)

    inv_mass = np.ones((168, 169), dtype=np.float32)
    inv_mass[-5:, :] = 0.0
    sh_pin = smooth((y - 1354.0) / 20.0) * smooth((np.abs(sin(t)) - 0.45) / 0.22)
    inv_mass = np.where(sh_pin > 0.65, 0.0, inv_mass)

    aw = np.zeros((168, 169), dtype=np.float32)
    aw = np.maximum(aw, 0.22 * smooth((y - 1326.0) / 30.0))
    # Structured canvas chest & front lapel-edge stiffening so tailored blazer hangs with crisp executive silhouette!
    edge_d = np.minimum(t - open_t, (2 * pi - open_t) - t)
    aw = np.maximum(aw, 0.26 * smooth((0.12 - edge_d) / 0.12))
    aw = np.maximum(aw, 0.14 * smooth((1095.0 - np.abs(y - 1045.0)) / 100.0))  # gentle waist-dart hold

    clearance = np.full((168, 169), 3.4, dtype=np.float32)
    V_solved = solve_panel_warp(
        'navy_blazer', V_blz, V_body, inv_mass, clearance, aw,
        wrap_x=False,
        stretch_c=3.0e-7, shear_c=1.2e-5, bend_c=4.2e-4,  # crisp tailored worsted wool suiting with light interlining
        gravity_scale=1.02, n_steps=115, substeps=6, iters=10, friction=0.40,
        extra_rest_y=1.008, extra_rest_x=1.002, lra_slack=1.012, y_floor_mm=826.0, seed=709,
    )
    return V_solved, t, y


def simulate_blazer_sleeve(side):
    t, y = np.meshgrid(np.linspace(-pi, pi, 89), np.linspace(852.0, 1365.0, 142))
    # Tailored slim female blazer sleeve (1.652 m -> C = 216 mm at wrist, structured shoulder head!)
    w, d, C, z = spline([
        [850, 34.5, 39.5, 218, 10.0], [895, 38.5, 44.0, 216, 6.5], [955, 42.5, 48.5, 212, 2.0],
        [1020, 46.5, 53.0, 206, -3.5], [1085, 48.5, 56.0, 198, -7.0], [1155, 49.0, 56.5, 192, -6.0],
        [1225, 49.5, 57.0, 186, -3.5], [1290, 49.5, 56.0, 180, -1.5], [1335, 46.0, 50.0, 170, -0.5],
        [1352, 34.0, 38.0, 156, 0.0], [1360, 18.0, 20.0, 142, 0.0], [1365, 5.0, 6.0, 128, 0.0],
    ], y)
    V_slv = xyz(5.0 + side * C + w * sin(t), y, z + d * cos(t))
    V_slv[:, -1] = V_slv[:, 0]

    arm_scale = 0.85 + 0.08 * smooth((y - 1210.0) / 100.0)
    elbow_z = -5.5 * bell(y - 1075.0, 60.0) + 3.5 * bell(y - 940.0, 50.0)
    V_arm = xyz(5.0 + side * C + (w * arm_scale) * sin(t), y, z + elbow_z + (d * arm_scale) * cos(t))
    V_arm[:, -1] = V_arm[:, 0]

    inv_mass = np.ones((142, 89), dtype=np.float32)
    inv_mass[-10:, :] = 0.0
    inv_mass[:3, :] = 0.0

    aw = np.zeros((142, 89), dtype=np.float32)
    aw = np.maximum(aw, 0.26 * smooth((y - 1300.0) / 45.0))

    clearance = np.full((142, 89), 2.4, dtype=np.float32)
    V_solved = solve_panel_warp(
        f'sleeve_{"L" if side > 0 else "R"}', V_slv, V_arm, inv_mass, clearance, aw,
        wrap_x=True,
        stretch_c=3.2e-7, shear_c=1.3e-5, bend_c=3.6e-4,
        gravity_scale=1.04, n_steps=115, substeps=6, iters=10, friction=0.42,
        extra_rest_y=1.016, extra_rest_x=0.998, lra_slack=1.020, y_floor_mm=846.0,
        seed=717 if side > 0 else 723,
    )
    return V_solved


def simulate_cigarette_leg(side):
    s = side
    t, y = np.meshgrid(np.linspace(-pi / 2, pi * 1.5, 117), np.linspace(92.0, 998.0, 195))
    # Deep navy high-waist slim-straight cigarette dress trousers (#1F2D42) with crisp pressed front crease
    outer, inner, depth, center_z = spline([
        [90, 134, 42, 52, 10], [150, 136, 40, 53, 3], [240, 140, 36, 56, -2],
        [355, 144, 32, 60, -2], [475, 149, 28, 64, 3], [565, 156, 22, 69, 6],
        [660, 165, 15, 76, 4], [748, 174, 8, 84, 0], [820, 178, 2, 92, -4],
        [885, 178, 0, 96, -5], [945, 166, 0, 92, -4], [1000, 148, 0, 86, -2],
    ], y)
    sn = sin(t)
    cs = cos(t)
    whole = smooth((y - 800.0) / 80.0)
    rad = (outer - inner) * 0.5

    def make_leg(ease_x=1.0, ease_z=1.0, crease=False):
        x = 5.0 + s * ((outer + inner) * 0.5 + (rad * ease_x) * sn)
        z = center_z + (depth * ease_z) * sp(cs, 0.88)
        if crease:
            cr = smooth((780.0 - y) / 140.0) * smooth((y - 96.0) / 40.0)
            z += 4.6 * cr * np.exp(-(sn / 0.14) ** 2) * np.sign(cs) * np.abs(cs) ** 1.4
        xpos = np.clip((x - 5.0) / outer, -1.0, 1.0)
        rear = np.maximum(0.0, -cs)
        hp = (108.0 + 5.0 * bell(y - 880.0, 34.0)) * np.sqrt(np.clip(1.0 - xpos ** 2, 0.0, 1.0)) ** 0.85
        hp -= 3.0 * bell(xpos, 0.048)
        hp += rear * 8.0 * bell(np.abs(xpos) - 0.38, 0.32)
        zhip = -5.0 + hp * ease_z * sp(cs, 0.065)
        u = smooth((sn + 0.997) / 0.13)
        zhip = -5.0 + (zhip + 5.0) * (0.79 + 0.21 * u)
        z = z * (1.0 - whole) + whole * zhip
        return xyz(x, y, z)

    V_leg = make_leg(ease_x=1.014, ease_z=1.018, crease=True)
    V_leg[:, -1] = V_leg[:, 0]

    leg_scale = 0.82 - 0.05 * bell(y - 485.0, 70.0) - 0.18 * smooth((395.0 - y) / 210.0)
    V_body = make_leg(ease_x=leg_scale, ease_z=leg_scale, crease=False)
    ky = 492.0 if side > 0 else 484.0
    V_body[..., 2] += 6.5 * bell(y - ky, 36.0) * np.maximum(0.0, cs)
    V_body[..., 2] += 4.5 * bell(y - (ky - 8.0), 34.0) * np.maximum(0.0, -cs)
    V_body[:, -1] = V_body[:, 0]

    inv_mass = np.ones((195, 117), dtype=np.float32)
    inv_mass[-10:, :] = 0.0
    crotch_pin = smooth((y - 790.0) / 28.0) * smooth((-sn - 0.82) / 0.16)
    inv_mass = np.where(crotch_pin > 0.65, 0.0, inv_mass)

    aw = np.zeros((195, 117), dtype=np.float32)
    aw = np.maximum(aw, 0.24 * smooth((y - 865.0) / 60.0))
    inner_edge = smooth((-sn - 0.86) / 0.13) * smooth((810.0 - y) / 60.0)
    aw = np.maximum(aw, 0.06 * inner_edge)

    clearance = np.full((195, 117), 2.5, dtype=np.float32)
    V_solved = solve_panel_warp(
        f'slacks_{"R" if side > 0 else "L"}', V_leg, V_body, inv_mass, clearance, aw,
        wrap_x=True,
        stretch_c=2.8e-7, shear_c=1.2e-5, bend_c=1.5e-4,
        gravity_scale=1.06, n_steps=115, substeps=6, iters=10, friction=0.42,
        extra_rest_y=1.008, extra_rest_x=1.000, lra_slack=1.012, y_floor_mm=89.0,
        seed=731 if side > 0 else 739,
    )
    return V_solved


def main():
    wp.init()
    t_all = time.time()
    blouse_V, blouse_t, blouse_y = simulate_silk_blouse()
    blazer_V, blazer_t, blazer_y = simulate_navy_blazer()
    sleeve_L = simulate_blazer_sleeve(1)
    sleeve_R = simulate_blazer_sleeve(-1)
    pant_L = simulate_cigarette_leg(-1)
    pant_R = simulate_cigarette_leg(1)

    out_path = WORK / 'cloth_sim_result.npz'
    np.savez_compressed(
        out_path,
        blouse_V=blouse_V.astype('f4'),
        blouse_t=blouse_t.astype('f4'),
        blouse_y=blouse_y.astype('f4'),
        blazer_V=blazer_V.astype('f4'),
        blazer_t=blazer_t.astype('f4'),
        blazer_y=blazer_y.astype('f4'),
        sleeve_L=sleeve_L.astype('f4'),
        sleeve_R=sleeve_R.astype('f4'),
        pant_L=pant_L.astype('f4'),
        pant_R=pant_R.astype('f4'),
    )
    print(f'T01_ALL_CLOTH_SIM_DONE in {time.time() - t_all:.2f}s -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
