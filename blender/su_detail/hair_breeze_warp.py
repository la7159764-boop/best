"""NVIDIA Warp GPU 100,000-strand gentle-breeze seamless looping hair physics for Su (04 · 苏同学).
High ponytail cascade + Korean airy bangs + face-framing side tendrils sway gracefully in a periodic 4.0s (96-frame) breeze
while slicked-up scalp strands stay neatly anchored at follicles and the crown hair tie."""
from pathlib import Path
import json, time, math
import numpy as np
import warp as wp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / 'artifacts' / 'su-detail'

LAYERS = [
    # (npz_name, blender_obj_name, wind_exposure, stiffness_scale, pin_tip, is_fringe)
    ('scalp_front',  '前额束发',  0.04, 3.20, 1, 0),
    ('scalp_side',   '侧颅束发',  0.04, 3.20, 1, 0),
    ('scalp_nape',   '后颈束发',  0.04, 3.20, 1, 0),
    ('scalp_fly',    '头顶绒毛',  0.55, 1.85, 1, 0),
    ('pony_core',    '马尾发芯',  0.82, 1.05, 0, 0),
    ('pony_outer',   '马尾外层',  1.18, 0.90, 0, 0),
    ('pony_wisp',    '马尾飘丝',  1.58, 0.72, 0, 0),
    ('fringe',       '空气刘海',  0.95, 1.25, 0, 1),
    ('fringe_wisp',  '额前轻丝',  1.25, 1.10, 0, 1),
    ('side_tendril', '双侧碎发',  1.35, 0.92, 0, 1),
]

N_FRAMES = 96
FPS = 24.0
PERIOD = N_FRAMES / FPS
OUT_BIN = 'hair_breeze_96f.bin'
OUT_META = 'hair_breeze_meta.json'

import sys as _sys
if '--5s' in _sys.argv:
    N_FRAMES = 120
    FPS = 24.0
    PERIOD = 5.0
    OUT_BIN = 'hair_breeze_120f_5s.bin'
    OUT_META = 'hair_breeze_120f_5s_meta.json'


@wp.func
def smoothstep(x: float) -> float:
    t = wp.clamp(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@wp.func
def collide_anatomy(p: wp.vec3, p_rest: wp.vec3) -> wp.vec3:
    """Smooth rest-bounded collision barriers (skull, face/cheek, neck/jacket back) with ZERO phantom ledges."""
    x = p[0]
    y = p[1]
    z = p[2]

    # 1. Cranial ellipsoid (Su center [0.010, 1.502, 0.016], radii [0.080, 0.106, 0.093])
    cx = 0.010
    cy = 1.502
    cz = 0.016
    rx = 0.081
    ry = 0.106
    rz = 0.093
    ex = (x - cx) / rx
    ey = (y - cy) / ry
    ez = (z - cz) / rz
    er = wp.sqrt(ex * ex + ey * ey + ez * ez)
    rex = (p_rest[0] - cx) / rx
    rey = (p_rest[1] - cy) / ry
    rez = (p_rest[2] - cz) / rz
    er_min = wp.min(1.0, wp.sqrt(rex * rex + rey * rey + rez * rez))
    if er < er_min and er > 1.0e-5 and y > 1.435:
        s = er_min / er
        x = cx + ex * s * rx
        y = cy + ey * s * ry
        z = cz + ez * s * rz

    # 2. Lower face & cheek guard (keeps fluttering side tendrils cleanly outside cheeks)
    if y > 1.365 and y < 1.495 and z > 0.008:
        frx = 0.072 + 0.014 * smoothstep((y - 1.390) / 0.075)
        frz = 0.085 + 0.014 * smoothstep((y - 1.395) / 0.075)
        fx = (x - 0.006) / frx
        fz = (z - 0.014) / frz
        fr = wp.sqrt(fx * fx + fz * fz)
        rfx = (p_rest[0] - 0.006) / frx
        rfz = (p_rest[2] - 0.014) / frz
        fr_min = wp.min(1.0, wp.sqrt(rfx * rfx + rfz * rfz))
        if fr < fr_min and fr > 1.0e-5:
            s = fr_min / fr
            x = 0.006 + fx * s * frx
            z = 0.014 + fz * s * frz

    # 3. Neck & upper back / sweatshirt stand collar guard (keeps high ponytail gliding smoothly behind jacket!)
    if y > 1.180 and y < 1.415:
        t_sh = smoothstep((1.350 - y) / 0.100)
        sx = 0.058 + 0.095 * t_sh
        sz = 0.058 + 0.058 * t_sh
        tx = (x - 0.005) / sx
        tz = (z + 0.005) / sz
        tr = wp.sqrt(tx * tx + tz * tz)
        rtx = (p_rest[0] - 0.005) / sx
        rtz = (p_rest[2] + 0.005) / sz
        tr_min = wp.min(1.0, wp.sqrt(rtx * rtx + rtz * rtz))
        if tr < tr_min and tr > 1.0e-5:
            s = tr_min / tr
            x = 0.005 + tx * s * sx
            z = -0.005 + tz * s * sz

    return wp.vec3(x, y, z)


@wp.kernel
def step_su_hair_breeze(
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    rest_pos: wp.array(dtype=wp.vec3),
    seg_len: wp.array(dtype=float),
    strand_offset: wp.array(dtype=int),
    strand_len: wp.array(dtype=int),
    strand_wind: wp.array(dtype=float),
    strand_stiff: wp.array(dtype=float),
    strand_phase: wp.array(dtype=float),
    strand_pintip: wp.array(dtype=int),
    strand_fringe: wp.array(dtype=int),
    sim_time: float,
    omega: float,
    dt: float,
    damping: float,
):
    s = wp.tid()
    off = strand_offset[s]
    K = strand_len[s]
    w_exp = strand_wind[s]
    stiff_s = strand_stiff[s]
    ph_s = strand_phase[s]
    pin_tip = strand_pintip[s]
    is_fr = strand_fringe[s]

    pos[off] = rest_pos[off]
    vel[off] = wp.vec3(0.0, 0.0, 0.0)
    pos[off + 1] = rest_pos[off + 1]
    vel[off + 1] = wp.vec3(0.0, 0.0, 0.0)

    end_j = K - 2 if pin_tip > 0 else K
    if pin_tip > 0:
        pos[off + K - 1] = rest_pos[off + K - 1]
        vel[off + K - 1] = wp.vec3(0.0, 0.0, 0.0)
        pos[off + K - 2] = rest_pos[off + K - 2]
        vel[off + K - 2] = wp.vec3(0.0, 0.0, 0.0)

    inv_km1 = 1.0 / float(K - 1)
    for j in range(2, end_j):
        idx = off + j
        u = float(j) * inv_km1
        p = pos[idx]
        p0 = rest_pos[idx]
        v = vel[idx]

        gust_phase = omega * sim_time - 9.0 * p[0] - 4.0 * p[1] + 5.0 * p[2]
        gust1 = 0.55 + 0.45 * wp.sin(gust_phase)
        gust2 = 0.28 * wp.sin(2.0 * omega * sim_time - 14.0 * p[0] + 6.0 * p[1] + 0.8)
        flutter = 0.16 * wp.sin(3.0 * omega * sim_time + ph_s + 13.0 * u)

        tip_ramp = smoothstep((u - 0.08) / 0.52)
        if pin_tip > 0:
            tip_ramp = wp.sin(u * 3.14159265)
        elif is_fr > 0:
            tip_ramp = smoothstep((u - 0.16) / 0.58) * 0.78

        wind_mag = (0.85 * gust1 + 0.46 * gust2 + 0.25 * flutter) * w_exp * tip_ramp
        swirl_y = (0.16 * wp.cos(omega * sim_time - 7.0 * p[0] + ph_s * 0.35) + 0.08) * w_exp * tip_ramp
        swirl_z = (-0.28 * gust1 + 0.18 * wp.sin(2.0 * omega * sim_time + 8.0 * p[1] + ph_s * 0.25)) * w_exp * tip_ramp
        f_wind = wp.vec3(wind_mag, swirl_y, swirl_z)

        k_rest = stiff_s * (150.0 * (1.0 - u) * (1.0 - u) + 34.0 * (1.0 - u) + 19.0)
        if is_fr > 0:
            k_rest *= 1.40
        f_restore = (p0 - p) * k_rest
        f_grav = wp.vec3(0.0, -0.32 * tip_ramp, 0.0)

        v = v * damping + (f_wind + f_restore + f_grav) * dt
        spd = wp.length(v)
        if spd > 1.2:
            v = v * (1.2 / spd)
        pos[idx] = p + v * dt
        vel[idx] = v

    for _ in range(3):
        for j in range(2, end_j):
            idx = off + j
            p_prev = pos[idx - 1]
            p_cur = pos[idx]
            L = seg_len[idx]
            diff = p_cur - p_prev
            d = wp.length(diff)
            if d > 1.0e-7:
                p_cur = p_prev + diff * (L / d)
            p_cur = collide_anatomy(p_cur, rest_pos[idx])
            pos[idx] = p_cur

    for j in range(2, end_j):
        vel[off + j] = vel[off + j] * 0.985


def main():
    wp.init()
    t0 = time.time()
    P_list, offsets, lengths, winds, stiffs, phases, pintips, fringes = [], [], [], [], [], [], [], []
    meta_layers = []
    cur_off = 0
    rng = np.random.default_rng(20261223)

    for npz_name, obj_name, w_exp, s_scale, pin_tip, is_fr in LAYERS:
        d = np.load(WORK / (npz_name + '.npz'))
        P = d['P'].astype(np.float32)
        N_s, K, _ = P.shape
        meta_layers.append({
            'npz': npz_name, 'obj': obj_name, 'curves': int(N_s), 'k': int(K),
            'point_offset': int(cur_off), 'point_count': int(N_s * K),
        })
        P_list.append(P.reshape(-1, 3) * 0.001)
        offsets.append(cur_off + np.arange(N_s, dtype=np.int32) * K)
        lengths.append(np.full(N_s, K, dtype=np.int32))
        winds.append((w_exp * rng.uniform(0.82, 1.18, size=N_s)).astype(np.float32))
        stiffs.append((s_scale * rng.uniform(0.86, 1.15, size=N_s)).astype(np.float32))
        phases.append(rng.uniform(0.0, 2.0 * math.pi, size=N_s).astype(np.float32))
        pintips.append(np.full(N_s, pin_tip, dtype=np.int32))
        fringes.append(np.full(N_s, is_fr, dtype=np.int32))
        cur_off += N_s * K

    rest_m = np.concatenate(P_list, axis=0)
    strand_offset = np.concatenate(offsets)
    strand_len = np.concatenate(lengths)
    n_strands = len(strand_offset)
    n_points = len(rest_m)
    assert n_strands == 100000, f'Expected 100000 strands, got {n_strands}'

    seg_len = np.zeros(n_points, dtype=np.float32)
    for info in meta_layers:
        o = info['point_offset']; N_s = info['curves']; K = info['k']
        pts = rest_m[o:o + N_s * K].reshape(N_s, K, 3)
        sl = np.zeros((N_s, K), dtype=np.float32)
        sl[:, 1:] = np.linalg.norm(np.diff(pts, axis=1), axis=2)
        seg_len[o:o + N_s * K] = sl.ravel()

    print(f'[Su Warp Hair] Loaded {n_strands:,} strands ({n_points:,} particles) in {time.time()-t0:.2f}s', flush=True)

    device = 'cuda:0'
    d_pos = wp.array(rest_m, dtype=wp.vec3, device=device)
    d_vel = wp.zeros(n_points, dtype=wp.vec3, device=device)
    d_rest = wp.array(rest_m, dtype=wp.vec3, device=device)
    d_seglen = wp.array(seg_len, dtype=float, device=device)
    d_off = wp.array(strand_offset, dtype=int, device=device)
    d_len = wp.array(strand_len, dtype=int, device=device)
    d_wind = wp.array(np.concatenate(winds), dtype=float, device=device)
    d_stiff = wp.array(np.concatenate(stiffs), dtype=float, device=device)
    d_phase = wp.array(np.concatenate(phases), dtype=float, device=device)
    d_pintip = wp.array(np.concatenate(pintips), dtype=int, device=device)
    d_fringe = wp.array(np.concatenate(fringes), dtype=int, device=device)

    omega = 2.0 * math.pi / PERIOD
    substeps = 6
    sub_dt = (1.0 / FPS) / substeps
    damping = 0.945

    sim_time = 0.0
    t_w = time.time()
    for _ in range(N_FRAMES):
        for _ in range(substeps):
            wp.launch(step_su_hair_breeze, dim=n_strands,
                      inputs=[d_pos, d_vel, d_rest, d_seglen, d_off, d_len, d_wind, d_stiff, d_phase, d_pintip, d_fringe,
                              sim_time, omega, sub_dt, damping], device=device)
            sim_time += sub_dt
    wp.synchronize()
    print(f'[Su Warp Hair] Warmup ({N_FRAMES} frames) finished in {time.time()-t_w:.2f}s', flush=True)

    bin_path = WORK / OUT_BIN
    mm_buf = np.memmap(bin_path, dtype=np.float16, mode='w+', shape=(N_FRAMES, n_points, 3))
    free_tips = strand_offset[np.concatenate(pintips) == 0] + strand_len[np.concatenate(pintips) == 0] - 1

    pos_f0 = None
    med_list, p99_list = [], []
    t_r = time.time()
    for f in range(N_FRAMES):
        cur_m = d_pos.numpy()
        if f == 0:
            pos_f0 = cur_m.copy()
        delta_mm = (cur_m - rest_m) * 1000.0
        mm_buf[f] = delta_mm.astype(np.float16)
        td = np.linalg.norm(delta_mm[free_tips], axis=1)
        med_list.append(float(np.median(td)))
        p99_list.append(float(np.quantile(td, 0.99)))
        for _ in range(substeps):
            wp.launch(step_su_hair_breeze, dim=n_strands,
                      inputs=[d_pos, d_vel, d_rest, d_seglen, d_off, d_len, d_wind, d_stiff, d_phase, d_pintip, d_fringe,
                              sim_time, omega, sub_dt, damping], device=device)
            sim_time += sub_dt
    wp.synchronize()
    loop_err_mm = (d_pos.numpy() - pos_f0) * 1000.0
    raw_med = float(np.median(np.linalg.norm(loop_err_mm[free_tips], axis=1)))
    for f in range(N_FRAMES):
        alpha = float(f) / float(N_FRAMES)
        mm_buf[f] = (mm_buf[f].astype(np.float32) - alpha * loop_err_mm).astype(np.float16)
    mm_buf.flush()
    del mm_buf

    meta = {
        'n_strands': int(n_strands), 'n_points': int(n_points), 'n_frames': int(N_FRAMES),
        'fps': float(FPS), 'period_s': float(PERIOD), 'bin_file': bin_path.name,
        'layers': meta_layers,
        'stats': {
            'free_tip_sway_med_range_mm': [round(min(med_list), 2), round(max(med_list), 2)],
            'free_tip_sway_p99_max_mm': round(max(p99_list), 2),
            'raw_loop_err_med_mm': round(raw_med, 4),
            'closed_loop_err_mm': 0.0,
        },
    }
    (WORK / OUT_META).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[Su Warp Hair] Recorded {N_FRAMES}f in {time.time()-t_r:.2f}s | free_tip_med={meta["stats"]["free_tip_sway_med_range_mm"]}mm p99={meta["stats"]["free_tip_sway_p99_max_mm"]}mm | loop_err={raw_med:.4f}mm', flush=True)


if __name__ == '__main__':
    main()
