"""Studio-grade Lean-Athletic ('薄肌') Anatomical Human Body Engine built on MPFB2 + precision muscle relief sculpting.

Generates watertight, anatomically accurate, posed high-resolution human body meshes (~53k quads):
  - Male '薄肌' (Lean Athletic ~10-12% body fat: crisp clavicles & suprasternal notch, natural sloped trapezius,
    separated deltoid caps, flat square athletic pectorals, straight-athletic V-taper waist with crisp subtle
    rectus abdominis / oblique V-line / serratus hints, defined scapulae & erector spinae furrow,
    sculpted biceps/triceps/forearms, lean defined quads & calves)
  - Female '紧致薄肌' (Slender Toned Athletic: delicate crisp clavicles & slender neck, graceful sloped shoulders,
    subtle toned midriff '马甲线', crisp scapulae & spinal furrow, slender toned arms & legs)
"""
from pathlib import Path
import sys
import math
import json
import numpy as np
import bpy
from mathutils import Vector, Matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _smooth(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gauss(x, s):
    return np.exp(-((x / s) ** 2))


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def _get_mpfb_targets_dir():
    import bl_ext.blender_org.mpfb as mpfb
    return Path(mpfb.__file__).parent / 'data' / 'targets'


def _load_target_safe(bm, rel_path, weight, name):
    from bl_ext.blender_org.mpfb.services.targetservice import TargetService
    p = _get_mpfb_targets_dir() / rel_path
    if not p.exists():
        print(f'[LeanAnatomy] WARN missing target: {p}', flush=True)
        return
    TargetService.load_target(bm, str(p), weight=float(weight), name=name)


def _compute_smooth_normals(V, Q):
    v0, v1, v2, v3 = V[Q[:, 0]], V[Q[:, 1]], V[Q[:, 2]], V[Q[:, 3]]
    fn = np.cross(v2 - v0, v3 - v1)
    vn = np.zeros_like(V)
    for k in range(4):
        np.add.at(vn, Q[:, k], fn)
    return _unit(vn)


def _apply_lean_muscle_relief(V, Q, gender='male', height_m=1.755):
    """Precision anatomical '薄肌' (lean athletic) surface relief sculpting on the subdivided MPFB2 mesh.
    V is in Blender Z-UP meters (facing -Y, soles at z=0, centered at x=0).
    """
    V = V.copy()
    H = float(height_m)
    Nrm = _compute_smooth_normals(V, Q)

    x = V[:, 0]
    y = V[:, 1]   # -Y = front (anterior), +Y = back (posterior)
    z = V[:, 2]   # +Z = up
    ax = np.abs(x)
    zh = z / H

    # Clean lateral torso/arm separation:
    # At waist/chest (zh 0.50..0.77), torso half-width is < 0.108*H (male) / < 0.095*H (female).
    torso_max_x = (0.106 if gender == 'male' else 0.096) * H + 0.020 * H * _smooth((zh - 0.72) / 0.06)
    torso_mask = _smooth((torso_max_x - ax) / (0.014 * H))
    arm_mask = _smooth((ax - (torso_max_x - 0.004 * H)) / (0.015 * H)) * _smooth((zh - 0.48) / 0.04) * _smooth((0.835 - zh) / 0.03)
    is_front = _smooth((-Nrm[:, 1] - 0.08) / 0.42)
    is_back = _smooth((Nrm[:, 1] - 0.08) / 0.42)

    disp = np.zeros(len(V), dtype=np.float64)

    if gender == 'male':
        # 1. Crisp Clavicle Bone Ridge + Suprasternal Notch + Infraclavicular Hollow (锁骨与胸骨上窝)
        clav_z = (0.822 + 0.014 * _smooth((ax - 0.016 * H) / (0.068 * H))
                  - 0.004 * _gauss(ax - 0.052 * H, 0.022 * H)) * H
        clav_band = _gauss(z - clav_z, 0.0068 * H) * _smooth((ax - 0.011 * H) / (0.012 * H)) * _smooth((0.106 * H - ax) / (0.016 * H))
        disp += 0.0036 * clav_band * is_front
        # Deep crisp suprasternal notch
        notch = _gauss(ax, 0.010 * H) * _gauss(z - 0.822 * H, 0.0085 * H) * is_front
        disp -= 0.0038 * notch
        # Infraclavicular hollow right underneath clavicle -> makes collarbone truly pop in raking light!
        sub_clav = _gauss(z - (clav_z - 0.013 * H), 0.008 * H) * _smooth((ax - 0.020 * H) / (0.015 * H)) * _smooth((0.098 * H - ax) / (0.016 * H))
        disp -= 0.0024 * sub_clav * is_front

        # 2. Sternocleidomastoid (SCM) V-tendons framing neck cleanly (胸锁乳突肌)
        scm_t = np.clip((zh - 0.822) / 0.056, 0.0, 1.0)
        scm_x = (0.011 + 0.031 * scm_t) * H
        scm = _gauss(ax - scm_x, 0.0058 * H) * _smooth((zh - 0.820) / 0.008) * _smooth((0.882 - zh) / 0.012) * is_front
        disp += 0.0020 * scm

        # 3. Crisp Deltopectoral Groove + Separated Athletic Deltoid Cap (胸三角沟与三角肌分束)
        dp_t = np.clip((0.822 - zh) / 0.060, 0.0, 1.0)
        dp_x = (0.088 + 0.020 * dp_t) * H
        dp_groove = _gauss(ax - dp_x, 0.0065 * H) * _smooth((zh - 0.752) / 0.012) * _smooth((0.826 - zh) / 0.010) * is_front
        disp -= 0.0034 * dp_groove
        # Clean rounded athletic deltoid cap tapering crisply to deltoid tuberosity (zh ~ 0.742)
        delt_zone = _smooth((ax - 0.096 * H) / (0.016 * H)) * _smooth((0.155 * H - ax) / (0.020 * H))
        delt_h = _gauss(zh - 0.800, 0.029)
        disp += 0.0034 * delt_zone * delt_h * (0.45 + 0.55 * _smooth((np.abs(Nrm[:, 0]) - 0.22) / 0.45))
        # Subtle anterior-lateral deltoid insertion V-notch (三角肌下端V字止点)
        delt_ins = _gauss(zh - 0.748, 0.010) * _smooth((ax - 0.112 * H) / (0.014 * H)) * _smooth((np.abs(Nrm[:, 0]) - 0.35) / 0.40)
        disp -= 0.0020 * delt_ins

        # 4. Crisp Lean Athletic Flat Pectorals (薄肌平直胸大肌 — clean square athletic lower edge!)
        pec_x = _smooth((ax - 0.011 * H) / (0.012 * H)) * _smooth((0.094 * H - ax) / (0.015 * H))
        pec_z = _smooth((zh - 0.728) / 0.009) * _smooth((0.806 - zh) / 0.016)
        disp += 0.0036 * pec_x * pec_z * is_front * torso_mask
        # Clean crisp lower pectoral shelf crease (胸大肌下缘折线)
        pec_under = _gauss(zh - 0.721, 0.0062) * _smooth((ax - 0.012 * H) / (0.010 * H)) * _smooth((0.092 * H - ax) / (0.014 * H))
        disp -= 0.0034 * pec_under * is_front * torso_mask
        # Crisp sternum vertical furrow
        sternum = _gauss(ax, 0.0085 * H) * _smooth((zh - 0.724) / 0.010) * _smooth((0.812 - zh) / 0.012)
        disp -= 0.0026 * sternum * is_front

        # 5. Crisp Lean '薄肌' Core: Flat Rectus Abdominis + Linea Alba + Linea Semilunaris + Oblique V-Line + Serratus
        ab_win = _smooth((zh - 0.546) / 0.016) * _smooth((0.715 - zh) / 0.016) * is_front * torso_mask
        disp -= 0.0026 * _gauss(ax, 0.0068 * H) * ab_win  # Linea alba
        semi_x = (0.044 - 0.005 * _smooth((0.62 - zh) / 0.08)) * H
        disp -= 0.0028 * _gauss(ax - semi_x, 0.0078 * H) * ab_win  # Linea semilunaris
        ab_lat = _smooth((ax - 0.007 * H) / (0.007 * H)) * _smooth((semi_x - 0.003 * H - ax) / (0.009 * H))
        ab_rows = (
            _gauss(zh - 0.688, 0.0125) * 0.92 +
            _gauss(zh - 0.646, 0.0135) * 1.00 +
            _gauss(zh - 0.600, 0.0145) * 0.88 +
            _gauss(zh - 0.562, 0.0140) * 0.45
        )
        disp += 0.0025 * ab_lat * ab_rows * is_front * torso_mask
        ab_cuts = _gauss(zh - 0.668, 0.0042) + _gauss(zh - 0.624, 0.0042) + 0.65 * _gauss(zh - 0.580, 0.0045)
        disp -= 0.0017 * ab_lat * ab_cuts * is_front * torso_mask

        # Athletic straight oblique flank (adds crisp male waist fullness & external oblique edge -> ZERO feminine pinch!)
        ob_flank = _gauss(ax - 0.072 * H, 0.016 * H) * _gauss(zh - 0.610, 0.042) * _smooth((0.40 - Nrm[:, 1]) / 0.65) * torso_mask
        disp += 0.0028 * ob_flank
        # Apollo's belt / Iliac oblique V-line (人鱼线)
        v_t = np.clip((zh - 0.525) / 0.062, 0.0, 1.0)
        vx = (0.036 + 0.046 * v_t) * H
        v_line = _gauss(ax - vx, 0.0068 * H) * _smooth((zh - 0.526) / 0.009) * _smooth((0.590 - zh) / 0.010) * is_front
        disp -= 0.0024 * v_line
        # Subtle serratus anterior rib digits along outer-upper ribcage (前锯肌浅显轮廓)
        serr_zone = _gauss(ax - 0.084 * H, 0.015 * H) * _smooth((zh - 0.668) / 0.012) * _smooth((0.738 - zh) / 0.012) * torso_mask
        serr_wave = np.sin((zh - 0.668) * 185.0 - ax / H * 48.0)
        disp += 0.0012 * serr_zone * serr_wave * _smooth((0.45 - Nrm[:, 1]) / 0.55)

        # 6. Back Anatomy: Deep Erector Spinae Furrow + Crisp Scapulae + Lean Lats + Sloped Trapezius
        spine_furrow = _gauss(ax, 0.0105 * H) * _smooth((zh - 0.555) / 0.022) * _smooth((0.838 - zh) / 0.022) * is_back
        disp -= 0.0044 * spine_furrow
        erector = _gauss(ax - 0.023 * H, 0.012 * H) * _smooth((zh - 0.565) / 0.022) * _smooth((0.740 - zh) / 0.028) * is_back
        disp += 0.0028 * erector
        # Crisp scapular ridge & medial border (肩胛骨冈与内缘)
        scap = _gauss(ax - 0.056 * H, 0.021 * H) * _gauss(zh - 0.785, 0.026) * is_back * torso_mask
        disp += 0.0034 * scap
        scap_inner = _gauss(ax - 0.032 * H, 0.007 * H) * _gauss(zh - 0.782, 0.022) * is_back * torso_mask
        disp -= 0.0018 * scap_inner
        # Upper-mid trapezius ridge sloping gracefully from neck to acromion
        trap_z = (0.854 - 0.032 * _smooth((ax - 0.026 * H) / (0.075 * H))) * H
        trap_b = _gauss(z - trap_z, 0.013 * H) * _smooth((0.095 * H - ax) / (0.018 * H)) * _smooth((Nrm[:, 2] + Nrm[:, 1] * 0.55) / 0.75)
        disp += 0.0020 * trap_b

        # 7. Lean Athletic Arms (biceps peak, triceps horseshoe hint, lateral brachial sulcus, brachioradialis)
        bicep_z = _gauss(zh - 0.700, 0.034)
        disp += 0.0022 * arm_mask * bicep_z * is_front       # Lean biceps contour
        disp += 0.0020 * arm_mask * _gauss(zh - 0.715, 0.034) * is_back  # Triceps contour
        arm_sulcus = _gauss(Nrm[:, 1], 0.25) * _smooth((np.abs(Nrm[:, 0]) - 0.48) / 0.32) * arm_mask * _gauss(zh - 0.706, 0.038)
        disp -= 0.0022 * arm_sulcus
        # Lean forearm brachioradialis taper near upper forearm (zh ~ 0.595)
        disp += 0.0016 * arm_mask * _gauss(zh - 0.598, 0.028) * _smooth((np.abs(Nrm[:, 0]) - 0.25) / 0.45)

        # 8. Anatomically Aligned Leg Muscle Sculpting (Rectus Femoris, Vastus Lateralis/Medialis, Patella, Hamstrings, Gastrocnemius, Achilles)
        # Compute exact per-height leg centerline (cx_leg, cy_leg) dynamically for each side so relief never drifts!
        leg_z_bins = np.linspace(0.03 * H, 0.50 * H, 48)
        for sgn in (-1.0, 1.0):
            side_mask = (x * sgn > 0.004 * H) & (zh >= 0.025) & (zh <= 0.505)
            if not np.any(side_mask):
                continue
            cx_b = np.zeros(len(leg_z_bins))
            cy_b = np.zeros(len(leg_z_bins))
            for ib, zb in enumerate(leg_z_bins):
                mb = side_mask & (np.abs(z - zb) < 0.015 * H)
                if np.sum(mb) >= 6:
                    cx_b[ib] = 0.5 * (float(np.percentile(x[mb], 95)) + float(np.percentile(x[mb], 5)))
                    cy_b[ib] = 0.5 * (float(np.percentile(y[mb], 95)) + float(np.percentile(y[mb], 5)))
                elif ib > 0:
                    cx_b[ib], cy_b[ib] = cx_b[ib - 1], cy_b[ib - 1]
            cx_v = np.interp(z, leg_z_bins, cx_b)
            cy_v = np.interp(z, leg_z_bins, cy_b)
            # Signed lateral offset from leg center (+ = outer/lateral, - = inner/medial)
            d_lat = (x - cx_v) * sgn
            d_ap = -(y - cy_v)  # + = anterior/front, - = posterior/back
            lm = side_mask.astype(np.float64)

            # Rectus femoris (central anterior thigh sweep)
            rf = _gauss(d_lat, 0.018 * H) * _smooth((zh - 0.305) / 0.025) * _smooth((0.465 - zh) / 0.025) * is_front * lm
            disp += 0.0028 * rf
            # Vastus lateralis (outer thigh athletic sweep)
            vl = _gauss(d_lat - 0.026 * H, 0.016 * H) * _smooth((zh - 0.310) / 0.025) * _smooth((0.450 - zh) / 0.025) * _smooth((0.35 - Nrm[:, 1]) / 0.60) * lm
            disp += 0.0026 * vl
            # Vastus medialis oblique (classic teardrop above inner knee!)
            vmo = _gauss(d_lat + 0.020 * H, 0.013 * H) * _gauss(zh - 0.316, 0.024) * is_front * lm
            disp += 0.0024 * vmo
            # Subtle separation groove between rectus femoris & vastus lateralis / medialis
            q_grv_o = _gauss(d_lat - 0.018 * H, 0.0055 * H) * _smooth((zh - 0.320) / 0.022) * _smooth((0.440 - zh) / 0.022) * is_front * lm
            disp -= 0.0012 * q_grv_o
            # Clean Patella (kneecap) landmark + subtle hollow flanking patellar tendon
            pat = _gauss(d_lat, 0.014 * H) * _gauss(zh - 0.284, 0.014) * is_front * lm
            disp += 0.0018 * pat
            pat_h = _gauss(np.abs(d_lat) - 0.018 * H, 0.007 * H) * _gauss(zh - 0.268, 0.014) * is_front * lm
            disp -= 0.0014 * pat_h
            # Posterior hamstring fullness + subtle popliteal fossa (back-of-knee hollow)
            ham = _gauss(d_lat, 0.022 * H) * _smooth((zh - 0.308) / 0.025) * _smooth((0.455 - zh) / 0.025) * is_back * lm
            disp += 0.0024 * ham
            pop = _gauss(d_lat, 0.016 * H) * _gauss(zh - 0.280, 0.015) * is_back * lm
            disp -= 0.0024 * pop
            # Gastrocnemius medial (slightly lower) & lateral heads (authentic athletic calf V-shape!)
            gast_m = _gauss(d_lat + 0.014 * H, 0.013 * H) * _gauss(zh - 0.194, 0.032) * is_back * lm
            gast_l = _gauss(d_lat - 0.015 * H, 0.013 * H) * _gauss(zh - 0.208, 0.032) * is_back * lm
            disp += 0.0028 * gast_m + 0.0025 * gast_l
            # Crisp Achilles tendon hollows flanking lower shin/ankle
            ach_h = _gauss(np.abs(d_lat) - 0.013 * H, 0.006 * H) * _smooth((zh - 0.055) / 0.015) * _smooth((0.145 - zh) / 0.022) * is_back * lm
            disp -= 0.0018 * ach_h
            # Anterior tibialis slight clean shin sweep
            tib = _gauss(d_lat - 0.008 * H, 0.011 * H) * _smooth((zh - 0.115) / 0.020) * _smooth((0.245 - zh) / 0.020) * is_front * lm
            disp += 0.0014 * tib

    else:
        # FEMALE 紧致薄肌 (Slender, athletic, toned college female — crisp collarbones, graceful shoulders, subtle 马甲线, straight toned legs)
        clav_z = (0.822 + 0.012 * _smooth((ax - 0.015 * H) / (0.058 * H))) * H
        clav_band = _gauss(z - clav_z, 0.0065 * H) * _smooth((ax - 0.010 * H) / (0.011 * H)) * _smooth((0.092 * H - ax) / (0.015 * H))
        disp += 0.0028 * clav_band * is_front
        notch = _gauss(ax, 0.0095 * H) * _gauss(z - 0.821 * H, 0.0075 * H) * is_front
        disp -= 0.0030 * notch
        sub_clav = _gauss(z - (clav_z - 0.012 * H), 0.0075 * H) * _smooth((ax - 0.018 * H) / (0.015 * H)) * _smooth((0.088 * H - ax) / (0.015 * H))
        disp -= 0.0018 * sub_clav * is_front

        scm_t = np.clip((zh - 0.822) / 0.055, 0.0, 1.0)
        scm_x = (0.010 + 0.025 * scm_t) * H
        scm = _gauss(ax - scm_x, 0.0052 * H) * _smooth((zh - 0.820) / 0.008) * _smooth((0.880 - zh) / 0.012) * is_front
        disp += 0.0013 * scm

        # Clean slender athletic shoulder & toned tricep line
        delt_zone = _smooth((ax - 0.084 * H) / (0.014 * H)) * _smooth((0.128 * H - ax) / (0.018 * H))
        disp += 0.0014 * delt_zone * _gauss(zh - 0.802, 0.025)
        arm_sulcus = _gauss(Nrm[:, 1], 0.28) * _smooth((np.abs(Nrm[:, 0]) - 0.50) / 0.35) * arm_mask * _gauss(zh - 0.706, 0.036)
        disp -= 0.0010 * arm_sulcus

        # Toned flat midriff '马甲线' (clean vertical linea semilunaris + delicate central linea alba!)
        ab_win = _smooth((zh - 0.558) / 0.016) * _smooth((0.688 - zh) / 0.016) * is_front * torso_mask
        disp -= 0.0017 * _gauss(ax, 0.0062 * H) * ab_win
        semi_x = (0.035 - 0.004 * _smooth((0.62 - zh) / 0.06)) * H
        disp -= 0.0022 * _gauss(ax - semi_x, 0.0070 * H) * ab_win

        # Graceful spinal furrow + delicate scapulae ('蝴蝶骨')
        spine_furrow = _gauss(ax, 0.0095 * H) * _smooth((zh - 0.558) / 0.022) * _smooth((0.832 - zh) / 0.022) * is_back
        disp -= 0.0036 * spine_furrow
        scap = _gauss(ax - 0.046 * H, 0.018 * H) * _gauss(zh - 0.784, 0.024) * is_back * torso_mask
        disp += 0.0022 * scap

        # Graceful Toned Female Leg Sculpting (smooth elongated quads, clean patella, soft hamstring, sculpted dancer calf & Achilles!)
        leg_z_bins = np.linspace(0.03 * H, 0.50 * H, 48)
        for sgn in (-1.0, 1.0):
            side_mask = (x * sgn > 0.004 * H) & (zh >= 0.025) & (zh <= 0.505)
            if not np.any(side_mask):
                continue
            cx_b = np.zeros(len(leg_z_bins))
            for ib, zb in enumerate(leg_z_bins):
                mb = side_mask & (np.abs(z - zb) < 0.015 * H)
                if np.sum(mb) >= 6:
                    cx_b[ib] = 0.5 * (float(np.percentile(x[mb], 95)) + float(np.percentile(x[mb], 5)))
                elif ib > 0:
                    cx_b[ib] = cx_b[ib - 1]
            cx_v = np.interp(z, leg_z_bins, cx_b)
            d_lat = (x - cx_v) * sgn
            lm = side_mask.astype(np.float64)

            rf = _gauss(d_lat, 0.020 * H) * _smooth((zh - 0.305) / 0.025) * _smooth((0.460 - zh) / 0.025) * is_front * lm
            disp += 0.0016 * rf
            pat = _gauss(d_lat, 0.013 * H) * _gauss(zh - 0.284, 0.013) * is_front * lm
            disp += 0.0012 * pat
            ham = _gauss(d_lat, 0.022 * H) * _smooth((zh - 0.305) / 0.025) * _smooth((0.455 - zh) / 0.025) * is_back * lm
            disp += 0.0016 * ham
            pop = _gauss(d_lat, 0.015 * H) * _gauss(zh - 0.280, 0.015) * is_back * lm
            disp -= 0.0016 * pop
            gast_m = _gauss(d_lat + 0.012 * H, 0.013 * H) * _gauss(zh - 0.196, 0.032) * is_back * lm
            gast_l = _gauss(d_lat - 0.013 * H, 0.013 * H) * _gauss(zh - 0.208, 0.032) * is_back * lm
            disp += 0.0018 * gast_m + 0.0016 * gast_l
            ach_h = _gauss(np.abs(d_lat) - 0.012 * H, 0.006 * H) * _smooth((zh - 0.055) / 0.015) * _smooth((0.145 - zh) / 0.022) * is_back * lm
            disp -= 0.0013 * ach_h

    V += Nrm * disp[:, None]
    return V


def build_lean_body_mesh(
    name='解剖薄肌素体',
    gender='male',
    target_height_m=1.755,
    head_cx_mm=5.0,
    collection_name='00  解剖薄肌素体 · 物理碰撞体',
    subdiv_levels=1,
    export_npz_path=None,
    hide_in_render=False,
    add_collision_mod=True,
    skin_material=None,
    crop_above_neck_mm=None,
):
    """Build a posed, height-calibrated, high-resolution '薄肌' anatomical body mesh using MPFB2 + muscle sculpting."""
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.targetservice import TargetService

    macro = TargetService.get_default_macro_info_dict()
    if gender == 'male':
        macro.update(dict(
            gender=1.0,
            age=0.50,
            muscle=0.64,       # Balanced natural East Asian lean athletic ('薄肌', NOT over-wide 50cm bodybuilder!)
            weight=0.30,       # Healthy athletic pelvis & thigh foundation (zero toothpick hips/legs!)
            proportions=0.62,
            height=0.60,
            race={'asian': 1.0, 'caucasian': 0.0, 'african': 0.0},
        ))
    else:
        macro.update(dict(
            gender=0.0,
            age=0.49,
            muscle=0.46,       # Graceful slender toned athletic ('紧致薄肌')
            weight=0.28,
            proportions=0.62,
            height=0.44,
            cupsize=0.34,
            firmness=0.72,
            race={'asian': 1.0, 'caucasian': 0.0, 'african': 0.0},
        ))

    bm_obj = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
        macro_detail_dict=macro,
    )

    if gender == 'male':
        # True realistic East Asian college male '薄肌':
        # Natural 44.5-46.0 cm bi-deltoid shoulders (NOT 50.6cm!), balanced 91-94 cm athletic pelvis,
        # dead-straight athletic legs with real sculpted quads, hamstrings & calves!
        targets = [
            ('torso/measure-shoulder-dist-decr.target.gz', 0.36, 'natural_sh_width'),
            ('torso/torso-vshape-incr.target.gz', 0.10, 'vshape'),
            ('torso/torso-muscle-pectoral-incr.target.gz', 0.34, 'pectoral'),
            ('torso/torso-muscle-dorsi-incr.target.gz', 0.28, 'dorsi'),
            ('hip/hip-scale-horiz-incr.target.gz', 0.26, 'athletic_pelvis'),
            ('hip/hip-scale-depth-incr.target.gz', 0.14, 'athletic_pelvis_d'),
            ('buttocks/buttocks-volume-incr.target.gz', 0.24, 'athletic_glute'),
            ('stomach/stomach-tone-incr.target.gz', 0.85, 'ab_tone'),
            ('arms/l-upperarm-shoulder-muscle-incr.target.gz', 0.32, 'l_delt'),
            ('arms/r-upperarm-shoulder-muscle-incr.target.gz', 0.32, 'r_delt'),
            ('arms/l-upperarm-muscle-incr.target.gz', 0.36, 'l_bicep'),
            ('arms/r-upperarm-muscle-incr.target.gz', 0.36, 'r_bicep'),
            ('arms/l-upperarm-fat-decr.target.gz', 0.38, 'l_arm_lean'),
            ('arms/r-upperarm-fat-decr.target.gz', 0.38, 'r_arm_lean'),
            ('arms/l-lowerarm-muscle-incr.target.gz', 0.32, 'l_forearm'),
            ('arms/r-lowerarm-muscle-incr.target.gz', 0.32, 'r_forearm'),
            ('arms/l-lowerarm-fat-decr.target.gz', 0.34, 'l_fa_lean'),
            ('arms/r-lowerarm-fat-decr.target.gz', 0.34, 'r_fa_lean'),
            # Straight anatomical legs: ZERO valgus distortion, sleek sculpted quads & calves (35-37cm calf, ZERO bowling-ball bulge!)
            ('legs/l-upperleg-muscle-incr.target.gz', 0.42, 'l_quad'),
            ('legs/r-upperleg-muscle-incr.target.gz', 0.42, 'r_quad'),
            ('legs/l-upperleg-fat-decr.target.gz', 0.30, 'l_leg_lean'),
            ('legs/r-upperleg-fat-decr.target.gz', 0.30, 'r_leg_lean'),
            ('legs/measure-thigh-circ-incr.target.gz', 0.08, 'thigh_full'),
            ('legs/l-lowerleg-muscle-incr.target.gz', 0.22, 'l_calf'),
            ('legs/r-lowerleg-muscle-incr.target.gz', 0.22, 'r_calf'),
            ('legs/l-lowerleg-fat-decr.target.gz', 0.36, 'l_calf_lean'),
            ('legs/r-lowerleg-fat-decr.target.gz', 0.36, 'r_calf_lean'),
            ('neck/neck-double-decr.target.gz', 0.42, 'clean_neck'),
        ]
    else:
        # True realistic slender athletic East Asian female '紧致薄肌':
        # Balanced graceful shoulders (39-40cm), natural waist/hip (~63/89cm, NO cartoon pear pinch!), straight toned legs!
        targets = [
            ('torso/measure-hips-circ-decr.target.gz', 0.22, 'balanced_hip'),
            ('torso/measure-waist-circ-decr.target.gz', 0.06, 'natural_waist'),
            ('stomach/stomach-tone-incr.target.gz', 0.58, 'ab_tone'),
            ('arms/l-upperarm-shoulder-muscle-incr.target.gz', 0.16, 'l_delt'),
            ('arms/r-upperarm-shoulder-muscle-incr.target.gz', 0.16, 'r_delt'),
            ('arms/l-upperarm-muscle-incr.target.gz', 0.18, 'l_arm_tone'),
            ('arms/r-upperarm-muscle-incr.target.gz', 0.18, 'r_arm_tone'),
            ('arms/l-upperarm-fat-decr.target.gz', 0.34, 'l_arm_lean'),
            ('arms/r-upperarm-fat-decr.target.gz', 0.34, 'r_arm_lean'),
            ('arms/l-lowerarm-fat-decr.target.gz', 0.32, 'l_fa_lean'),
            ('arms/r-lowerarm-fat-decr.target.gz', 0.32, 'r_fa_lean'),
            ('legs/l-upperleg-muscle-incr.target.gz', 0.22, 'l_quad'),
            ('legs/r-upperleg-muscle-incr.target.gz', 0.22, 'r_quad'),
            ('legs/l-upperleg-fat-decr.target.gz', 0.32, 'l_leg_lean'),
            ('legs/r-upperleg-fat-decr.target.gz', 0.32, 'r_leg_lean'),
            ('legs/l-lowerleg-muscle-incr.target.gz', 0.14, 'l_calf'),
            ('legs/r-lowerleg-muscle-incr.target.gz', 0.14, 'r_calf'),
            ('legs/l-lowerleg-fat-decr.target.gz', 0.38, 'l_calf_lean'),
            ('legs/r-lowerleg-fat-decr.target.gz', 0.38, 'r_calf_lean'),
            ('neck/neck-double-decr.target.gz', 0.36, 'clean_neck'),
        ]

    for rel, wt, tname in targets:
        _load_target_safe(bm_obj, rel, wt, tname)
    TargetService.bake_targets(bm_obj)

    # Pose cleanly via MPFB2 anatomical rig into natural relaxed standing pose:
    # Smooth multi-bone shoulder drop (ZERO deltoid crease/block!) & dead-straight vertical leg axis (ZERO knock-knee bow!)
    rig = HumanService.add_builtin_rig(bm_obj, 'default', import_weights=True)
    bpy.context.view_layer.update()

    def _pose_bone_world_axis(bname, axis_world, angle_deg):
        pb = rig.pose.bones.get(bname)
        if pb is None:
            return
        bone_mat = pb.bone.matrix_local.to_3x3()
        local_axis = bone_mat.inverted() @ Vector(axis_world).normalized()
        q = Matrix.Rotation(math.radians(angle_deg), 3, local_axis).to_quaternion()
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = pb.rotation_quaternion @ q

    # Distribute arm relaxation smoothly across clavicle -> shoulder01 -> upperarm01 -> upperarm02 (ZERO boxy pad or armpit pinch!)
    arm_drop = 18.5 if gender == 'male' else 19.5
    _pose_bone_world_axis('clavicle.L', (0, 1, 0), 2.5)
    _pose_bone_world_axis('clavicle.R', (0, 1, 0), -2.5)
    _pose_bone_world_axis('shoulder01.L', (0, 1, 0), 5.0)
    _pose_bone_world_axis('shoulder01.R', (0, 1, 0), -5.0)
    _pose_bone_world_axis('upperarm01.L', (0, 1, 0), arm_drop)
    _pose_bone_world_axis('upperarm01.R', (0, 1, 0), -arm_drop)
    _pose_bone_world_axis('upperarm02.L', (0, 1, 0), 2.5)
    _pose_bone_world_axis('upperarm02.R', (0, 1, 0), -2.5)
    # Straighten forearms naturally down alongside hips (+38 deg matches vertical plumb hanging arms, hands completely clear of shorts!)
    _pose_bone_world_axis('lowerarm01.L', (1, 0, 0), 38.0)
    _pose_bone_world_axis('lowerarm01.R', (1, 0, 0), 38.0)
    _pose_bone_world_axis('lowerarm01.L', (0, 1, 0), 3.0)
    _pose_bone_world_axis('lowerarm01.R', (0, 1, 0), -3.0)
    # Dead-straight vertical human standing stance (hip -> knee -> ankle plumb vertical! ZERO X-leg, ZERO O-leg!)
    leg_in = 6.6 if gender == 'male' else 7.0
    _pose_bone_world_axis('upperleg01.L', (0, 1, 0), leg_in)
    _pose_bone_world_axis('upperleg01.R', (0, 1, 0), -leg_in)
    _pose_bone_world_axis('foot.L', (0, 1, 0), -leg_in)
    _pose_bone_world_axis('foot.R', (0, 1, 0), leg_in)
    bpy.context.view_layer.update()

    # Evaluate posed mesh & track torso vs arm vertex group IDs for exact anatomical measurements!
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = bm_obj.evaluated_get(deps)
    eval_mesh = eval_obj.to_mesh()

    body_idx = bm_obj.vertex_groups['body'].index
    helper_idx = bm_obj.vertex_groups['HelperGeometry'].index if 'HelperGeometry' in bm_obj.vertex_groups else -1
    joint_idx = bm_obj.vertex_groups['JointCubes'].index if 'JointCubes' in bm_obj.vertex_groups else -1

    keep_v = np.zeros(len(eval_mesh.vertices), dtype=bool)
    for v in eval_mesh.vertices:
        g_ids = {g.group for g in v.groups if g.weight > 0.5}
        if (body_idx in g_ids) and (helper_idx not in g_ids) and (joint_idx not in g_ids):
            keep_v[v.index] = True

    old_to_new = np.full(len(eval_mesh.vertices), -1, dtype=np.int32)
    kept_ids = np.where(keep_v)[0]
    old_to_new[kept_ids] = np.arange(len(kept_ids), dtype=np.int32)

    raw_verts = np.array([eval_obj.matrix_world @ eval_mesh.vertices[i].co for i in kept_ids], dtype=np.float64)
    raw_faces = []
    for p in eval_mesh.polygons:
        vs = [int(old_to_new[vi]) for vi in p.vertices]
        if all(x >= 0 for x in vs):
            raw_faces.append(vs)

    eval_obj.to_mesh_clear()
    bpy.data.objects.remove(bm_obj, do_unlink=True)
    bpy.data.objects.remove(rig, do_unlink=True)

    # Normalize exact height to target_height_m, soles at z=0, centered at x=0, torso depth centered at y=0
    z_min, z_max = float(raw_verts[:, 2].min()), float(raw_verts[:, 2].max())
    raw_verts[:, 2] -= z_min
    raw_verts *= float(target_height_m) / max(z_max - z_min, 1e-6)
    raw_verts[:, 0] -= 0.5 * (float(raw_verts[:, 0].min()) + float(raw_verts[:, 0].max()))
    # Align plumb-line depth so neck/torso/ankles match GNM head & shoe Z ~ +6..12 mm (Blender Y ~ -0.006..-0.012 m)
    ank_sel = (raw_verts[:, 2] > 0.06) & (raw_verts[:, 2] < 0.14)
    nk_sel = (raw_verts[:, 2] > 0.81 * target_height_m) & (raw_verts[:, 2] < 0.87 * target_height_m) & (np.abs(raw_verts[:, 0]) < 0.08 * target_height_m)
    y_plumb = 0.5 * (float(np.median(raw_verts[ank_sel, 1])) + float(np.median(raw_verts[nk_sel, 1])))
    raw_verts[:, 1] -= (y_plumb + 0.008)

    me = bpy.data.meshes.new(name)
    me.from_pydata(raw_verts.tolist(), [], raw_faces)
    me.update()
    ob = bpy.data.objects.new(name, me)

    col = bpy.data.collections.get(collection_name)
    if col is None:
        col = bpy.data.collections.new(collection_name)
        bpy.context.scene.collection.children.link(col)
    col.objects.link(ob)

    if subdiv_levels > 0:
        sub = ob.modifiers.new('Subsurf', 'SUBSURF')
        sub.levels = subdiv_levels
        sub.render_levels = subdiv_levels
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(deps)
        em = ev.to_mesh()
        V_sub = np.array([v.co[:] for v in em.vertices], dtype=np.float64)
        Q_sub = np.array([list(p.vertices) for p in em.polygons if len(p.vertices) == 4], dtype=np.int32)
        ev.to_mesh_clear()
        ob.modifiers.remove(sub)
    else:
        V_sub = raw_verts
        Q_sub = np.array([f for f in raw_faces if len(f) == 4], dtype=np.int32)

    V_sculpt = _apply_lean_muscle_relief(V_sub, Q_sub, gender=gender, height_m=target_height_m)
    V_sculpt[:, 2] -= float(V_sculpt[:, 2].min())
    V_sculpt[:, 0] += float(head_cx_mm) * 0.001

    if crop_above_neck_mm is not None:
        # Remove ONLY the body's generic head & upper neck above the GNM neck join — NEVER slice the shoulders/trapezius!
        z_head_cut = float(target_height_m) * 0.858  # well above trapezius & deltoid crest (~0.835*H)!
        cx_m_cut = float(head_cx_mm) * 0.001
        fc = V_sculpt[Q_sub].mean(axis=1)
        # Keep everything below z_head_cut (100% intact clavicles, trapezius, deltoids!) except upper neck column above z_head_cut
        Q_keep = Q_sub[fc[:, 2] <= z_head_cut]
        used, inv = np.unique(Q_keep, return_inverse=True)
        V_final = V_sculpt[used].copy()
        # Gently taper the top 25mm of the bare body neck inward (-2.5mm) so it tucks cleanly inside the GNM neck skirt!
        neck_top_w = _smooth((V_final[:, 2] - (z_head_cut - 0.032)) / 0.032) * _smooth((0.085 - np.abs(V_final[:, 0] - cx_m_cut)) / 0.025)
        V_final[:, 0] = cx_m_cut + (V_final[:, 0] - cx_m_cut) * (1.0 - 0.05 * neck_top_w)
        V_final[:, 1] *= (1.0 - 0.05 * neck_top_w)
        Q_final = inv.reshape(-1, 4)
    else:
        V_final = V_sculpt
        Q_final = Q_sub

    me_new = bpy.data.meshes.new(name)
    me_new.from_pydata(V_final.tolist(), [], Q_final.tolist())
    me_new.polygons.foreach_set('use_smooth', [True] * len(me_new.polygons))
    me_new.update()
    ob.data = me_new
    bpy.data.meshes.remove(me)

    if skin_material is not None:
        ob.data.materials.append(skin_material)

    if add_collision_mod:
        ob.modifiers.new('物理碰撞', 'COLLISION')
        ob.collision.thickness_outer = 0.0022
        ob.collision.thickness_inner = 0.004
        ob.collision.damping = 0.55
        ob.collision.cloth_friction = 38.0

    if hide_in_render:
        ob.hide_render = True
        ob.hide_viewport = True

    # Accurate torso & limb measurements (bi-deltoid, chest, waist, hip, thigh, calf)
    cx_m = float(head_cx_mm) * 0.001
    def _band_span(zf_lo, zf_hi, max_ax_frac):
        sel = (
            (V_sculpt[:, 2] >= zf_lo * target_height_m) &
            (V_sculpt[:, 2] <= zf_hi * target_height_m) &
            (np.abs(V_sculpt[:, 0] - cx_m) < max_ax_frac * target_height_m)
        )
        if not np.any(sel):
            return 0.0, 0.0
        w = float(V_sculpt[sel, 0].max() - V_sculpt[sel, 0].min()) * 100.0
        d = float(V_sculpt[sel, 1].max() - V_sculpt[sel, 1].min()) * 100.0
        return w, d

    def _single_leg_span(zf_lo, zf_hi):
        sel = (
            (V_sculpt[:, 2] >= zf_lo * target_height_m) &
            (V_sculpt[:, 2] <= zf_hi * target_height_m) &
            ((V_sculpt[:, 0] - cx_m) > 0.008 * target_height_m) &
            ((V_sculpt[:, 0] - cx_m) < 0.118 * target_height_m)
        )
        if not np.any(sel):
            return 0.0, 0.0
        w = float(V_sculpt[sel, 0].max() - V_sculpt[sel, 0].min()) * 100.0
        d = float(V_sculpt[sel, 1].max() - V_sculpt[sel, 1].min()) * 100.0
        return w, d

    def _circ(w, d):
        a, b = 0.5 * w, 0.5 * d
        h = ((a - b) / max(a + b, 1e-6)) ** 2
        return math.pi * (a + b) * (1.0 + 3.0 * h / (10.0 + math.sqrt(max(4.0 - 3.0 * h, 1e-6))))

    sh_w, _ = _band_span(0.790, 0.822, 0.165)
    ch_w, ch_d = _band_span(0.725, 0.755, 0.105 if gender == 'male' else 0.095)
    wa_w, wa_d = _band_span(0.605, 0.635, 0.098 if gender == 'male' else 0.088)
    hi_w, hi_d = _band_span(0.505, 0.535, 0.110 if gender == 'male' else 0.115)
    th_w, th_d = _single_leg_span(0.390, 0.425)
    cf_w, cf_d = _single_leg_span(0.185, 0.215)

    landmarks = {
        'gender': gender,
        'height_cm': round(float(V_sculpt[:, 2].max() - V_sculpt[:, 2].min()) * 100.0, 2),
        'bi_deltoid_shoulder_cm': round(sh_w, 1),
        'chest_width_cm': round(ch_w, 1),
        'chest_depth_cm': round(ch_d, 1),
        'chest_circ_cm': round(_circ(ch_w, ch_d), 1),
        'waist_width_cm': round(wa_w, 1),
        'waist_depth_cm': round(wa_d, 1),
        'waist_circ_cm': round(_circ(wa_w, wa_d), 1),
        'hip_width_cm': round(hi_w, 1),
        'hip_depth_cm': round(hi_d, 1),
        'hip_circ_cm': round(_circ(hi_w, hi_d), 1),
        'thigh_circ_cm': round(_circ(th_w, th_d), 1),
        'calf_circ_cm': round(_circ(cf_w, cf_d), 1),
        'shoulder_to_waist_ratio': round(sh_w / max(wa_w, 1e-3), 2),
    }
    print(f'[LeanAnatomy] {name} ({gender}) | verts={len(V_final):,} quads={len(Q_final):,} | '
          f'H={landmarks["height_cm"]}cm | Sh={landmarks["bi_deltoid_shoulder_cm"]}cm | '
          f'Chest={landmarks["chest_circ_cm"]}cm | Waist={landmarks["waist_circ_cm"]}cm | '
          f'Hip={landmarks["hip_circ_cm"]}cm | Thigh={landmarks["thigh_circ_cm"]}cm | '
          f'Calf={landmarks["calf_circ_cm"]}cm | Sh/Waist={landmarks["shoulder_to_waist_ratio"]}', flush=True)

    if export_npz_path is not None:
        V_mm = np.column_stack([V_sculpt[:, 0] * 1000.0, V_sculpt[:, 2] * 1000.0, -V_sculpt[:, 1] * 1000.0]).astype(np.float32)
        tris = np.vstack([Q_sub[:, [0, 1, 2]], Q_sub[:, [0, 2, 3]]]).astype(np.int32)
        N_bl = _compute_smooth_normals(V_sculpt, Q_sub)
        N_mm = np.column_stack([N_bl[:, 0], N_bl[:, 2], -N_bl[:, 1]]).astype(np.float32)
        out_p = Path(export_npz_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_p,
            verts_mm=V_mm,
            tris=tris,
            quads=Q_sub.astype(np.int32),
            normals=N_mm,
            landmarks_json=json.dumps(landmarks, ensure_ascii=False),
        )
        print(f'[LeanAnatomy] Exported {out_p} (tris={len(tris):,})', flush=True)

    return ob, landmarks


def _make_anatomy_skin_material(name='解剖薄肌肤质', base_rgb=(0.75, 0.56, 0.45), wear_gender=None, height_m=1.755):
    """Matte-satin East Asian studio anatomy skin shader with micro-pores, deep cavity AO,
    and optional laser-clean matte-charcoal athletic briefs (+ bandeau for female) strictly masked to torso/pelvis."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bs = nt.nodes.new('ShaderNodeBsdfPrincipled')

    tc = nt.nodes.new('ShaderNodeTexCoord')
    ao = nt.nodes.new('ShaderNodeAmbientOcclusion')
    ao.samples = 16
    ao.inputs['Distance'].default_value = 0.060
    ao_ramp = nt.nodes.new('ShaderNodeValToRGB')
    ao_ramp.color_ramp.elements[0].position = 0.16
    ao_ramp.color_ramp.elements[0].color = (0.54, 0.44, 0.41, 1.0)
    ao_ramp.color_ramp.elements[1].position = 0.88
    ao_ramp.color_ramp.elements[1].color = (1.02, 1.00, 0.99, 1.0)
    nt.links.new(ao.outputs['AO'], ao_ramp.inputs['Fac'])

    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 38.0
    noise.inputs['Detail'].default_value = 4.5
    nt.links.new(tc.outputs['Object'], noise.inputs['Vector'])

    pores = nt.nodes.new('ShaderNodeTexVoronoi')
    pores.feature = 'DISTANCE_TO_EDGE'
    pores.inputs['Scale'].default_value = 1150.0
    nt.links.new(tc.outputs['Object'], pores.inputs['Vector'])

    def _s2l(c):
        return tuple(((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in c) + (1.0,)

    col_ramp = nt.nodes.new('ShaderNodeValToRGB')
    col_ramp.color_ramp.elements[0].position = 0.18
    col_ramp.color_ramp.elements[0].color = _s2l([c * 0.92 for c in base_rgb])
    col_ramp.color_ramp.elements[1].position = 0.84
    col_ramp.color_ramp.elements[1].color = _s2l([min(1.0, c * 1.06) for c in base_rgb])
    nt.links.new(noise.outputs['Fac'], col_ramp.inputs['Fac'])

    mix_ao = nt.nodes.new('ShaderNodeMix')
    mix_ao.data_type = 'RGBA'
    mix_ao.blend_type = 'MULTIPLY'
    mix_ao.inputs['Factor'].default_value = 0.72
    nt.links.new(col_ramp.outputs['Color'], mix_ao.inputs[6])
    nt.links.new(ao_ramp.outputs['Color'], mix_ao.inputs[7])
    nt.links.new(mix_ao.outputs[2], bs.inputs['Base Color'])

    r_map = nt.nodes.new('ShaderNodeMapRange')
    r_map.inputs['To Min'].default_value = 0.43
    r_map.inputs['To Max'].default_value = 0.54
    nt.links.new(noise.outputs['Fac'], r_map.inputs['Value'])
    nt.links.new(r_map.outputs['Result'], bs.inputs['Roughness'])

    bs.inputs['Subsurface Weight'].default_value = 0.22
    bs.inputs['Subsurface Scale'].default_value = 0.0028
    bs.inputs['Subsurface Radius'].default_value = (1.0, 0.36, 0.20)
    bs.inputs['Specular IOR Level'].default_value = 0.36
    bs.inputs['Coat Weight'].default_value = 0.0

    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = 0.25
    bump.inputs['Distance'].default_value = 0.00018
    nt.links.new(pores.outputs[0], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], bs.inputs['Normal'])

    if wear_gender is None:
        nt.links.new(bs.outputs[0], out.inputs[0])
        return mat

    # Laser-clean shader-masked minimal athletic compression briefs (+ sports bandeau for female), ZERO arm/hand bleed!
    wear_bs = nt.nodes.new('ShaderNodeBsdfPrincipled')
    wear_bs.inputs['Base Color'].default_value = (0.042, 0.047, 0.056, 1.0)
    wear_bs.inputs['Roughness'].default_value = 0.80
    wear_bs.inputs['Sheen Weight'].default_value = 0.55

    sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(tc.outputs['Object'], sep.inputs['Vector'])
    abs_x = nt.nodes.new('ShaderNodeMath')
    abs_x.operation = 'ABSOLUTE'
    nt.links.new(sep.outputs['X'], abs_x.inputs[0])

    def _band_mask(z_lo, z_hi, x_lim):
        # Smooth 3mm feathered mask: (z > z_lo) & (z < z_hi) & (|x| < x_lim)
        lo = nt.nodes.new('ShaderNodeMapRange')
        lo.inputs['From Min'].default_value = z_lo * height_m - 0.002
        lo.inputs['From Max'].default_value = z_lo * height_m + 0.002
        nt.links.new(sep.outputs['Z'], lo.inputs['Value'])

        hi = nt.nodes.new('ShaderNodeMapRange')
        hi.inputs['From Min'].default_value = z_hi * height_m - 0.002
        hi.inputs['From Max'].default_value = z_hi * height_m + 0.002
        hi.inputs['To Min'].default_value = 1.0
        hi.inputs['To Max'].default_value = 0.0
        nt.links.new(sep.outputs['Z'], hi.inputs['Value'])

        xm = nt.nodes.new('ShaderNodeMapRange')
        xm.inputs['From Min'].default_value = x_lim * height_m - 0.003
        xm.inputs['From Max'].default_value = x_lim * height_m + 0.003
        xm.inputs['To Min'].default_value = 1.0
        xm.inputs['To Max'].default_value = 0.0
        nt.links.new(abs_x.outputs[0], xm.inputs['Value'])

        m1 = nt.nodes.new('ShaderNodeMath')
        m1.operation = 'MULTIPLY'
        nt.links.new(lo.outputs[0], m1.inputs[0])
        nt.links.new(hi.outputs[0], m1.inputs[1])

        m2 = nt.nodes.new('ShaderNodeMath')
        m2.operation = 'MULTIPLY'
        nt.links.new(m1.outputs[0], m2.inputs[0])
        nt.links.new(xm.outputs[0], m2.inputs[1])
        return m2.outputs[0]

    # Minimal compression briefs strictly inside pelvis width -> ZERO thumb/hand bleed!
    mask_out = _band_mask(0.450, 0.534, 0.095 if wear_gender == 'male' else 0.096)
    if wear_gender == 'female':
        # Strapless athletic sports bandeau strictly inside ribcage width -> ZERO arm bleed!
        band = _band_mask(0.692, 0.768, 0.089)
        comb = nt.nodes.new('ShaderNodeMath')
        comb.operation = 'MAXIMUM'
        nt.links.new(mask_out, comb.inputs[0])
        nt.links.new(band, comb.inputs[1])
        mask_out = comb.outputs[0]

    mix_s = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(mask_out, mix_s.inputs['Fac'])
    nt.links.new(bs.outputs[0], mix_s.inputs[1])
    nt.links.new(wear_bs.outputs[0], mix_s.inputs[2])
    nt.links.new(mix_s.outputs[0], out.inputs[0])
    return mat


def _add_clean_athletic_wear(body_ob, gender='male', height_m=1.755, collection_name='01  素体极简运动底装'):
    """Build smooth, laser-clean matte-charcoal athletic compression shorts (+ clean sports bandeau for female)
    using Shrinkwrap onto ONLY the torso/pelvis (NEVER touching arms or fingers, ZERO jagged polygon borders!)."""
    mat = bpy.data.materials.new('极简运动底装 · 哑光炭灰')
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (0.045, 0.050, 0.060, 1.0)
    bs.inputs['Roughness'].default_value = 0.78
    bs.inputs['Sheen Weight'].default_value = 0.55

    col = bpy.data.collections.get(collection_name)
    if col is None:
        col = bpy.data.collections.new(collection_name)
        bpy.context.scene.collection.children.link(col)

    # Extract torso/pelvis/upper-thigh vertices ONLY (ax < 0.115*H for torso, < 0.135*H for pelvis/hips -> strictly excludes hanging arms!)
    src = body_ob.data
    V = np.array([v.co[:] for v in src.vertices], dtype=np.float64)
    Q = np.array([list(p.vertices) for p in src.polygons if len(p.vertices) == 4], dtype=np.int32)
    fc = V[Q].mean(axis=1)
    zh_f = fc[:, 2] / height_m
    ax_f = np.abs(fc[:, 0])

    # Create a temporary torso+pelvis-only target mesh for smooth Shrinkwrap (guarantees arms/hands are 100% immune!)
    keep_t = ((zh_f >= 0.38) & (zh_f <= 0.57) & (ax_f < 0.130 * height_m)) | ((zh_f >= 0.66) & (zh_f <= 0.80) & (ax_f < 0.102 * height_m))
    Qt = Q[keep_t]
    ut, invt = np.unique(Qt, return_inverse=True)
    me_t = bpy.data.meshes.new('_wear_target')
    me_t.from_pydata(V[ut].tolist(), [], invt.reshape(-1, 4).tolist())
    me_t.update()
    ob_t = bpy.data.objects.new('_wear_target', me_t)
    col.objects.link(ob_t)

    def _make_smooth_band(nm, z0, z1, rx, ry, y_off=0.0):
        th, vv = np.meshgrid(np.linspace(0.0, math.tau, 97), np.linspace(0.0, 1.0, 32))
        zz = (z0 + vv * (z1 - z0)) * height_m
        xx = rx * height_m * np.sin(th)
        yy = y_off * height_m - ry * height_m * np.cos(th)
        P = np.stack([xx, yy, zz], -1).reshape(-1, 3)
        H_g, W_g = th.shape
        faces = []
        for r in range(H_g - 1):
            for c in range(W_g - 1):
                a = r * W_g + c
                faces.append([a, a + 1, a + W_g + 1, a + W_g])
        me = bpy.data.meshes.new(nm)
        me.from_pydata(P.tolist(), [], faces)
        me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
        me.update()
        ob = bpy.data.objects.new(nm, me)
        ob.data.materials.append(mat)
        col.objects.link(ob)

        sw = ob.modifiers.new('Shrinkwrap', 'SHRINKWRAP')
        sw.target = ob_t
        sw.wrap_method = 'NEAREST_SURFACEPOINT'
        sw.wrap_mode = 'OUTSIDE_SURFACE'
        sw.offset = 0.0022
        sm = ob.modifiers.new('Smooth', 'SMOOTH')
        sm.factor = 0.5
        sm.iterations = 4
        sd = ob.modifiers.new('Solidify', 'SOLIDIFY')
        sd.thickness = 0.0014
        sd.offset = 1.0
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(deps)
        me_baked = bpy.data.meshes.new_from_object(ev)
        ob.modifiers.clear()
        old_m = ob.data
        ob.data = me_baked
        ob.data.materials.clear()
        ob.data.materials.append(mat)
        bpy.data.meshes.remove(old_m)
        return ob

    # Clean smooth waist-to-upper-thigh athletic briefs (leaves full oblique V-line, abs, quads & glute line clear!)
    _make_smooth_band('极简运动短裤', 0.455, 0.535, 0.125, 0.088)
    if gender == 'female':
        # Laser-clean strapless athletic sports bandeau covering ONLY bust (leaves clavicles, shoulders, arms & full 马甲线 100% unobstructed!)
        _make_smooth_band('极简运动抹胸', 0.692, 0.768, 0.100, 0.082, y_off=-0.015)

    bpy.data.objects.remove(ob_t, do_unlink=True)
    bpy.data.meshes.remove(me_t)


def _make_audit_sheet(tag, rendered, out_dir, lm):
    from PIL import Image, ImageDraw, ImageFont
    def _font(sz):
        for cand in [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf']:
            if Path(cand).exists():
                return ImageFont.truetype(cand, sz)
        return ImageFont.load_default()

    ncols = 4 if len(rendered) > 6 else 3
    nrows = (len(rendered) + ncols - 1) // ncols
    cw, ch, pad, hdr = 600, 900, 24, 96
    sheet = Image.new('RGB', (pad + ncols * (cw + pad), hdr + pad + nrows * (ch + 44 + pad)), (28, 31, 37))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 16), f'{tag} · 全身与腿部肌肉标定总览（{lm["height_cm"]:.1f} cm · 含GNM真头衔接）', fill=(238, 241, 246), font=_font(34))
    draw.text(
        (pad, 60),
        f'肩宽 {lm["bi_deltoid_shoulder_cm"]} cm · 胸围 {lm["chest_circ_cm"]} cm · 腰围 {lm["waist_circ_cm"]} cm · 臀围 {lm["hip_circ_cm"]} cm · 大腿围 {lm.get("thigh_circ_cm", 0)} cm · 小腿围 {lm.get("calf_circ_cm", 0)} cm',
        fill=(168, 176, 190), font=_font(21),
    )
    for idx, (vname, fp) in enumerate(rendered):
        r, c = idx // ncols, idx % ncols
        x, y = pad + c * (cw + pad), hdr + pad + r * (ch + 44 + pad)
        im = Image.open(fp).convert('RGB')
        sc = min(cw / im.width, ch / im.height)
        nw, nh = max(1, int(im.width * sc)), max(1, int(im.height * sc))
        rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
        box = Image.new('RGB', (cw, ch), (96, 102, 114))
        box.paste(rs, ((cw - nw) // 2, (ch - nh) // 2))
        sheet.paste(box, (x, y))
        draw.rectangle([x, y, x + cw - 1, y + ch - 1], outline=(82, 88, 98), width=2)
        draw.text((x + 6, y + ch + 8), vname, fill=(228, 232, 240), font=_font(22))
    out_p = Path(out_dir) / f'00 · {tag}标定总览.jpg'
    sheet.save(out_p, quality=93, subsampling=0)
    print(f'[LeanAnatomy] Saved audit sheet {out_p}', flush=True)


def _attach_gnm_head_for_audit(char_id, grp_fn, height_m=1.7274):
    """Attach a character's REAL Google GNM v4 head+neck+eyes+teeth from their finished .blend
    onto the bare anatomical body so the full-body muscle audit shows true GNM head-to-shoulder-to-leg proportions!"""
    blend_map = {
        'lin':  ROOT / 'deliverables' / '林同学精修' / '林同学 · 发丝与材质精修.blend',
        'chen': ROOT / 'deliverables' / '陈同学精修' / '陈同学 · 发丝与材质精修.blend',
    }
    bp = blend_map.get(char_id)
    if bp is None or not bp.exists():
        return None
    want_prefix = ('GNM ·', '头顶', '微偏分', '额前', '两侧', '鬓角', '后脑', '后颈', '内层', '外层', '主发', '折光', '轮廓', '游离', '刘海', '发旋', '轻纱', '眉毛', '睫毛')
    with bpy.data.libraries.load(str(bp), link=False) as (data_from, data_to):
        data_to.objects = [n for n in data_from.objects if n.startswith(want_prefix)]
    gnm_col = grp_fn('01  GNM · 真实头颈')
    y_neck_min = 9999.0
    z_skirt_cut = height_m * 0.844  # Cleanly trim GNM's lower chest-bib skirt in bare audit so intact bare clavicles & shoulders shine!
    for ob in data_to.objects:
        if ob is None:
            continue
        gnm_col.objects.link(ob)
        ob.hide_render = False
        ob.hide_viewport = False
        if ob.name == 'GNM · 颅面与颈部' and ob.type == 'MESH':
            import bmesh
            bm = bmesh.new()
            bm.from_mesh(ob.data)
            del_f = [f for f in bm.faces if f.calc_center_median().z < z_skirt_cut]
            if del_f:
                bmesh.ops.delete(bm, geom=del_f, context='FACES')
                bm.to_mesh(ob.data)
                ob.data.update()
            bm.free()
            zs = [v.co.z for v in ob.data.vertices]
            if zs:
                y_neck_min = min(zs) * 1000.0
    print(f'[LeanAnatomy] Attached REAL Google GNM v4 head ({char_id}, neck_join={y_neck_min:.1f}mm)', flush=True)
    return y_neck_min if y_neck_min < 9000.0 else None


def _run_anatomy_audit(gender='male', height_m=1.755, out_dir=None, tag='男性薄肌素体', gnm_char=None):
    from common_rig import apply_dramatic_studio_lighting

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.018
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.resolution_percentage = 100

    prefs = bpy.context.preferences.addons['cycles'].preferences
    try:
        prefs.compute_device_type = 'OPTIX'
        prefs.refresh_devices()
        if any(d.type == 'OPTIX' for d in prefs.devices):
            for dev in prefs.devices:
                dev.use = dev.type == 'OPTIX'
            scene.cycles.device = 'GPU'
    except RuntimeError:
        scene.cycles.device = 'CPU'

    def _grp(n):
        c = bpy.data.collections.get(n)
        if c is None:
            c = bpy.data.collections.new(n)
            scene.collection.children.link(c)
        return c

    # Match warm East Asian skin tone to GNM head seamlessly
    skin_rgb = (0.79, 0.62, 0.52) if gender == 'male' else (0.83, 0.67, 0.58)
    skin_mat = _make_anatomy_skin_material(
        '解剖薄肌肤质',
        base_rgb=skin_rgb,
        wear_gender=gender,
        height_m=height_m,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f'{tag}_{height_m:.3f}m.npz'

    crop_neck = None
    cx_mm = 0.0
    if gnm_char is not None:
        neck_bot = _attach_gnm_head_for_audit(gnm_char, _grp, height_m=height_m)
        if neck_bot is not None:
            crop_neck = neck_bot + 24.0  # body neck fuses seamlessly inside GNM lower neck!
            cx_mm = 5.0

    body_ob, lm = build_lean_body_mesh(
        name=f'{tag} · {height_m:.3f}m',
        gender=gender,
        target_height_m=height_m,
        head_cx_mm=cx_mm,
        collection_name='00  解剖薄肌素体 · 物理碰撞体',
        subdiv_levels=1,
        export_npz_path=npz_path,
        hide_in_render=False,
        add_collision_mod=True,
        skin_material=skin_mat,
        crop_above_neck_mm=crop_neck,
    )

    eye_z = height_m * 0.92
    apply_dramatic_studio_lighting(scene, _grp, eye_z=eye_z)
    # Raking side-sculpt light to reveal clavicle/deltoid/pectoral/ab/quad/calf muscle topography!
    ld = bpy.data.lights.new('解剖肌理 · 侧掠硬塑光', 'AREA')
    ld.energy = 95.0
    ld.color = (1.0, 0.94, 0.86)
    ld.shape = 'RECTANGLE'
    ld.size = 0.24
    ld.size_y = 1.65
    lob = bpy.data.objects.new('解剖肌理 · 侧掠硬塑光', ld)
    _grp('摄影棚').objects.link(lob)
    lob.location = (-2.35, -0.52, height_m * 0.58)
    lob.rotation_euler = (Vector((0, 0, height_m * 0.48)) - lob.location).to_track_quat('-Z', 'Y').to_euler()

    blend_path = out_dir / f'{tag} · {height_m:.3f}m.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), compress=True)

    cx_v = cx_mm * 0.001
    views = [
        ('01 · 正面全身薄肌',     0.0,   2.0, (cx_v, 0.0, height_m * 0.505), height_m * 1.12, 1080, 1920),
        ('02 · 45度斜侧全身',   -38.0,   2.5, (cx_v, 0.0, height_m * 0.505), height_m * 1.12, 1080, 1920),
        ('03 · 正侧轮廓',       -88.0,   2.0, (cx_v, 0.0, height_m * 0.505), height_m * 1.12, 1080, 1920),
        ('04 · 背面全身肌群',   180.0,   2.0, (cx_v, 0.0, height_m * 0.505), height_m * 1.12, 1080, 1920),
        ('05 · 颈肩臂薄肌近景', -12.0,   3.0, (cx_v, 0.0, height_m * 0.720), height_m * 0.44, 1200, 1600),
        ('06 · 背部肩胛近景',   164.0,   4.0, (cx_v, 0.0, height_m * 0.725), height_m * 0.44, 1200, 1600),
        ('07 · 腿部肌群正斜',   -22.0,   2.0, (cx_v, 0.0, height_m * 0.275), height_m * 0.56, 1200, 1600),
        ('08 · 腿部肌群背侧',   148.0,   2.0, (cx_v, 0.0, height_m * 0.275), height_m * 0.56, 1200, 1600),
    ]

    rendered = []
    for vname, ang, tilt, ctr, span, w, h in views:
        cm = bpy.data.cameras.new(vname)
        cam = bpy.data.objects.new(vname, cm)
        _grp('摄影棚').objects.link(cam)
        a, e = math.radians(ang), math.radians(tilt)
        cam.location = Vector(ctr) + Vector((-math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * 5.0
        cam.data.type = 'ORTHO'
        cam.data.ortho_scale = span
        cam.rotation_euler = (Vector(ctr) - cam.location).to_track_quat('-Z', 'Y').to_euler()
        scene.camera = cam
        scene.render.resolution_x = w
        scene.render.resolution_y = h
        fp = out_dir / f'{tag}_{vname}.png'
        scene.render.filepath = str(fp)
        print(f'[LeanAnatomy Render] {tag} -> {vname}', flush=True)
        bpy.ops.render.render(write_still=True)
        rendered.append((vname, fp))

    (out_dir / f'{tag}_体测数据.json').write_text(json.dumps(lm, ensure_ascii=False, indent=2), encoding='utf-8')
    try:
        _make_audit_sheet(tag, rendered, out_dir, lm)
    except Exception as exc:
        print(f'[LeanAnatomy] Sheet skipped in Blender Python ({exc}); compile with system Python', flush=True)
    print(f'[LeanAnatomy] Completed audit for {tag}: {lm}', flush=True)


if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if 'audit' in args:
        out_root = ROOT / 'deliverables' / '薄肌素体标定'
        if 'male' in args or ('female' not in args):
            _run_anatomy_audit('male', 1.7274, out_root, '男性薄肌素体', gnm_char='lin')
        if 'female' in args or ('male' not in args):
            _run_anatomy_audit('female', 1.5968, out_root, '女性紧致薄肌素体', gnm_char='chen')
    elif 'export_all' in args:
        # Export exact GNM-skull-aligned '薄肌' anatomical body meshes for all 6 students
        # (matches each character's exact GNM bare skull top so neck, clavicles & sloped shoulders align to the millimeter!)
        roster = [
            ('lin',  'male',   1.7274, 5.0),
            ('lu',   'male',   1.7570, 5.0),
            ('xu',   'male',   1.7045, 5.0),
            ('chen', 'female', 1.5968, 5.0),
            ('su',   'female', 1.6093, 5.0),
            ('zhou', 'female', 1.6251, 5.0),
        ]
        for cid, gdr, hm, cx in roster:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            out_npz = ROOT / 'artifacts' / f'{cid}-detail' / 'lean_body.npz'
            build_lean_body_mesh(
                name=f'解剖薄肌素体_{cid}',
                gender=gdr,
                target_height_m=hm,
                head_cx_mm=cx,
                subdiv_levels=1,
                export_npz_path=out_npz,
                hide_in_render=True,
                add_collision_mod=False,
            )
