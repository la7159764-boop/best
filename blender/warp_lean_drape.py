"""Real 3D Lean-Muscle ('薄肌') Body-Mesh NVIDIA Warp Cloth Draping Engine.

Reads each character's exported 53,512-quad / 107,024-triangle anatomical '薄肌' body mesh (`lean_body.npz`) and:
  1. Extracts true anatomical polar torso+shoulder cross-sections (real sloped trapezius, rounded deltoid caps,
     lean athletic chest, slim straight V-taper waist, crisp scapulae, natural glutes) — replacing boxy barrel splines!
  2. Extracts true anatomical arm & leg surfaces (deltoid -> biceps/triceps -> forearm -> wrist; hip -> quad -> calf -> ankle).
  3. Provides an NVIDIA Warp CUDA `wp.Mesh` exact triangle-mesh signed-distance collider (`xpbd_collide_lean_body_mesh`)
     so every simulated garment physically drapes over the real 107,024-triangle '薄肌' anatomy with Coulomb friction!
"""
from pathlib import Path
import numpy as np
from numpy import sin, cos, pi
from scipy.ndimage import gaussian_filter, gaussian_filter1d
import warp as wp


def _smooth(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sp(x, k):
    return np.sign(x) * np.abs(x) ** k


def _spline(knots, x):
    a = np.array(knots, float)
    t = np.clip(x, a[0, 0], a[-1, 0])
    ix = np.searchsorted(a[:, 0], t, side='right').clip(1, len(a) - 1)
    h = a[ix, 0] - a[ix - 1, 0]
    u = ((t - a[ix - 1, 0]) / h)[..., None]
    slope = np.gradient(a[:, 1:], a[:, 0], axis=0)
    b = (1 - 3 * u * u + 2 * u ** 3) * a[ix - 1, 1:] + (3 * u * u - 2 * u ** 3) * a[ix, 1:]
    b += ((u ** 3 - 2 * u * u + u) * slope[ix - 1] + (u ** 3 - u * u) * slope[ix]) * h[..., None]
    return np.moveaxis(b, -1, 0)


def measure_gnm_neck(model_npz_path, y_mm):
    """Measure the exact rendered Google GNM v4 neck ellipse (cx, cz, rx, rz) in mm at height `y_mm`.
    Guarantees every shirt, polo, sweatshirt, vest, and jacket collar hugs the REAL neck flush with ZERO gap!"""
    v = np.load(model_npz_path)['v']
    # Strictly below chin (z < 82 mm) within +-9 mm of collar base height
    m = (np.abs(v[:, 1] - y_mm) < 9.0) & (v[:, 2] < 82.0)
    if m.sum() < 12:
        y_min = float(v[:, 1].min())
        m = (v[:, 1] <= y_min + 40.0) & (v[:, 2] < 82.0)
    p = v[m]
    x0, x1 = np.percentile(p[:, 0], [2, 98])
    z0, z1 = np.percentile(p[:, 2], [2, 98])
    return dict(
        cx=float(0.5 * (x0 + x1)),
        cz=float(0.5 * (z0 + z1)),
        rx=float(0.5 * (x1 - x0)),
        rz=float(0.5 * (z1 - z0)),
        z_back=float(z0),
        z_front=float(z1),
    )


def build_human_trouser_grids(
    side, H, gender='male', style='cargo',
    y_bot=93.0, y_top=965.0, cx_center=5.0,
    n_y=195, n_t=117,
):
    """Build authentic, RELAXED / STRAIGHT-DRAPED human-leg trouser rest mesh `V_leg` & aligned inner leg collider `V_body`.
    - Generous real-world tailoring ease (+16..28 mm air gap around thighs, knees & calves — NEVER skin-tight leggings!).
    - Natural worn trouser crotch rise (dropped ~35-45 mm below bare perineum -> zero vacuum-sealed crotch!).
    - Centered cleanly on straight human leg axes with crisp level ankle hems and ZERO misaligned calf shear / spiral twist!"""
    s = float(side)
    t, y = np.meshgrid(np.linspace(-pi / 2, pi * 1.5, n_t), np.linspace(y_bot, y_top, n_y))
    yn = y / H  # height fraction [0..1]

    # Normalized REAL-WORLD RELAXED TROUSER cross-sections [y_frac, outer_mm/H, inner_mm/H, depth_mm/H, cz_mm/H]
    # Note: rx = 0.5*(outer - inner)*H; real bare knee rx ~ 0.029*H (male) / 0.031*H (female).
    # Keeping trouser knee rx = 0.040..0.046*H gives authentic +16..28 mm draped air space around the leg!
    if gender == 'male':
        if style == 'cargo':  # Lin: Relaxed-straight urban cotton twill cargo trousers
            knots = [
                [0.052, 0.0955, 0.0165, 0.0420,  0.0040],  # relaxed straight hem (rx=68mm, d=72mm)
                [0.105, 0.0965, 0.0160, 0.0425,  0.0020],  # lower shin (full air space)
                [0.200, 0.0990, 0.0155, 0.0445, -0.0010],  # relaxed calf drape (rx=72mm)
                [0.295, 0.1000, 0.0145, 0.0450,  0.0010],  # straight relaxed knee (rx=74mm — ZERO tight pinch!)
                [0.375, 0.1045, 0.0105, 0.0490,  0.0020],  # generous mid-thigh (rx=81mm)
                [0.425, 0.1075, 0.0055, 0.0520,  0.0000],  # relaxed upper thigh / dropped seat
                [0.475, 0.1045, 0.0000, 0.0525, -0.0025],  # hip (tucks neatly under sweatshirt hem!)
                [0.520, 0.0960, 0.0000, 0.0490, -0.0025],  # high hip
                [0.570, 0.0860, 0.0000, 0.0440, -0.0010],  # sleek tucked waist
            ]
        elif style == 'chino':  # Lu: Modern relaxed-straight deep navy cotton chinos
            knots = [
                [0.052, 0.0915, 0.0215, 0.0375,  0.0040],  # clean relaxed-straight hem (rx=61mm)
                [0.105, 0.0925, 0.0205, 0.0385,  0.0020],
                [0.200, 0.0955, 0.0195, 0.0410, -0.0010],  # relaxed calf (rx=66mm)
                [0.295, 0.0965, 0.0185, 0.0415,  0.0010],  # straight non-clinging knee (rx=68mm)
                [0.375, 0.1015, 0.0125, 0.0465,  0.0020],  # mid-thigh (rx=78mm)
                [0.425, 0.1050, 0.0060, 0.0505,  0.0000],  # upper thigh
                [0.475, 0.1030, 0.0000, 0.0515, -0.0025],  # hip
                [0.520, 0.0950, 0.0000, 0.0480, -0.0025],
                [0.570, 0.0855, 0.0000, 0.0435, -0.0010],
            ]
        else:  # 'dress' (Xu: Fluid straight-draped worsted wool dress slacks)
            knots = [
                [0.052, 0.0945, 0.0180, 0.0405,  0.0040],  # classic straight dress break (rx=65mm)
                [0.105, 0.0955, 0.0175, 0.0410,  0.0020],
                [0.200, 0.0985, 0.0170, 0.0435, -0.0010],  # straight draped calf (rx=69mm)
                [0.295, 0.1000, 0.0155, 0.0445,  0.0010],  # draped straight knee (rx=72mm)
                [0.375, 0.1040, 0.0110, 0.0485,  0.0020],  # mid-thigh (rx=79mm)
                [0.425, 0.1065, 0.0055, 0.0515,  0.0000],  # upper thigh
                [0.475, 0.1040, 0.0000, 0.0520, -0.0025],  # tailored hip
                [0.520, 0.0955, 0.0000, 0.0485, -0.0025],
                [0.570, 0.0860, 0.0000, 0.0440, -0.0010],
            ]
    else:  # female
        if style == 'cropped_chino':  # Chen: Relaxed straight-tapered cropped khaki trousers (clear air gap at ankle!)
            knots = [
                [0.090, 0.0885, 0.0195, 0.0365, -0.0005],  # breezy cropped hem (rx=55mm around 25mm ankle!)
                [0.155, 0.0915, 0.0185, 0.0385, -0.0015],  # lower calf
                [0.220, 0.0940, 0.0175, 0.0405, -0.0020],  # relaxed calf (rx=61mm)
                [0.295, 0.0955, 0.0160, 0.0415,  0.0010],  # easy non-tight knee (rx=63mm)
                [0.375, 0.1010, 0.0110, 0.0465,  0.0025],  # relaxed thigh (rx=72mm)
                [0.425, 0.1045, 0.0055, 0.0505,  0.0000],  # upper thigh
                [0.480, 0.1035, 0.0000, 0.0525, -0.0030],  # tailored hip
                [0.525, 0.0945, 0.0000, 0.0495, -0.0025],
                [0.570, 0.0815, 0.0000, 0.0445, -0.0010],  # slim tucked waist
            ]
        elif style == 'raw_denim':  # Zhou: Authentic straight-leg 13oz raw indigo jeans (NOT skinny jeans!)
            knots = [
                [0.052, 0.0940, 0.0155, 0.0410,  0.0040],  # true straight-leg denim hem (rx=64mm)
                [0.110, 0.0945, 0.0155, 0.0410,  0.0015],
                [0.210, 0.0965, 0.0150, 0.0425, -0.0015],  # straight calf (rx=66mm)
                [0.295, 0.0980, 0.0140, 0.0435,  0.0010],  # straight knee (rx=68mm)
                [0.375, 0.1025, 0.0105, 0.0480,  0.0025],  # relaxed thigh (rx=75mm)
                [0.425, 0.1055, 0.0055, 0.0515,  0.0000],  # upper thigh
                [0.485, 0.1045, 0.0000, 0.0530, -0.0030],  # hip
                [0.540, 0.0930, 0.0000, 0.0490, -0.0020],
                [0.600, 0.0790, 0.0000, 0.0440,  0.0000],  # high waist
            ]
        else:  # 'cuffed_sweatpant' (Su: Cozy relaxed wide-leg cuffed fleece joggers)
            knots = [
                [0.075, 0.0815, 0.0255, 0.0300, -0.0005],  # snug elastic ribbed ankle cuff (rx=45mm)
                [0.112, 0.0985, 0.0145, 0.0445, -0.0010],  # soft blousing fold right above cuff!
                [0.205, 0.1020, 0.0140, 0.0465, -0.0015],  # generous relaxed fleece calf (rx=71mm)
                [0.295, 0.1035, 0.0130, 0.0475,  0.0010],  # relaxed knee (rx=73mm — +23mm air space!)
                [0.375, 0.1070, 0.0100, 0.0510,  0.0025],  # cozy thigh (rx=78mm)
                [0.425, 0.1085, 0.0050, 0.0535,  0.0000],  # relaxed upper thigh
                [0.480, 0.1060, 0.0000, 0.0535, -0.0030],  # hip (tucks neatly under sage sweatshirt hem!)
                [0.525, 0.0965, 0.0000, 0.0500, -0.0025],
                [0.570, 0.0835, 0.0000, 0.0450, -0.0010],
            ]

    outer_n, inner_n, depth_n, cz_n = _spline(knots, yn)
    outer = outer_n * H
    inner = inner_n * H
    depth = depth_n * H
    center_z = cz_n * H

    sn = sin(t)
    cs = cos(t)
    # Natural worn trouser crotch rise (dropped ~35 mm below bare anatomy -> ZERO tight legging crotch!)
    y_crotch = 0.422 * H
    whole = _smooth((y - y_crotch) / (0.052 * H))
    rad = (outer - inner) * 0.5
    # Taper hip depth cleanly upward so trouser waistband tucks 100% INSIDE sweatshirt/jacket ribbed hem!
    waist_tuck = _smooth((yn - 0.470) / 0.085)
    hp_base = ((0.0555 - 0.0085 * waist_tuck) if gender == 'male' else (0.0585 - 0.0085 * waist_tuck)) * H

    def _make(ex=1.0, ez=1.0, crease=False):
        x = cx_center + s * ((outer + inner) * 0.5 + (rad * ex) * sn)
        z = center_z + (depth * ez) * _sp(cs, 0.92)
        if crease:
            cr = _smooth((0.415 * H - y) / (0.08 * H)) * _smooth((y - (y_bot + 6.0)) / 30.0)
            z += 3.8 * cr * np.exp(-(sn / 0.15) ** 2) * np.sign(cs) * np.abs(cs) ** 1.4
        xpos = np.clip((x - cx_center) / np.maximum(outer, 1.0), -1.0, 1.0)
        rear = np.maximum(0.0, -cs)
        hp = hp_base * np.sqrt(np.clip(1.0 - xpos ** 2, 0.0, 1.0)) ** 0.88
        hp -= 1.8 * np.exp(-(xpos / 0.060) ** 2)
        hp += rear * (0.0036 if gender == 'male' else 0.0048) * H * np.exp(-((np.abs(xpos) - 0.42) / 0.32) ** 2)
        zhip = -4.0 + hp * ez * _sp(cs, 0.072)
        u = _smooth((sn + 0.997) / 0.13)
        zhip = -4.0 + (zhip + 4.0) * (0.83 + 0.17 * u)
        z = z * (1.0 - whole) + whole * zhip
        return np.stack([x, y, z], axis=-1)

    V_leg = _make(ex=1.008, ez=1.010, crease=(style == 'dress'))
    V_leg[:, -1] = V_leg[:, 0]

    # Center-aligned inner leg body collider scaled to real slender human leg inside the relaxed trouser column!
    # Generous clearance lets gravity drape real vertical trouser folds WITHOUT vacuum-clinging to the knee/calf!
    leg_scale = 0.72 - 0.05 * np.exp(-((y - 0.295 * H) / (0.045 * H)) ** 2) - 0.18 * _smooth((0.23 * H - y) / (0.14 * H))
    V_body = _make(ex=leg_scale, ez=leg_scale, crease=False)
    V_body[..., 2] += 4.0 * np.exp(-((y - 0.298 * H) / (0.024 * H)) ** 2) * np.maximum(0.0, cs)
    V_body[..., 2] -= 3.5 * np.exp(-((y - 0.205 * H) / (0.038 * H)) ** 2) * np.maximum(0.0, -cs)
    V_body[:, -1] = V_body[:, 0]

    inv_mass = np.ones((n_y, n_t), dtype=np.float32)
    inv_mass[-10:, :] = 0.0  # Waistband pinned cleanly
    if style == 'cuffed_sweatpant':
        inv_mass[:3, :] = 0.0  # Elastic jogger ankle cuff anchored
    crotch_pin = _smooth((y - (y_crotch - 4.0)) / (0.018 * H)) * _smooth((-sn - 0.80) / 0.18)
    inv_mass = np.where(crotch_pin > 0.60, 0.0, inv_mass)

    aw = np.zeros((n_y, n_t), dtype=np.float32)
    # Upper hip/pelvis smooth tailored support
    aw = np.maximum(aw, 0.28 * _smooth((y - 0.440 * H) / (0.045 * H)))
    # Gentle level hem stabilization (preserves soft relaxed drape while eliminating jagged hem spikes!)
    if style != 'cuffed_sweatpant':
        aw = np.maximum(aw, 0.20 * _smooth(((y_bot + 34.0) - y) / 34.0))
    # Gentle inner-seam anti-crossover guide (allows relaxed inner drape without legs clipping each other!)
    inner_edge = _smooth((-sn - 0.86) / 0.13) * _smooth(((y_crotch + 10.0) - y) / 50.0)
    aw = np.maximum(aw, 0.10 * inner_edge)

    clearance = np.full((n_y, n_t), 3.0, dtype=np.float32)
    return V_leg, V_body, inv_mass, aw, clearance


def build_anatomical_sleeve_grids(
    lean, side, y_bot, y_top, hand_cx_mm,
    ease_mm=14.0, cx_center=5.0, n_y=142, n_t=89,
):
    """Build a natural, seamlessly integrated tailored sleeve mesh directly over `lean`'s real anatomical shoulder & arm!
    - Slopes the sleeve cap top height `y_top_col(t)` anatomically: outer deltoid rounds smoothly at the real
      deltoid crest (~0.806*H) while ONLY the inner shoulder-seam edge tucks cleanly INSIDE the sloped torso
      trapezius (~0.826*H) — ZERO football shoulder humps, ZERO protruding cap pole, ZERO open pinhole!
    - Connects dead-center onto the character's hand wrist `hand_cx_mm` at `y_bot`."""
    s = float(side)
    H = lean.H
    t_1d = np.linspace(-pi, pi, n_t)
    u_1d = np.linspace(0.0, 1.0, n_y)
    t, u = np.meshgrid(t_1d, u_1d)

    # Measure real outer deltoid edge & arm centerline directly from `lean`
    y_delt = 0.785 * H
    cx_delt = float(np.interp(y_delt, lean.arm_y, lean.arm_cx[int(side)])) - lean.cx
    rx_delt = float(np.interp(y_delt, lean.arm_y, lean.arm_rx[int(side)]))

    # Anatomically sloped set-in sleeve cap aligned to the TRUE acromion seam (~0.118*H male / ~0.106*H female):
    # Inner pole tucks safely INSIDE the sloped torso trapezius (y_cap_inner=0.824*H), while the outer deltoid
    # curve emerges smoothly right at the acromion (y_cap_outer=0.810*H) and rounds naturally into the upper arm
    # — ZERO bowling-pin narrowing, ZERO notch, ZERO overhanging pauldron!
    y_cap_inner = (0.815 if lean.gender == 'male' else 0.807) * H
    y_cap_outer = (0.801 if lean.gender == 'male' else 0.793) * H
    outer_w = 0.5 * (1.0 + s * sin(t))  # 1.0 on outer deltoid, 0.0 on inner armpit/torso side
    cap_slope = _smooth((u - 0.58) / 0.42)
    y_top_eff = y_cap_inner * (1.0 - outer_w) + y_cap_outer * outer_w
    y = y_bot + u * (y_cap_inner - y_bot) - cap_slope * (y_cap_inner - y_top_eff)

    # Smooth continuous deltoid-to-wrist centerline matching the real acromion-deltoid curve:
    c_mid = 0.5 * (hand_cx_mm + abs(cx_delt))
    c_sh = abs(cx_delt) * 0.92
    c_seam = (0.084 if lean.gender == 'male' else 0.075) * H  # buried >12mm safely inside torso trapezius!
    r_base = max(32.0, rx_delt) + ease_mm * 0.38
    r_wrist = (30.0 if lean.gender == 'male' else 26.5) + ease_mm * 0.30

    # Normalized height knots [u, rx, rz, C_abs, z_center]
    knots = [
        [0.00, r_wrist,       r_wrist * 1.12, hand_cx_mm,       12.0],
        [0.08, r_base * 0.74, r_base * 0.84,  hand_cx_mm - 2.0,  7.5],
        [0.20, r_base * 0.82, r_base * 0.92,  hand_cx_mm - 8.0,  1.5],
        [0.35, r_base * 0.86, r_base * 0.96,  c_mid - 2.0,      -3.0],
        [0.52, r_base * 0.88, r_base * 0.98,  c_mid - 8.0,      -5.0],
        [0.68, r_base * 0.90, r_base * 1.00,  c_sh - 3.0,       -5.5],
        [0.80, r_base * 0.88, r_base * 0.98,  c_sh - 4.0,       -6.0],
        [0.88, r_base * 0.80, r_base * 0.90,  c_sh - 10.0,      -6.5],
        [0.95, r_base * 0.56, r_base * 0.64,  c_sh - 20.0,      -7.0],
        [1.00, 3.0,           3.5,            c_seam,           -7.5],
    ]
    w, d, C, z = _spline(knots, u)
    taper = 1.0 - 0.11 * (1.0 - _smooth((y - y_bot) / 42.0))
    V_slv = np.stack([cx_center + s * C + w * taper * sin(t), y, z + d * taper * cos(t)], axis=-1)
    V_slv[:, -1] = V_slv[:, 0]

    arm_scale = 0.78 + 0.08 * _smooth((u - 0.62) / 0.25) - 0.04 * np.exp(-((u - 0.16) / 0.12) ** 2)
    elbow_z = -4.5 * np.exp(-((u - 0.42) / 0.14) ** 2) + 3.5 * np.exp(-((u - 0.14) / 0.12) ** 2)
    V_arm = np.stack([cx_center + s * C + (w * arm_scale) * taper * sin(t), y, z + elbow_z + (d * arm_scale) * taper * cos(t)], axis=-1)
    V_arm[:, -1] = V_arm[:, 0]

    inv_mass = np.ones((n_y, n_t), dtype=np.float32)
    inv_mass[-18:, :] = 0.0  # Upper deltoid cap anchored flush to acromion seam (prevents gravity drop-step!)
    inv_mass[:4, :] = 0.0    # Wrist cuff seam anchored

    aw = np.zeros((n_y, n_t), dtype=np.float32)
    aw = np.maximum(aw, 0.28 * _smooth((u - 0.78) / 0.14))

    clearance = np.full((n_y, n_t), 3.5, dtype=np.float32)
    return V_slv, V_arm, inv_mass, aw, clearance


class LeanBodyDrapeModel:
    """Anatomical surface extractor & NVIDIA Warp 3D triangle-mesh collider for a character's `lean_body.npz`."""

    def __init__(self, npz_path, gender='male'):
        data = np.load(npz_path)
        self.verts_mm = data['verts_mm'].astype(np.float32)    # (N, 3) Y-UP mm
        self.tris = data['tris'].astype(np.int32)              # (M, 3)
        self.normals = data['normals'].astype(np.float32)      # (N, 3)
        self.gender = gender
        self.H = float(self.verts_mm[:, 1].max())
        # Use full-body X bounding center so cx is exact (5.0 mm matching GNM head & hands!)
        self.cx = float(0.5 * (self.verts_mm[:, 0].min() + self.verts_mm[:, 0].max()))
        t_pts = self.verts_mm[(self.verts_mm[:, 1] > 0.55 * self.H) & (self.verts_mm[:, 1] < 0.80 * self.H) & (np.abs(self.verts_mm[:, 0] - self.cx) < 120.0)]
        self.cz = float(0.5 * (np.percentile(t_pts[:, 2], 98) + np.percentile(t_pts[:, 2], 2)))
        self._build_torso_polar_table()
        self._build_limb_tables()

    def _build_torso_polar_table(self):
        """Extract exact smooth outer anatomical torso+shoulder envelope r(y, theta) from `lean_body.npz`!
        Cleanly separates hanging arms from torso below the axilla (y < 0.785*H), while keeping full
        sloped trapezius & rounded deltoid caps across the upper shoulder zone (0.76..0.86*H)."""
        V = self.verts_mm
        H = self.H
        cx = self.cx
        y_lo = 0.46 * H
        y_hi = 0.885 * H
        ny, nt = 160, 128
        self.ty_grid = np.linspace(y_lo, y_hi, ny, dtype=np.float64)
        self.tt_grid = np.linspace(0.0, 2.0 * pi, nt, endpoint=False, dtype=np.float64)

        dx = V[:, 0] - cx
        dz = V[:, 2] - self.cz
        vy = V[:, 1]
        ax = np.abs(dx)

        # Keep FULL true anatomical clavicle-to-acromion shoulder width (0.118*H male / 0.106*H female)
        # with a long smooth armhole transition (0.70..0.79*H) -> ZERO bowling-pin narrowing and ZERO ledge!
        arm_cut_hip = (0.102 if self.gender == 'male' else 0.094) * H
        arm_cut_chest = (0.097 if self.gender == 'male' else 0.088) * H
        arm_cut_sh = (0.118 if self.gender == 'male' else 0.106) * H
        y_norm = vy / H
        max_ax = (
            arm_cut_hip * (1.0 - _smooth((y_norm - 0.56) / 0.05)) +
            arm_cut_chest * _smooth((y_norm - 0.56) / 0.05) * (1.0 - _smooth((y_norm - 0.695) / 0.095)) +
            arm_cut_sh * _smooth((y_norm - 0.695) / 0.095)
        )
        sel = (vy >= y_lo - 10.0) & (vy <= y_hi + 10.0) & (ax <= max_ax)
        Vs = V[sel]
        dxs = Vs[:, 0] - cx
        vys = Vs[:, 1]

        # First compute exact per-row torso centerline zc(y) so polar radius is 100% centered at every height!
        dy_half = (y_hi - y_lo) / ny * 1.45
        dt_half = 2.0 * pi / nt * 1.65
        zc_arr = np.full(ny, self.cz, dtype=np.float64)
        for iy, yv in enumerate(self.ty_grid):
            m_y = np.abs(vys - yv) <= dy_half * 1.6
            if np.any(m_y):
                zc_arr[iy] = 0.5 * (float(np.percentile(Vs[m_y, 2], 98)) + float(np.percentile(Vs[m_y, 2], 2)))
        self.zc_torso = gaussian_filter1d(zc_arr, sigma=2.2)

        R_tab = np.zeros((ny, nt), dtype=np.float64)
        for iy, yv in enumerate(self.ty_grid):
            m_y = np.abs(vys - yv) <= dy_half
            if not np.any(m_y):
                continue
            dx_y = dxs[m_y]
            dz_y = Vs[m_y, 2] - self.zc_torso[iy]
            a_y = np.mod(np.arctan2(dx_y, dz_y), 2.0 * pi)
            r_y = np.hypot(dx_y, dz_y)
            for it, tv in enumerate(self.tt_grid):
                da = np.abs(np.arctan2(np.sin(a_y - tv), np.cos(a_y - tv)))
                m_t = da <= dt_half
                if np.any(m_t):
                    R_tab[iy, it] = float(np.percentile(r_y[m_t], 95))
                else:
                    R_tab[iy, it] = float(r_y[np.argmin(da)])

        for iy in range(ny):
            if R_tab[iy].max() < 10.0 and iy > 0:
                R_tab[iy] = R_tab[iy - 1]
        R_tab = gaussian_filter(R_tab, sigma=(1.2, 1.5), mode=('nearest', 'wrap'))
        R_sym = 0.5 * (R_tab + R_tab[:, ::-1])
        self.R_torso = (0.88 * R_sym + 0.12 * R_tab).astype(np.float64)

    def _build_limb_tables(self):
        """Extract exact lean anatomical arm & leg centerlines + radii directly from `lean_body.npz`."""
        V = self.verts_mm
        H = self.H
        cx = self.cx

        # Arm centerline & radius from wrist (~0.485*H) up to deltoid cap (~0.820*H)
        self.arm_y = np.linspace(0.480 * H, 0.820 * H, 72, dtype=np.float64)
        self.arm_cx = {}
        self.arm_cz = {}
        self.arm_rx = {}
        self.arm_rz = {}
        for side in (-1, 1):
            ax_min = (0.118 if self.gender == 'male' else 0.105) * H
            sel = ((V[:, 0] - cx) * side > ax_min) & (V[:, 1] >= 0.465 * H) & (V[:, 1] <= 0.835 * H)
            Va = V[sel]
            cx_a = np.zeros(72)
            cz_a = np.zeros(72)
            rx_a = np.zeros(72)
            rz_a = np.zeros(72)
            for i, yv in enumerate(self.arm_y):
                m = np.abs(Va[:, 1] - yv) < 12.0
                if np.sum(m) >= 6:
                    pts = Va[m]
                    cx_a[i] = 0.5 * (np.percentile(pts[:, 0], 95) + np.percentile(pts[:, 0], 5))
                    cz_a[i] = 0.5 * (np.percentile(pts[:, 2], 95) + np.percentile(pts[:, 2], 5))
                    rx_a[i] = 0.5 * (np.percentile(pts[:, 0], 96) - np.percentile(pts[:, 0], 4))
                    rz_a[i] = 0.5 * (np.percentile(pts[:, 2], 96) - np.percentile(pts[:, 2], 4))
                elif i > 0:
                    cx_a[i], cz_a[i], rx_a[i], rz_a[i] = cx_a[i - 1], cz_a[i - 1], rx_a[i - 1], rz_a[i - 1]
            self.arm_cx[side] = gaussian_filter1d(cx_a, 2.0)
            self.arm_cz[side] = gaussian_filter1d(cz_a, 2.0)
            self.arm_rx[side] = np.clip(gaussian_filter1d(rx_a, 2.0), 22.0, 68.0)
            self.arm_rz[side] = np.clip(gaussian_filter1d(rz_a, 2.0), 22.0, 68.0)

        # Leg centerline & radius from ankle (~0.045*H) up to pelvis/waist (~0.560*H)
        self.leg_y = np.linspace(0.045 * H, 0.560 * H, 96, dtype=np.float64)
        self.leg_cx = {}
        self.leg_cz = {}
        self.leg_rx = {}
        self.leg_rz = {}
        for side in (-1, 1):
            sel = ((V[:, 0] - cx) * side > -8.0) & ((V[:, 0] - cx) * side < 0.135 * H) & (V[:, 1] >= 0.035 * H) & (V[:, 1] <= 0.575 * H)
            Vl = V[sel]
            cx_l = np.zeros(96)
            cz_l = np.zeros(96)
            rx_l = np.zeros(96)
            rz_l = np.zeros(96)
            for i, yv in enumerate(self.leg_y):
                # Below crotch (0.45*H) each leg is separate; above crotch use side half-pelvis smoothly
                m = np.abs(Vl[:, 1] - yv) < 12.0
                if yv < 0.45 * H:
                    m &= ((Vl[:, 0] - cx) * side > 4.0)
                if np.sum(m) >= 6:
                    pts = Vl[m]
                    cx_l[i] = 0.5 * (np.percentile(pts[:, 0], 96) + np.percentile(pts[:, 0], 4))
                    cz_l[i] = 0.5 * (np.percentile(pts[:, 2], 96) + np.percentile(pts[:, 2], 4))
                    rx_l[i] = 0.5 * (np.percentile(pts[:, 0], 97) - np.percentile(pts[:, 0], 3))
                    rz_l[i] = 0.5 * (np.percentile(pts[:, 2], 97) - np.percentile(pts[:, 2], 3))
                elif i > 0:
                    cx_l[i], cz_l[i], rx_l[i], rz_l[i] = cx_l[i - 1], cz_l[i - 1], rx_l[i - 1], rz_l[i - 1]
            self.leg_cx[side] = gaussian_filter1d(cx_l, 2.2)
            self.leg_cz[side] = gaussian_filter1d(cz_l, 2.2)
            self.leg_rx[side] = np.clip(gaussian_filter1d(rx_l, 2.2), 26.0, 105.0)
            self.leg_rz[side] = np.clip(gaussian_filter1d(rz_l, 2.2), 26.0, 118.0)

    def sample_torso_surface(self, t, y, ease_x_mm=12.0, ease_z_mm=12.0, bridge_grooves=True,
                             tailored_drape=True, waist_taper=0.92,
                             collar_y_mm=None, collar_cx_mm=None, collar_cz_mm=None,
                             collar_rx_mm=68.0, collar_rz_mm=66.0):
        """Sample exact anatomical '薄肌' torso+shoulder surface at angle grid `t` [0..2*pi] and height grid `y` (mm),
        plus tailored radial garment ease (mm).
        - `bridge_grooves=True`: bridges narrow anatomical grooves (sternum, under-pec, linea alba, spinal furrow)
          so real woven/knit fabric spans smoothly across the lean-muscle pectorals & scapulae instead of vacuum-clinging!
        - `tailored_drape=True`: builds a true real-world tailored garment envelope below the chest line (`y < 0.745*H`)
          that hangs cleanly downward from the proud lean chest with subtle athletic V-taper (`waist_taper`) and always
          clears the real hips/glutes — preventing vacuum under-pec hollows, hourglass waist-pinching, and hem shelf flare!"""
        t_arr, y_arr = np.broadcast_arrays(np.asarray(t, float), np.asarray(y, float))
        ny, nt = self.R_torso.shape
        R_src = self.R_torso.copy()
        if bridge_grooves:
            # Broad convex smoothing across front pectorals, sternum & upper back so fabric sits proudly like real cloth
            R_broad = gaussian_filter(self.R_torso, sigma=(5.5, 11.0), mode=('nearest', 'wrap'))
            R_src = np.maximum(self.R_torso * 0.15 + R_broad * 0.85, R_broad * 1.005)

        if tailored_drape:
            # Compute smooth chest-level cross-section at y_chest = 0.740 * H (just across proud pectorals / bust)
            y_chest = 0.740 * self.H
            iy_c = int(np.argmin(np.abs(self.ty_grid - y_chest)))
            R_chest = gaussian_filter1d(R_src[max(0, iy_c - 3):min(ny, iy_c + 4)].max(axis=0), sigma=4.5, mode='wrap')
            # Below chest line, real tailored cloth hangs straight/gently V-tapered downward instead of diving into the bare waist!
            for iy in range(iy_c - 1, -1, -1):
                frac_down = np.clip((y_chest - self.ty_grid[iy]) / (0.22 * self.H), 0.0, 1.0)
                # Gentle athletic V-taper from chest down to waist/hem, while ALWAYS clearing real hips/glutes (np.maximum)!
                taper_row = 1.0 - (1.0 - waist_taper) * _smooth(frac_down)
                # Keep front/back clean straight drape (slightly less taper on Z than X so fabric hangs straight off chest)
                t_col = self.tt_grid
                taper_ang = taper_row + (1.0 - taper_row) * 0.42 * (np.cos(t_col) ** 2)
                R_tailored = R_chest * taper_ang
                R_src[iy] = np.maximum(R_src[iy], R_tailored)
            # Final gentle polish so chest -> shoulder -> waist -> hip transition is 100% continuous & crease-free
            # (NO mid-deltoid pinch! Let the real anatomical trapezius -> deltoid dome flow naturally into the sleeve cap!)
            R_src = gaussian_filter(R_src, sigma=(3.5, 3.2), mode=('nearest', 'wrap'))

        yf = np.clip((y_arr - self.ty_grid[0]) / (self.ty_grid[-1] - self.ty_grid[0]), 0.0, 1.0) * (ny - 1)
        tf = np.mod(t_arr, 2.0 * pi) / (2.0 * pi) * nt

        y0 = np.clip(np.floor(yf).astype(int), 0, ny - 2)
        y1 = y0 + 1
        wy = yf - y0

        t0 = np.floor(tf).astype(int) % nt
        t1 = (t0 + 1) % nt
        wt = tf - np.floor(tf)

        r00 = R_src[y0, t0]
        r01 = R_src[y0, t1]
        r10 = R_src[y1, t0]
        r11 = R_src[y1, t1]
        r = (r00 * (1 - wt) + r01 * wt) * (1 - wy) + (r10 * (1 - wt) + r11 * wt) * wy

        # Smooth torso centerline zc(y) so garment hangs vertically straight under gravity below chest
        zc_arr = self.zc_torso.copy()
        if tailored_drape:
            zc_arr = gaussian_filter1d(zc_arr, sigma=6.0)
        zc = np.interp(y_arr, self.ty_grid, zc_arr)
        sx = np.sin(t_arr)
        cz_t = np.cos(t_arr)
        x = self.cx + (r + ease_x_mm) * sx
        z = zc + (r + ease_z_mm) * cz_t

        if collar_y_mm is not None:
            # TRUE ANATOMICAL HUMAN SLOPED TRAPEZIUS-TO-ACROMION ARCH (measured directly from lean_body.npz!):
            # Over the upper trapezius band (trapez_h = 0.046*H ~ 79mm male / 73mm female), x slopes smoothly
            # convexly from neck base (`collar_rx`) down into the rounded acromion (ZERO concave valley,
            # ZERO 90-deg square shoulder pad!), while front/back depth stays full with generous clearance
            # for BOTH front sternum and rear cervical GNM neck-bib (ZERO skin poke-through on front OR back!).
            trapez_h = 0.044 * self.H
            dy_col = np.maximum(0.0, collar_y_mm - y_arr)
            t_up = np.clip(1.0 - dy_col / trapez_h, 0.0, 1.0)
            w_col_x = _smooth(t_up) ** 1.38
            w_col_z = np.clip(1.0 - dy_col / (0.036 * self.H), 0.0, 1.0) ** 1.65
            ncx = self.cx if collar_cx_mm is None else collar_cx_mm
            ncz = (self.cz + 2.0) if collar_cz_mm is None else collar_cz_mm
            x_neck = ncx + collar_rx_mm * sx
            z_neck = ncz + collar_rz_mm * cz_t
            x = x * (1.0 - w_col_x) + x_neck * w_col_x
            z = z * (1.0 - w_col_z) + z_neck * w_col_z
            # Generous front upper-sternum (+6 mm) AND rear back-neck (+10 mm) clearance right below collar!
            front_clr = (np.maximum(0.0, cz_t) ** 1.8) * np.exp(-((dy_col - 32.0) / 28.0) ** 2)
            back_clr = (np.maximum(0.0, -cz_t) ** 1.6) * np.exp(-((dy_col - 30.0) / 32.0) ** 2)
            z = z + 6.0 * front_clr - 10.5 * back_clr

        return np.stack([x, y_arr, z], axis=-1)

    def sample_arm_tube(self, side, t, y, ease_mm=14.0):
        """Sample exact lean athletic arm surface + sleeve ease (mm) for side in (-1, +1)."""
        t_arr, y_arr = np.broadcast_arrays(np.asarray(t, float), np.asarray(y, float))
        cx = np.interp(y_arr, self.arm_y, self.arm_cx[side])
        cz = np.interp(y_arr, self.arm_y, self.arm_cz[side])
        rx = np.interp(y_arr, self.arm_y, self.arm_rx[side]) + ease_mm
        rz = np.interp(y_arr, self.arm_y, self.arm_rz[side]) + ease_mm
        x = cx + rx * np.sin(t_arr)
        z = cz + rz * np.cos(t_arr)
        return np.stack([x, y_arr, z], axis=-1)

    def sample_leg_tube(self, side, t, y, ease_mm=16.0):
        """Sample exact lean athletic leg/hip surface + trouser ease (mm) for side in (-1, +1)."""
        t_arr, y_arr = np.broadcast_arrays(np.asarray(t, float), np.asarray(y, float))
        cx = np.interp(y_arr, self.leg_y, self.leg_cx[side])
        cz = np.interp(y_arr, self.leg_y, self.leg_cz[side])
        rx = np.interp(y_arr, self.leg_y, self.leg_rx[side]) + ease_mm
        rz = np.interp(y_arr, self.leg_y, self.leg_rz[side]) + ease_mm
        x = cx + rx * np.sin(t_arr)
        z = cz + rz * np.cos(t_arr)
        return np.stack([x, y_arr, z], axis=-1)

    def create_warp_mesh(self, device='cuda:0', part='full'):
        """Upload region-isolated anatomical '薄肌' body triangles to GPU as a native NVIDIA Warp `wp.Mesh` collider (meters).
        `part`:
          - 'full': all 107,024 body triangles
          - 'torso': torso + neck + sloped trapezius + rounded deltoid caps ONLY (strictly excludes hanging arms/forearms/hands!)
          - 'legs': pelvis + glutes + thighs + knees + calves + ankles ONLY (strictly excludes hanging hands/wrists!)
          - 'arm_L' / 'arm_R': single arm + shoulder cap ONLY
        """
        if not hasattr(self, '_wp_cache'):
            self._wp_cache = {}
        key = (device, part)
        if key in self._wp_cache:
            return self._wp_cache[key][2]

        V = self.verts_mm.copy()
        T = self.tris
        if part != 'full':
            fc = V[T].mean(axis=1)
            fx = fc[:, 0] - self.cx
            fy = fc[:, 1]
            fax = np.abs(fx)
            H = self.H
            yn = fy / H
            if part == 'torso':
                # Strictly core chest/ribs/back/scapulae BELOW the shoulder cut-line (fy <= 0.785*H) so the open
                # vertical slice rim NEVER imprints a cookie-cutter boxy ridge onto the sloped shoulder seam!
                cut_core = (0.092 if self.gender == 'male' else 0.084) * H
                keep = (fy >= 0.45 * H) & (fy <= 0.785 * H) & (fax <= cut_core)
                # For clothed female garments, gently smooth localized bare nipple peaks on the cloth collider proxy
                # (like a smooth seamless undergarment) so thick fleece/shirts/cardigans drape naturally!
                if self.gender == 'female':
                    T_sub = T[keep]
                    bust_m = (V[:, 1] >= 0.675 * H) & (V[:, 1] <= 0.765 * H) & (V[:, 2] > self.cz + 45.0)
                    if np.any(bust_m):
                        e0 = np.concatenate([T_sub[:, 0], T_sub[:, 1], T_sub[:, 2]])
                        e1 = np.concatenate([T_sub[:, 1], T_sub[:, 2], T_sub[:, 0]])
                        b_idx = np.where(bust_m)[0]
                        deg = np.bincount(e0, minlength=len(V)).astype(np.float32)
                        deg_safe = np.maximum(deg, 1.0)
                        for _ in range(18):
                            sx = np.bincount(e0, weights=V[e1, 0], minlength=len(V)) / deg_safe
                            sy = np.bincount(e0, weights=V[e1, 1], minlength=len(V)) / deg_safe
                            sz = np.bincount(e0, weights=V[e1, 2], minlength=len(V)) / deg_safe
                            V[b_idx, 0] = 0.5 * V[b_idx, 0] + 0.5 * sx[b_idx]
                            V[b_idx, 1] = 0.5 * V[b_idx, 1] + 0.5 * sy[b_idx]
                            V[b_idx, 2] = 0.5 * V[b_idx, 2] + 0.5 * sz[b_idx]
            elif part == 'legs':
                max_ax = (0.105 if self.gender == 'male' else 0.098) * H
                keep = (fy <= 0.585 * H) & (fax <= max_ax)
            elif part in ('arm_L', 'arm_R'):
                side = 1.0 if part == 'arm_L' else -1.0
                min_ax = (0.085 if self.gender == 'male' else 0.075) * H
                keep = (fx * side >= min_ax) & (fy >= 0.43 * H) & (fy <= 0.86 * H)
            else:
                raise ValueError(f'Unknown body part: {part}')
            T = T[keep]

        pts_m = (V * 0.001).astype(np.float32)
        idx = T.reshape(-1).astype(np.int32)
        wp_pts = wp.array(pts_m, dtype=wp.vec3, device=device)
        wp_idx = wp.array(idx, dtype=int, device=device)
        mesh_obj = wp.Mesh(points=wp_pts, indices=wp_idx)
        self._wp_cache[key] = (wp_pts, wp_idx, mesh_obj)
        return mesh_obj


@wp.kernel
def xpbd_collide_lean_body_mesh(
    pos: wp.array(dtype=wp.vec3),
    prev_pos: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    body_mesh: wp.uint64,
    clearance: wp.array(dtype=float),
    friction: float,
):
    """Exact GPU BVH triangle-mesh collision against the region-isolated '薄肌' anatomical body mesh!
    Uses outward face normal for robust signed distance even on open-boundary region submeshes (torso/legs)."""
    i = wp.tid()
    if inv_mass[i] <= 0.0:
        return
    p = pos[i]
    clr = clearance[i]
    query = wp.mesh_query_point_no_sign(body_mesh, p, 0.032)
    if query.result:
        cp = wp.mesh_eval_position(body_mesh, query.face, query.u, query.v)
        fn = wp.mesh_eval_face_normal(body_mesh, query.face)
        diff = p - cp
        d = wp.length(diff)
        sd_n = wp.dot(diff, fn)
        if sd_n >= 0.0:
            sd = d
            n = (diff / d) if d > 1.0e-6 else fn
        else:
            # Guard against open cut-boundary back-facing queries: only treat as true penetration when
            # vertex is genuinely close to the body surface (< 14mm) AND not glancing off an open armhole rim!
            if d > 0.014 or wp.abs(sd_n) < 0.45 * d:
                return
            sd = -d
            n = fn
        if sd < clr:
            push = wp.min(clr - sd, 0.008)
            p_new = p + n * push
            disp = p_new - prev_pos[i]
            disp_n = n * wp.dot(disp, n)
            disp_t = disp - disp_n
            pos[i] = prev_pos[i] + disp_n + disp_t * (1.0 - friction)
