"""3D Articulated SDF Engine: Cozy Ginger Tabby Cat Eating From a Ceramic Bowl.

Combines static background G-buffer caching with analytical bounding-sphere
culling for the moving 3D articulated cat (head dip, chewing jaw, happy blinking
eyelids, twitching ears, swaying curved tail, and volumetric window sunbeam).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from genesis_llm.causal_4d import _smoothstep, fbm_2d, value_noise_2d
from genesis_llm.utils import load_ui_font
from genesis_llm.video_studio import write_mp4


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    if k <= 1e-6:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def _sd_ellipsoid(p: np.ndarray, center: tuple[float, float, float], radii: tuple[float, float, float]) -> np.ndarray:
    q = p - np.array(center, dtype=np.float32)
    r = np.array(radii, dtype=np.float32)
    k0 = np.linalg.norm(q / r, axis=-1)
    k1 = np.linalg.norm(q / (r * r), axis=-1)
    return np.where(k1 > 1e-6, k0 * (k0 - 1.0) / k1, -min(radii))


def _sd_capsule(
    p: np.ndarray,
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    r_a: float,
    r_b: float,
) -> np.ndarray:
    pa = p - np.array(a, dtype=np.float32)
    ba = np.array(b, dtype=np.float32) - np.array(a, dtype=np.float32)
    ba_dot = max(1e-6, float(np.dot(ba, ba)))
    h = np.clip(np.sum(pa * ba, axis=-1) / ba_dot, 0.0, 1.0)
    rad = r_a + (r_b - r_a) * h
    return np.linalg.norm(pa - ba * h[..., None], axis=-1) - rad


def _rot_y(p: np.ndarray, rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.stack([p[..., 0] * c + p[..., 2] * s, p[..., 1], -p[..., 0] * s + p[..., 2] * c], axis=-1)


def _rot_z(p: np.ndarray, rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.stack([p[..., 0] * c - p[..., 1] * s, p[..., 0] * s + p[..., 1] * c, p[..., 2]], axis=-1)


@dataclass
class CatPose:
    """Temporal articulated pose parameters for the eating cat."""

    head_dip: float = 0.0       # 0 = upright attentive, 1 = dipped inside bowl
    jaw_open: float = 0.0       # 0 = closed smile, 1 = open bite
    blink: float = 0.0          # 0 = wide bright eyes, 1 = happy closed squint
    tail_sway: float = 0.0      # [-1, 1] lateral curve sway
    ear_twitch: float = 0.0     # small ear angle wiggle
    kibble_level: float = 1.0   # food mound level inside bowl
    time_u: float = 0.0         # normalized video time in [0, 1]


def choreography_at(u: float) -> CatPose:
    """Causal eating choreography across 6 seconds (u in [0, 1])."""
    # Bite 1 peaks around u=0.25, Bite 2 peaks around u=0.68
    dip1 = math.exp(-((u - 0.24) / 0.095) ** 2)
    dip2 = math.exp(-((u - 0.68) / 0.095) ** 2)
    head_dip = min(1.0, 0.12 + 0.88 * (dip1 + dip2))

    # Mouth opens right as head dips down, then chews rhythmically between bites
    bite_open = math.exp(-((u - 0.22) / 0.045) ** 2) + math.exp(-((u - 0.66) / 0.045) ** 2)
    chew1 = max(0.0, math.sin((u - 0.30) * 44.0)) * math.exp(-((u - 0.45) / 0.11) ** 2)
    chew2 = max(0.0, math.sin((u - 0.74) * 44.0)) * math.exp(-((u - 0.88) / 0.11) ** 2)
    jaw_open = min(1.0, 0.85 * bite_open + 0.58 * (chew1 + chew2))

    # Happy blinking squint while chewing!
    blink = min(1.0, 0.92 * (math.exp(-((u - 0.45) / 0.09) ** 2) + math.exp(-((u - 0.88) / 0.10) ** 2)))
    tail_sway = math.sin(u * math.tau * 1.5)
    ear_twitch = math.sin(u * 23.0) * math.exp(-((u - 0.10) / 0.08) ** 2) + 0.5 * math.sin(u * 19.0) * math.exp(-((u - 0.55) / 0.08) ** 2)
    kibble_level = 1.0 - 0.28 * _smoothstep(0.20, 0.85, np.array(u)).item()
    return CatPose(head_dip, jaw_open, blink, tail_sway, ear_twitch, kibble_level, u)


class CatEatingRenderer:
    """Fast hybrid raymarcher for the cozy sunlit 3D tabby cat eating scene."""

    MAT_FLOOR = 0
    MAT_WALL = 1
    MAT_BOWL = 2
    MAT_KIBBLE = 3
    MAT_FUR = 4
    MAT_WHITE_FUR = 5
    MAT_PINK = 6
    MAT_EYE = 7
    MAT_WHISKER = 8

    # Cat transform in world space: positioned right-rear of bowl, angled toward camera
    CAT_ORIGIN = np.array([0.34, 0.0, 0.14], dtype=np.float32)
    CAT_YAW = math.radians(-24.0)
    BOWL_POS = np.array([-0.40, 0.0, -0.16], dtype=np.float32)

    # Bounding sphere around cat + bowl for instant early rejection of sky/wall pixels
    ACTOR_BOUND_CENTER = np.array([0.06, 0.44, 0.02], dtype=np.float32)
    ACTOR_BOUND_RADIUS = 1.32

    def __init__(self) -> None:
        self.sun_dir = np.array([-0.55, 0.66, -0.51], dtype=np.float32)
        self.sun_dir /= np.linalg.norm(self.sun_dir)
        self.cam_pos = np.array([0.08, 0.94, -2.22], dtype=np.float32)
        self.cam_target = np.array([-0.06, 0.35, -0.04], dtype=np.float32)
        self.fov_deg = 40.0

    def eval_bowl_and_room(self, p: np.ndarray, kibble_level: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate static cozy room floor, back wall, and ceramic bowl."""
        # Floor y = 0
        d_floor = p[..., 1]
        mat = np.full(p.shape[:-1], self.MAT_FLOOR, dtype=np.int32)

        # Back wall z = 2.1
        d_wall = 2.1 - p[..., 2]
        is_wall = d_wall < d_floor
        d_min = np.minimum(d_floor, d_wall)
        mat = np.where(is_wall, self.MAT_WALL, mat)

        # Ceramic food bowl at BOWL_POS
        bp = p - self.BOWL_POS
        r_xz = np.sqrt(bp[..., 0] ** 2 + bp[..., 2] ** 2)
        t_h = np.clip(bp[..., 1] / 0.21, 0.0, 1.0)
        outer_r = 0.23 + 0.09 * t_h
        d_bowl_outer = np.maximum(r_xz - outer_r, np.abs(bp[..., 1] - 0.105) - 0.105)
        # Carve hollow inside upper bowl
        d_inner = np.maximum(r_xz - (outer_r - 0.032), -(bp[..., 1] - 0.045))
        d_bowl = np.maximum(d_bowl_outer, -d_inner) - 0.008

        # Mound of crunchy golden-salmon kibble inside bowl
        mound_h = 0.095 + 0.045 * kibble_level - 0.08 * (r_xz ** 2) * 8.0
        kibble_bumps = 0.016 * (
            np.sin(bp[..., 0] * 48.0) * np.cos(bp[..., 2] * 48.0)
            + np.sin((bp[..., 0] + bp[..., 2]) * 36.0) * 0.5
        )
        d_kibble = np.maximum(r_xz - 0.25, bp[..., 1] - (mound_h + kibble_bumps))

        is_bowl = d_bowl < d_min
        d_min = np.minimum(d_min, d_bowl)
        mat = np.where(is_bowl, self.MAT_BOWL, mat)

        is_kibble = d_kibble < d_min
        d_min = np.minimum(d_min, d_kibble)
        mat = np.where(is_kibble, self.MAT_KIBBLE, mat)

        return d_min, mat

    def eval_cat(self, p_world: np.ndarray, pose: CatPose) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate articulated 3D cat SDF in local cat space; returns (d, mat, head_local_p)."""
        # Transform world coordinates into cat-local space (cat faces -X)
        q = _rot_y(p_world - self.CAT_ORIGIN, -self.CAT_YAW)
        abs_z = np.abs(q[..., 2])
        q_sym = np.stack([q[..., 0], q[..., 1], abs_z], axis=-1)

        # 1) Torso, grounded belly & cozy crouched haunches + tucked hind feet
        d_body = _sd_capsule(q, (0.34, 0.29, 0.0), (-0.15, 0.37, 0.0), 0.25, 0.21)
        d_belly = _sd_ellipsoid(q, (0.08, 0.17, 0.0), (0.29, 0.15, 0.21))
        d_haunch = _sd_ellipsoid(q_sym, (0.28, 0.21, 0.15), (0.23, 0.20, 0.15))
        d_chest = _sd_ellipsoid(q, (-0.18, 0.31, 0.0), (0.18, 0.20, 0.19))
        d_fur = _smin(d_body, d_belly, 0.11)
        d_fur = _smin(d_fur, d_haunch, 0.10)
        d_fur = _smin(d_fur, d_chest, 0.08)

        # Front & tucked hind paws resting cleanly on the floorboards
        d_leg = _sd_capsule(q_sym, (-0.14, 0.22, 0.13), (-0.32, 0.06, 0.12), 0.068, 0.058)
        d_paw = _sd_ellipsoid(q_sym, (-0.36, 0.055, 0.12), (0.08, 0.055, 0.062))
        d_hind_paw = _sd_ellipsoid(q_sym, (0.22, 0.050, 0.17), (0.095, 0.048, 0.062))
        d_fur = _smin(d_fur, d_leg, 0.04)
        d_paws = np.minimum(d_paw, d_hind_paw)

        # 2) Curved swaying tail (smooth organic taper)
        sw = pose.tail_sway * 0.22
        t0 = (0.50, 0.20, 0.0)
        t1 = (0.72, 0.28, sw * 0.45)
        t2 = (0.88, 0.47, sw * 0.95)
        t3 = (0.94, 0.72, sw * 1.35)
        d_tail = _sd_capsule(q, t0, t1, 0.058, 0.052)
        d_tail = _smin(d_tail, _sd_capsule(q, t1, t2, 0.052, 0.046), 0.04)
        d_tail = _smin(d_tail, _sd_capsule(q, t2, t3, 0.046, 0.038), 0.04)
        d_fur = _smin(d_fur, d_tail, 0.06)

        # 3) Articulated Head & Neck (negative dip_ang pitches -X muzzle DOWN into bowl!)
        neck_pivot = np.array([-0.22, 0.41, 0.0], dtype=np.float32)
        dip_ang = -math.radians(8.0 + 36.0 * pose.head_dip)
        head_offset = np.array([-0.24 - 0.04 * pose.head_dip, 0.11 - 0.19 * pose.head_dip, 0.0], dtype=np.float32)
        head_center = neck_pivot + head_offset
        d_neck = _sd_capsule(q, (-0.18, 0.36, 0.0), tuple(head_center), 0.15, 0.14)
        d_fur = _smin(d_fur, d_neck, 0.06)

        # Head-local coordinates (rotated DOWNWARD toward food bowl!)
        hp = _rot_z(q - head_center, dip_ang)
        hp_sym = np.stack([hp[..., 0], hp[..., 1], np.abs(hp[..., 2])], axis=-1)

        # Cute wide feline cranium & cheeks
        d_head = _sd_ellipsoid(hp, (0.0, 0.02, 0.0), (0.21, 0.195, 0.235))
        d_cheek = _sd_ellipsoid(hp_sym, (-0.05, -0.03, 0.15), (0.14, 0.12, 0.12))
        d_head = _smin(d_head, d_cheek, 0.06)

        # Ears with outer fur + pink inner ear pocket + twitch
        ear_tilt = 0.12 * pose.ear_twitch
        ear_base = (-0.01, 0.16, 0.13)
        ear_tip = (-0.03, 0.34, 0.20 + ear_tilt * 0.25)
        d_ear = _sd_capsule(hp_sym, ear_base, ear_tip, 0.082, 0.018)
        d_head = _smin(d_head, d_ear, 0.035)
        # Carve recessed pink inner ear facing -X forward
        d_ear_cut = _sd_capsule(hp_sym, (-0.065, 0.18, 0.135), (-0.075, 0.30, 0.185 + ear_tilt * 0.22), 0.048, 0.010)
        d_pink_ear = np.maximum(d_ear, d_ear_cut + 0.008)

        # Puffy white muzzle pads (:3) + moving jaw + pink nose
        d_muzzle = _sd_ellipsoid(hp_sym, (-0.175, -0.042, 0.052), (0.085, 0.062, 0.065))
        jaw_drop = 0.045 * pose.jaw_open
        d_jaw = _sd_ellipsoid(hp, (-0.145, -0.105 - jaw_drop, 0.0), (0.085, 0.042, 0.075))
        d_nose = _sd_ellipsoid(hp, (-0.238, -0.006, 0.0), (0.028, 0.022, 0.032))

        # Large expressive eyes tucked naturally into head + curved happy blinking eyelids!
        eye_c = np.array([-0.158, 0.052, 0.088], dtype=np.float32)
        d_eye = _sd_ellipsoid(hp_sym, tuple(eye_c), (0.038, 0.050, 0.048))
        lid_y = eye_c[1] + 0.075 - 0.102 * pose.blink
        d_eyelid = np.maximum(
            _sd_ellipsoid(hp_sym, tuple(eye_c), (0.045, 0.056, 0.054)),
            -(hp_sym[..., 1] - lid_y),
        )

        # Crisp white whiskers (3 curving strands on each cheek)
        d_w1 = _sd_capsule(hp_sym, (-0.18, -0.035, 0.09), (-0.15, -0.02, 0.34), 0.005, 0.002)
        d_w2 = _sd_capsule(hp_sym, (-0.18, -0.050, 0.09), (-0.13, -0.06, 0.35), 0.005, 0.002)
        d_w3 = _sd_capsule(hp_sym, (-0.18, -0.065, 0.09), (-0.11, -0.10, 0.32), 0.005, 0.002)
        d_whiskers = np.minimum(d_w1, np.minimum(d_w2, d_w3))

        # Merge all cat parts and determine crisp material IDs
        d_fur = _smin(d_fur, d_head, 0.05)
        d_fur = _smin(d_fur, d_eyelid, 0.008)
        d_white = _smin(d_paws, _smin(d_muzzle, d_jaw, 0.02), 0.02)

        d_min = d_fur
        mat = np.full(q.shape[:-1], self.MAT_FUR, dtype=np.int32)

        # White chest bib region on ginger coat
        is_bib = (q[..., 0] < -0.10) & (q[..., 0] > -0.35) & (abs_z < 0.11) & (q[..., 1] < 0.36)
        mat = np.where(is_bib, self.MAT_WHITE_FUR, mat)

        use_white = d_white < d_min + 0.004
        d_min = _smin(d_min, d_white, 0.008)
        mat = np.where(use_white, self.MAT_WHITE_FUR, mat)

        d_pink = np.minimum(d_nose, d_pink_ear)
        use_pink = d_pink < d_min + 0.002
        d_min = np.minimum(d_min, d_pink)
        mat = np.where(use_pink, self.MAT_PINK, mat)

        use_eye = d_eye < d_min
        d_min = np.minimum(d_min, d_eye)
        mat = np.where(use_eye, self.MAT_EYE, mat)

        use_whisker = d_whiskers < d_min
        d_min = np.minimum(d_min, d_whiskers)
        mat = np.where(use_whisker, self.MAT_WHISKER, mat)

        # Keep cat smoothly above wooden floor
        d_min = np.maximum(d_min, -q[..., 1] + 0.002)
        return d_min, mat, hp

    def eval_full_scene(self, p: np.ndarray, pose: CatPose) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate combined room, bowl, kibble, and articulated 3D cat."""
        d_room, mat_room = self.eval_bowl_and_room(p, kibble_level=pose.kibble_level)
        d_cat, mat_cat, hp = self.eval_cat(p, pose)
        use_cat = d_cat < d_room
        return np.minimum(d_room, d_cat), np.where(use_cat, mat_cat, mat_room), hp

    def _shade_hit(
        self,
        p: np.ndarray,
        n: np.ndarray,
        rd: np.ndarray,
        mat: np.ndarray,
        hp: np.ndarray,
        pose: CatPose,
        shad: np.ndarray,
    ) -> np.ndarray:
        """Physically shade cat fur, tabby stripes, glossy eyes, wood planks, and ceramic."""
        px, py, pz = p[..., 0], p[..., 1], p[..., 2]
        albedo = np.zeros(p.shape, dtype=np.float32)
        rough = np.full(p.shape[:-1], 0.72, dtype=np.float32)

        # 1) Warm sunlit honey-oak floorboards + woven cozy mat under the bowl
        plank_seam = np.abs(np.sin(pz * 9.0))
        plank_dark = _smoothstep(0.0, 0.08, plank_seam)
        wood_grain = fbm_2d(px * 3.5 + np.floor(pz * 2.86) * 4.1, pz * 14.0, octaves=3)
        floor_col = np.stack([
            (0.54 + 0.14 * wood_grain) * (0.65 + 0.35 * plank_dark),
            (0.36 + 0.10 * wood_grain) * (0.65 + 0.35 * plank_dark),
            (0.20 + 0.06 * wood_grain) * (0.65 + 0.35 * plank_dark),
        ], axis=-1)
        mat_dist = np.maximum(np.abs(px + 0.40) - 0.44, np.abs(pz + 0.16) - 0.38)
        weave = 0.88 + 0.12 * np.sin(px * 95.0) * np.sin(pz * 95.0)
        placemat_col = np.array([0.82, 0.76, 0.66], dtype=np.float32) * weave[..., None]
        on_mat = mat_dist < 0.0
        border_mat = (mat_dist > -0.03) & on_mat
        placemat_col = np.where(border_mat[..., None], np.array([0.20, 0.44, 0.48], dtype=np.float32), placemat_col)
        floor_col = np.where(on_mat[..., None], placemat_col, floor_col)

        # 2) Cozy warm sage-cream wall + baseboard
        is_baseboard = py < 0.26
        wall_tex = value_noise_2d(px * 12.0, py * 12.0)
        wall_col = np.where(
            is_baseboard[..., None],
            np.array([0.78, 0.73, 0.65], dtype=np.float32),
            np.stack([0.82 - 0.04 * wall_tex, 0.80 - 0.04 * wall_tex, 0.73 - 0.03 * wall_tex], axis=-1),
        )

        # 3) Glazed teal ceramic bowl
        bowl_col = np.array([0.16, 0.45, 0.50], dtype=np.float32)
        rough = np.where(mat == self.MAT_BOWL, 0.16, rough)

        # 4) Golden-brown salmon kibble
        kib_n = value_noise_2d(px * 36.0, pz * 36.0)
        kib_col = np.stack([0.78 + 0.12 * kib_n, 0.38 + 0.10 * kib_n, 0.16 + 0.05 * kib_n], axis=-1)

        # 5) Ginger tabby cat fur with classic mackerel stripes + soft rim sheen
        q = _rot_y(p - self.CAT_ORIGIN, -self.CAT_YAW)
        stripe_wave = np.sin(q[..., 0] * 18.0 + np.abs(q[..., 2]) * 9.0 + fbm_2d(q[..., 0] * 8.0, q[..., 2] * 8.0, octaves=2) * 2.2)
        stripe_mask = _smoothstep(0.15, 0.65, stripe_wave)
        fur_fine = value_noise_2d(q[..., 0] * 45.0 + q[..., 1] * 35.0, q[..., 2] * 45.0)
        ginger_light = np.array([0.93, 0.50, 0.16], dtype=np.float32)
        ginger_dark = np.array([0.52, 0.20, 0.06], dtype=np.float32)
        fur_col = ginger_light * (1.0 - stripe_mask[..., None]) + ginger_dark * stripe_mask[..., None]
        fur_col = fur_col * (0.90 + 0.18 * fur_fine[..., None])

        # 6) White paws/bib/muzzle & pink nose/inner ears & whiskers
        white_col = np.array([0.96, 0.93, 0.88], dtype=np.float32)
        pink_col = np.array([0.96, 0.54, 0.58], dtype=np.float32)
        whisker_col = np.array([0.98, 0.96, 0.92], dtype=np.float32)

        # 7) Expressive adorable cat eyes with large glossy dark pupil & catchlight!
        ey = hp[..., 1] - 0.052
        ez = np.abs(hp[..., 2]) - 0.088
        iris_r = np.sqrt(ez * ez + ey * ey)
        pupil_r = np.sqrt((ez * 1.35) ** 2 + (ey * 0.90) ** 2)
        is_pupil = pupil_r < 0.030
        iris_col = np.where(
            (iris_r > 0.042)[..., None],
            np.array([0.16, 0.42, 0.22], dtype=np.float32),
            np.array([0.36, 0.78, 0.38], dtype=np.float32),
        )
        eye_col = np.where(is_pupil[..., None], np.array([0.02, 0.03, 0.04], dtype=np.float32), iris_col)
        # Double studio catchlights on eyeball
        catch1 = ((ez - 0.011) ** 2 + (ey - 0.014) ** 2) < 0.00020
        catch2 = ((ez + 0.014) ** 2 + (ey + 0.014) ** 2) < 0.00006
        eye_col = np.where((catch1 | catch2)[..., None], np.array([2.2, 2.2, 2.2], dtype=np.float32), eye_col)
        rough = np.where(mat == self.MAT_EYE, 0.05, rough)

        albedo = np.where((mat == self.MAT_FLOOR)[..., None], floor_col, albedo)
        albedo = np.where((mat == self.MAT_WALL)[..., None], wall_col, albedo)
        albedo = np.where((mat == self.MAT_BOWL)[..., None], bowl_col, albedo)
        albedo = np.where((mat == self.MAT_KIBBLE)[..., None], kib_col, albedo)
        albedo = np.where((mat == self.MAT_FUR)[..., None], fur_col, albedo)
        albedo = np.where((mat == self.MAT_WHITE_FUR)[..., None], white_col, albedo)
        albedo = np.where((mat == self.MAT_PINK)[..., None], pink_col, albedo)
        albedo = np.where((mat == self.MAT_EYE)[..., None], eye_col, albedo)
        albedo = np.where((mat == self.MAT_WHISKER)[..., None], whisker_col, albedo)

        # Warm window sunbeam projection on the floor & cat
        in_sunbeam = np.exp(-(((px + py * 0.45 - 0.02) / 0.85) ** 4)) * np.exp(-(((pz + 0.05) / 0.85) ** 4))
        sun_col = np.array([1.0, 0.88, 0.68], dtype=np.float32) * (0.45 + 0.95 * in_sunbeam[..., None])

        ndotl = np.clip(np.sum(n * self.sun_dir, axis=-1), 0.0, 1.0)
        h_vec = self.sun_dir - rd
        h_vec /= np.maximum(np.linalg.norm(h_vec, axis=-1, keepdims=True), 1e-6)
        ndoth = np.clip(np.sum(n * h_vec, axis=-1), 0.0, 1.0)
        shin = np.clip(2.0 / (rough ** 4) - 2.0, 2.0, 220.0)
        spec = (ndoth ** shin) * (1.0 - roughness_or(rough)) * 0.55

        # Soft velvety fur rim light
        fres = np.clip(1.0 - np.sum(-rd * n, axis=-1), 0.0, 1.0) ** 3.2
        is_cat_fur = (mat == self.MAT_FUR) | (mat == self.MAT_WHITE_FUR)
        rim = np.where(is_cat_fur[..., None], np.array([1.0, 0.78, 0.48], dtype=np.float32) * fres[..., None] * 0.35, 0.0)

        direct = sun_col * ((ndotl * shad)[..., None] * albedo + (spec * shad)[..., None] * 0.5)
        ambient = albedo * np.array([0.32, 0.30, 0.34], dtype=np.float32) * (0.55 + 0.45 * np.clip(n[..., 1], 0.0, 1.0))[..., None]
        return direct + ambient + rim

    def _calc_normal_cat(self, p: np.ndarray, pose: CatPose, eps: float = 0.008) -> np.ndarray:
        k0 = np.array([1.0, -1.0, -1.0], dtype=np.float32)
        k1 = np.array([-1.0, -1.0, 1.0], dtype=np.float32)
        k2 = np.array([-1.0, 1.0, -1.0], dtype=np.float32)
        k3 = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        d0, _, _ = self.eval_full_scene(p + eps * k0, pose)
        d1, _, _ = self.eval_full_scene(p + eps * k1, pose)
        d2, _, _ = self.eval_full_scene(p + eps * k2, pose)
        d3, _, _ = self.eval_full_scene(p + eps * k3, pose)
        n = k0 * d0[..., None] + k1 * d1[..., None] + k2 * d2[..., None] + k3 * d3[..., None]
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)

    def _calc_shadow_cat(self, ro: np.ndarray, pose: CatPose) -> np.ndarray:
        res = np.ones(ro.shape[:-1], dtype=np.float32)
        t = np.full(ro.shape[:-1], 0.03, dtype=np.float32)
        active = np.ones(ro.shape[:-1], dtype=bool)
        rd_s = np.broadcast_to(self.sun_dir, ro.shape)
        for _ in range(22):
            if not np.any(active):
                break
            p_act = ro[active] + t[active, None] * rd_s[active]
            d_act, _, _ = self.eval_full_scene(p_act, pose)
            hit = d_act < 0.002
            soft = np.clip(6.0 * d_act / np.maximum(t[active], 0.05), 0.0, 1.0)
            res_act = np.where(hit, 0.0, np.minimum(res[active], soft))
            res[active] = res_act
            t_act = t[active] + np.clip(d_act, 0.025, 0.25)
            t[active] = t_act
            still = (~hit) & (t_act < 2.2)
            idx = np.flatnonzero(active)
            active[idx[~still]] = False
        return np.clip(res, 0.12, 1.0)

    def _build_camera_rays(self, width: int, height: int) -> np.ndarray:
        fwd = self.cam_target - self.cam_pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float32), fwd)
        right /= np.linalg.norm(right)
        up = np.cross(fwd, right)
        aspect = width / float(height)
        fov_scale = math.tan(math.radians(self.fov_deg) * 0.5)
        u = np.linspace(-aspect * fov_scale, aspect * fov_scale, width, dtype=np.float32)
        v = np.linspace(fov_scale, -fov_scale, height, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)
        rd = uu[..., None] * right + vv[..., None] * up + fwd
        return rd / np.linalg.norm(rd, axis=-1, keepdims=True)

    def _precompute_static_room(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Precompute room floor/wall geometry once so frame rendering stays fast."""
        rd = self._build_camera_rays(width, height)
        # Analytical ray intersection with floor y=0 or wall z=2.1
        t_floor = np.where(rd[..., 1] < -1e-4, -self.cam_pos[1] / np.where(rd[..., 1] < -1e-4, rd[..., 1], -1.0), 50.0)
        t_wall = np.where(rd[..., 2] > 1e-4, (2.1 - self.cam_pos[2]) / np.where(rd[..., 2] > 1e-4, rd[..., 2], 1.0), 50.0)
        use_floor = t_floor < t_wall
        t_bg = np.minimum(t_floor, t_wall)
        p_bg = self.cam_pos + t_bg[..., None] * rd
        n_bg = np.where(
            use_floor[..., None],
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
            np.array([0.0, 0.0, -1.0], dtype=np.float32),
        )
        mat_bg = np.where(use_floor, self.MAT_FLOOR, self.MAT_WALL)
        return rd, t_bg, p_bg, np.concatenate([n_bg, mat_bg[..., None].astype(np.float32)], axis=-1)

    def render_pose(
        self,
        pose: CatPose,
        width: int = 640,
        height: int = 400,
        static_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Render one full 3D frame (uint8 RGB) using analytical bounding-sphere culling."""
        if static_cache is None:
            static_cache = self._precompute_static_room(width, height)
        rd, t_bg, p_bg, nm_bg = static_cache
        n_bg = nm_bg[..., :3]
        mat_bg = nm_bg[..., 3].astype(np.int32)

        # Ray-sphere test around cat+bowl to avoid marching empty wall/floor rays
        oc = self.cam_pos - self.ACTOR_BOUND_CENTER
        b = np.sum(oc * rd, axis=-1)
        c = float(np.dot(oc, oc)) - self.ACTOR_BOUND_RADIUS ** 2
        disc = b * b - c
        in_bound = disc > 0.0
        t_start = np.where(in_bound, np.maximum(0.2, -b - np.sqrt(np.maximum(disc, 0.0))), t_bg)
        t_max_actor = np.where(in_bound, np.minimum(t_bg, -b + np.sqrt(np.maximum(disc, 0.0))), t_bg)

        t_act = t_start.copy()
        hit_actor = np.zeros((height, width), dtype=bool)
        active = in_bound & (t_act < t_max_actor)

        for _ in range(44):
            if not np.any(active):
                break
            p_cur = self.cam_pos + t_act[active, None] * rd[active]
            d_cur, _, _ = self.eval_full_scene(p_cur, pose)
            is_hit = d_cur < 0.0025
            idx = np.argwhere(active)
            if np.any(is_hit):
                hi = idx[is_hit]
                hit_actor[hi[:, 0], hi[:, 1]] = True
            cont = (~is_hit) & ((t_act[active] + d_cur) < t_max_actor[active])
            active.fill(False)
            if np.any(cont):
                ci = idx[cont]
                active[ci[:, 0], ci[:, 1]] = True
                t_act[ci[:, 0], ci[:, 1]] += np.maximum(d_cur[cont], 0.012)

        # Merge actor hits with static room G-buffer
        t_final = np.where(hit_actor, t_act, t_bg)
        p_final = np.where(hit_actor[..., None], self.cam_pos + t_final[..., None] * rd, p_bg)
        mat_final = mat_bg.copy()
        n_final = n_bg.copy()
        hp_final = np.zeros((height, width, 3), dtype=np.float32)

        if np.any(hit_actor):
            p_a = p_final[hit_actor]
            _, m_a, hp_a = self.eval_full_scene(p_a, pose)
            n_a = self._calc_normal_cat(p_a, pose)
            mat_final[hit_actor] = m_a
            n_final[hit_actor] = n_a
            hp_final[hit_actor] = hp_a

        # Cast shadows only on actor + floor footprint directly beneath the actor!
        shadow_zone = hit_actor | ((mat_final == self.MAT_FLOOR) & (np.sum((p_final[..., [0, 2]] - np.array([0.02, -0.05])) ** 2, axis=-1) < 2.1))
        shad = np.ones((height, width), dtype=np.float32)
        if np.any(shadow_zone):
            shad[shadow_zone] = self._calc_shadow_cat(p_final[shadow_zone] + n_final[shadow_zone] * 0.015, pose)

        col = self._shade_hit(p_final, n_final, rd, mat_final, hp_final, pose, shad)

        # Subtle warm sunlit dust motes floating softly inside the sunbeam
        rng = np.random.default_rng(7)
        for i in range(10):
            m0 = np.array([
                rng.uniform(-0.65, 0.55),
                rng.uniform(0.18, 0.92),
                rng.uniform(-0.55, 0.25),
            ], dtype=np.float32)
            mpos = m0 + np.array([0.05 * math.sin(pose.time_u * math.tau + i), 0.12 * pose.time_u, 0.03 * math.cos(pose.time_u * math.tau + i)], dtype=np.float32)
            to_m = mpos - self.cam_pos
            t_ray = np.sum(rd * to_m, axis=-1)
            d2 = np.sum((self.cam_pos + t_ray[..., None] * rd - mpos) ** 2, axis=-1)
            vis = (t_ray > 0.2) & (t_ray < t_final)
            col += np.where(vis[..., None], np.array([1.0, 0.88, 0.58], dtype=np.float32) * (np.exp(-d2 / 0.00024) * 0.24)[..., None], 0.0)

        # Filmic ACES Tone Mapping + warm cozy vignette
        col = col * 1.15
        col = np.clip((col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14), 0.0, 1.0)
        col = np.power(col, 1.0 / 2.2)
        yn = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
        xn = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
        col *= np.clip(1.0 - 0.18 * (xn * xn + yn * yn), 0.6, 1.0)[..., None]

        return np.clip(col * 255.0, 0.0, 255.0).astype(np.uint8)


def roughness_or(rough: np.ndarray) -> np.ndarray:
    return rough


def render_cat_keypose_strip(out_path: Path) -> Path:
    """Render a 3-panel pose preview (Sniff -> Bite -> Happy Chew) for fast visual inspection."""
    renderer = CatEatingRenderer()
    cache = renderer._precompute_static_room(420, 264)
    poses = [
        ("1. Sniffing Bowl (u=0.05)", choreography_at(0.05)),
        ("2. Dipping for a Bite (u=0.24)", choreography_at(0.24)),
        ("3. Happy Chewing Squint (u=0.45)", choreography_at(0.45)),
    ]
    pw, ph = 420, 264
    font = load_ui_font(13)
    strip = Image.new("RGB", (pw * 3 + 32, ph + 38), (14, 15, 20))
    draw = ImageDraw.Draw(strip)
    for idx, (label, pose) in enumerate(poses):
        arr = renderer.render_pose(pose, width=pw, height=ph, static_cache=cache)
        im = Image.fromarray(arr, mode="RGB")
        x0 = 8 + idx * (pw + 8)
        strip.paste(im, (x0, 30))
        draw.text((x0 + 6, 7), label, fill=(242, 228, 202), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    strip.save(out_path)
    return out_path


def render_cat_eating_video(
    out_path: Path,
    width: int = 640,
    height: int = 400,
    num_frames: int = 144,
    fps: int = 24,
) -> Path:
    """Render full 6-second 3D raymarched video of the ginger tabby cat eating."""
    renderer = CatEatingRenderer()
    cache = renderer._precompute_static_room(width, height)

    def _frames():
        for i in range(num_frames):
            u = i / max(1, num_frames - 1)
            yield renderer.render_pose(choreography_at(u), width=width, height=height, static_cache=cache)

    return write_mp4(_frames(), out_path, fps=fps)
