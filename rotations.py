import numpy as np

def so3_vec(points, axis, angle, atol=1e-12):

    # ---- Force correct shapes ----
    points = np.asarray(points).reshape(-1, 3)   # (N,3)
    axis   = np.asarray(axis).reshape(-1, 3)     # (N,3)
    angle  = np.asarray(angle).reshape(-1, 1)    # (N,1)

    # If axis is single vector, broadcast it
    if axis.shape[0] == 1:
        axis = np.repeat(axis, points.shape[0], axis=0)

    # Normalize
    axis_norm = np.linalg.norm(axis, axis=1, keepdims=True)
    mask = (axis_norm[:,0] > atol)

    axis_unit = np.zeros_like(axis)
    axis_unit[mask] = axis[mask] / axis_norm[mask]

    cosθ = np.cos(angle)    # (N,1)
    sinθ = np.sin(angle)    # (N,1)

    term1 = points * cosθ
    term2 = np.cross(axis_unit, points) * sinθ
    term3 = axis_unit * (np.sum(points * axis_unit, axis=1, keepdims=True)) * (1 - cosθ)

    return term1 + term2 + term3


def rot_ideal_ops_vec(
        A0_ideal, A0_phys,
        A1_ideal, A1_phys,
        B0_ideal, B0_phys,
        B1_ideal, B1_phys,
        Inv_inertia=0.3,
        num_rotations=40):
    # copies (avoid modifying inputs)
    A0_idl_rot = A0_ideal.copy()
    A1_idl_rot = A1_ideal.copy()
    B0_idl_rot = B0_ideal.copy()
    B1_idl_rot = B1_ideal.copy()

    N = A0_ideal.shape[0]

    best_lowest_op_fid = np.full(N, -np.inf, dtype=float)

    best_A0_idl_rot = A0_idl_rot.copy()
    best_A1_idl_rot = A1_idl_rot.copy()
    best_B0_idl_rot = B0_idl_rot.copy()
    best_B1_idl_rot = B1_idl_rot.copy()

    for i in range(num_rotations):

        # exponent
        n = 2 if i <= 2 * num_rotations / 3 else (i + 1)

        # cross products (N,3)
        a0_raw = np.cross(A0_idl_rot, A0_phys)
        a1_raw = np.cross(A1_idl_rot, A1_phys)
        b0_raw = np.cross(B0_idl_rot, B0_phys)
        b1_raw = np.cross(B1_idl_rot, B1_phys)

        # magnitudes (N,)
        a0_mag = np.sqrt((a0_raw * a0_raw).sum(axis=1))
        a1_mag = np.sqrt((a1_raw * a1_raw).sum(axis=1))
        b0_mag = np.sqrt((b0_raw * b0_raw).sum(axis=1))
        b1_mag = np.sqrt((b1_raw * b1_raw).sum(axis=1))

        # combine weighted axes (in-place)
        axis_raw = (
                a0_raw * (a0_mag ** (n - 1))[:, None] +
                a1_raw * (a1_mag ** (n - 1))[:, None] +
                b0_raw * (b0_mag ** (n - 1))[:, None] +
                b1_raw * (b1_mag ** (n - 1))[:, None]
        )

        # axis_norm (N,)
        axis_norm = np.sqrt((axis_raw * axis_raw).sum(axis=1))
        angle = Inv_inertia * axis_norm

        # avoid zero divisions
        mask = axis_norm > 1e-14

        axis_unit = np.zeros_like(axis_raw)
        axis_unit[mask] = axis_raw[mask] / axis_norm[mask, None]

        # precompute trig (N,1)
        cosθ = np.cos(angle)[:, None]
        sinθ = np.sin(angle)[:, None]
        one_minus_cos = 1 - cosθ

        # ============================
        # INLINE RODRIGUES for A0_idl_rot
        # ============================
        cross_term = np.cross(axis_unit, A0_idl_rot)
        dot_term = (A0_idl_rot * axis_unit).sum(axis=1, keepdims=True)
        A0_idl_rot = A0_idl_rot * cosθ + cross_term * sinθ + axis_unit * dot_term * one_minus_cos

        # ============================
        # INLINE RODRIGUES for A1_idl_rot
        # ============================
        cross_term = np.cross(axis_unit, A1_idl_rot)
        dot_term = (A1_idl_rot * axis_unit).sum(axis=1, keepdims=True)
        A1_idl_rot = A1_idl_rot * cosθ + cross_term * sinθ + axis_unit * dot_term * one_minus_cos

        # ============================
        # INLINE RODRIGUES for B0_idl_rot
        # ============================
        cross_term = np.cross(axis_unit, B0_idl_rot)
        dot_term = (B0_idl_rot * axis_unit).sum(axis=1, keepdims=True)
        B0_idl_rot = B0_idl_rot * cosθ + cross_term * sinθ + axis_unit * dot_term * one_minus_cos

        # ============================
        # INLINE RODRIGUES for B1_idl_rot
        # ============================
        cross_term = np.cross(axis_unit, B1_idl_rot)
        dot_term = (B1_idl_rot * axis_unit).sum(axis=1, keepdims=True)
        B1_idl_rot = B1_idl_rot * cosθ + cross_term * sinθ + axis_unit * dot_term * one_minus_cos

        fidA0 = np.sum(A0_idl_rot * A0_phys, axis=1)
        fidA1 = np.sum(A1_idl_rot * A1_phys, axis=1)
        fidB0 = np.sum(B0_idl_rot * B0_phys, axis=1)
        fidB1 = np.sum(B1_idl_rot * B1_phys, axis=1)

        lowest_op_fid = np.minimum.reduce([fidA0, fidA1, fidB0, fidB1])

        improved = lowest_op_fid > best_lowest_op_fid
        if np.any(improved):
            best_lowest_op_fid[improved] = lowest_op_fid[improved]
            best_A0_idl_rot[improved] = A0_idl_rot[improved]
            best_A1_idl_rot[improved] = A1_idl_rot[improved]
            best_B0_idl_rot[improved] = B0_idl_rot[improved]
            best_B1_idl_rot[improved] = B1_idl_rot[improved]

    return best_A0_idl_rot, best_A1_idl_rot, best_B0_idl_rot, best_B1_idl_rot