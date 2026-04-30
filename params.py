import numpy as np

def compute_beta(vartheta_0, vartheta_1, vartheta_2, theta_A, theta_B, varphi_0, varphi_d):
    """
    Compute β as defined by:
    β = -2√2 * cos²(vartheta_0) * [cos(theta_A)cos(theta_B)cos(2*vartheta_1)
         - sin(theta_A)sin(theta_B)sin(2*vartheta_1)sin(varphi_0)]
        - 2 * sin²(vartheta_0) * sin(2*vartheta_2)
          * [sin(theta_B - theta_A)cos(varphi_d) + sin(theta_B + theta_A)sin(varphi_d)]
    """
    term1 = np.cos(theta_A) * np.cos(theta_B) * np.cos(2 * vartheta_1)
    term2 = np.sin(theta_A) * np.sin(theta_B) * np.sin(2 * vartheta_1) * np.sin(varphi_0)
    term3 = np.sin(theta_B - theta_A) * np.cos(varphi_d)
    term4 = np.sin(theta_B + theta_A) * np.sin(varphi_d)

    return -2 * np.sqrt(2) * (np.cos(vartheta_0) ** 2) * (term1 - term2) - 2 * (np.sin(vartheta_0) ** 2) * np.sin(
        2 * vartheta_2) * (term3 + term4)


def vartheta_0_interval_vec(beta, atol=1e-12):
    beta = np.asarray(beta)
    lower = np.zeros_like(beta)
    upper = np.zeros_like(beta)

    # Case 1: beta < -2
    mask1 = beta < -2
    y0 = -beta / 2.0
    inside = np.clip(y0 ** 2 - 1.0, 0, None)
    arg = np.sqrt(1.0 + np.sqrt(inside)) / np.sqrt(2.0)
    arg = np.clip(arg, 0, 1)  # avoid acos domain errors
    upper[mask1] = np.arccos(arg[mask1])

    # Case 2: -2 ≤ beta ≤ 0 → full interval (0, π/2)
    mask2 = (beta <= 0) & (beta >= -2)
    upper[mask2] = np.pi / 2.0

    # Case 3: beta > 0 → set to NaN to indicate invalid
    mask3 = beta > 0
    upper[mask3] = np.nan

    return lower, upper


def vartheta_2_interval_vec(beta, vartheta_0, rtol=1e-9, atol=1e-12):
    """
    Vectorized version of vartheta_2_interval that matches the scalar function's
    branch logic and tolerance semantics exactly.

    Inputs:
        beta, vartheta_0 : 1-D arrays of equal length
    Returns:
        tuple of 12 NumPy arrays (same length) representing each bound.
    """
    beta = np.asarray(beta)
    vartheta_0 = np.asarray(vartheta_0)
    N = beta.size

    # Initialize outputs with NaN; fill once per index following scalar 'return' order
    out = [np.full(N, np.nan) for _ in range(12)]
    remaining = np.ones(N, dtype=bool)  # indices that haven't 'returned' yet

    # Precompute shorthands
    y0 = -beta / 2.0
    c = np.cos(vartheta_0)
    s = np.sin(vartheta_0)

    # condition_satisfied ≡ vartheta_0 > π/4   (exactly as scalar)
    cond_sat = vartheta_0 > np.pi / 4

    # ---- Case-1 prework when condition_satisfied: compute vartheta_2 seed and optional raise ----
    # vartheta_2 = 0.5*asin( min(c^2/s^2, 1) )
    vartheta_2 = np.zeros(N)
    cs_mask = cond_sat & remaining

    # Protect division by zero: where s==0, c^2/s^2 is inf; use a large number, then min(...,1)→1
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(s != 0, (c * c) / (s * s), np.inf)
    ratio_min = np.minimum(ratio, 1.0)
    # arcsin domain check not needed here (already ≤1 and ≥0 by construction), but clamp just in case
    ratio_min = np.clip(ratio_min, 0.0, 1.0)
    vartheta_2_seed = 0.5 * np.arcsin(ratio_min)

    vartheta_2[cs_mask] = vartheta_2_seed[cs_mask]

    # If y0 > c^2: s2theta2 = (y0 - c^2)/s^2, clip to [0,1] with same tolerance semantics
    y0_gt_c2 = (y0 > c * c) & cs_mask
    with np.errstate(divide='ignore', invalid='ignore'):
        s2theta2 = np.where(s != 0, (y0 - c * c) / (s * s), np.inf)

    # Scalar semantics: if s2theta2 > 1+atol or s2theta2 < -atol → invalid (would return None).
    # We emulate by marking them invalid and ignoring the raise for those indices.
    invalid = (s2theta2 > 1.0 + atol) | (s2theta2 < -atol)
    s2theta2_clip = np.clip(s2theta2, 0.0, 1.0)
    v2_end2 = 0.5 * np.arcsin(s2theta2_clip)
    raise_mask = y0_gt_c2 & ~invalid
    vartheta_2[raise_mask] = np.maximum(vartheta_2[raise_mask], v2_end2[raise_mask])

    # -------------------------
    # Branch A: s < atol
    # -------------------------
    small_s = (s < atol) & remaining

    # A1: y0^2/2 <= c^4  → full [0, π/2] for all 6 intervals
    A1 = small_s & (y0 * y0 / 2.0 <= c ** 4)
    if np.any(A1):
        for k in range(12):
            if k % 2 == 0:
                out[k][A1] = 0.0
            else:
                out[k][A1] = np.pi / 2.0
        remaining[A1] = False

    # A2: else (y0^2/2 > c^4) AND condition_satisfied → use (vartheta_2, π/2 − vartheta_2)×6
    A2 = small_s & ~A1 & cond_sat & remaining
    if np.any(A2):
        for k in range(12):
            if k % 2 == 0:
                out[k][A2] = vartheta_2[A2]
            else:
                out[k][A2] = np.pi / 2.0 - vartheta_2[A2]
        remaining[A2] = False

    # -------------------------
    # Branch B: s > atol and c^4 >= y0^2/2 − c^4
    # -------------------------
    B = (s > atol) & (c ** 4 >= (y0 * y0) / 2.0 - c ** 4) & remaining
    if np.any(B):
        # B1: y0^2/2 <= c^4
        B1 = B & (y0 * y0 / 2.0 <= c ** 4)
        if np.any(B1):
            # vartheta_2_new = 0.5*asin(min(c^2/s^2,1))
            v2_new = 0.5 * np.arcsin(np.minimum(np.where(s != 0, (c * c) / (s * s), np.inf), 1.0))
            v2_new = np.clip(v2_new, 0.0, np.pi / 2.0)

            # If condition_satisfied and v2_new >= vartheta_2 → full [0, π/2]
            B1_full = B1 & cond_sat & (v2_new >= vartheta_2)
            if np.any(B1_full):
                for k in range(12):
                    if k % 2 == 0:
                        out[k][B1_full] = 0.0
                    else:
                        out[k][B1_full] = np.pi / 2.0
                remaining[B1_full] = False

            # Else → pattern [0, v2_new, π/2−v2_new, π/2] repeated 3 times
            B1_pat = B1 & remaining
            if np.any(B1_pat):
                for k in range(12):
                    r = k % 4
                    if r == 0:
                        val = 0.0
                    elif r == 1:
                        val = v2_new
                    elif r == 2:
                        val = np.pi / 2.0 - v2_new
                    else:  # r == 3
                        val = np.pi / 2.0
                    out[k][B1_pat] = np.where(np.broadcast_to(True, N), val, np.nan)[B1_pat]
                remaining[B1_pat] = False

        # B2: y0^2/2 > c^4
        B2 = B & (y0 * y0 / 2.0 > c ** 4) & remaining
        if np.any(B2):
            # upper = 0.5*asin( min(c^2/s^2,1) )
            v2_upper = 0.5 * np.arcsin(np.minimum(np.where(s != 0, (c * c) / (s * s), np.inf), 1.0))
            v2_upper = np.clip(v2_upper, 0.0, np.pi / 2.0)

            # lower: s2 = sqrt(y0^2/2 - c^4)/s^2 ; check domain like scalar, then clip to [0,1]
            with np.errstate(divide='ignore', invalid='ignore'):
                s2 = np.where(s != 0, np.sqrt(np.maximum((y0 * y0) / 2.0 - c ** 4, 0.0)) / (s * s), np.inf)
            invalid2 = (s2 > 1.0 + atol) | (s2 < -atol)
            s2_clip = np.clip(s2, 0.0, 1.0)
            v2_lower = 0.5 * np.arcsin(s2_clip)

            # Two subcases based on condition_satisfied
            B2_cond = B2 & cond_sat & ~invalid2
            if np.any(B2_cond):
                # (lower, upper), (π/2−upper, π/2−lower), (vartheta_2, π/2−vartheta_2) repeated twice
                for k in range(12):
                    r = k % 6
                    if r == 0:
                        val = v2_lower
                    elif r == 1:
                        val = v2_upper
                    elif r == 2:
                        val = np.pi / 2.0 - v2_upper
                    elif r == 3:
                        val = np.pi / 2.0 - v2_lower
                    elif r == 4:
                        val = vartheta_2
                    else:  # r == 5
                        val = np.pi / 2.0 - vartheta_2
                    out[k][B2_cond] = np.where(np.broadcast_to(True, N), val, np.nan)[B2_cond]
                remaining[B2_cond] = False

            B2_nocond = B2 & (~cond_sat) & ~invalid2 & remaining
            if np.any(B2_nocond):
                # (lower, upper), (π/2−upper, π/2−lower) repeated 3 times
                for k in range(12):
                    r = k % 4
                    if r == 0:
                        val = v2_lower
                    elif r == 1:
                        val = v2_upper
                    elif r == 2:
                        val = np.pi / 2.0 - v2_upper
                    else:  # r == 3
                        val = np.pi / 2.0 - v2_lower
                    out[k][B2_nocond] = np.where(np.broadcast_to(True, N), val, np.nan)[B2_nocond]
                remaining[B2_nocond] = False

            # Any indices with invalid2 stay NaN (mirrors scalar early-return None)

    # -------------------------
    # Branch C: final fallback if only condition_satisfied
    # -------------------------
    C = cond_sat & remaining
    if np.any(C):
        for k in range(12):
            if k % 2 == 0:
                out[k][C] = vartheta_2[C]
            else:
                out[k][C] = np.pi / 2.0 - vartheta_2[C]
        remaining[C] = False

    # Any still-remaining indices mirror scalar "print error and return None".
    # We keep them as NaN so your test can detect them if they occur.

    # return tuple(out)
    return np.stack(out, axis=1)  # shape (N,12)


def theta_A_interval_vec(beta, vartheta_0, vartheta_2, atol=1e-11):
    """
    Vectorized version of theta_A_interval.

    Inputs:
        beta, vartheta_0, vartheta_2 : 1D numpy arrays of equal length
    Returns:
        (theta_A_lower, theta_A_upper): two numpy arrays of same length
    """

    beta = np.asarray(beta)
    vartheta_0 = np.asarray(vartheta_0)
    vartheta_2 = np.asarray(vartheta_2)

    N = beta.size
    y0 = -beta / 2.0

    # Initialize outputs with NaN
    lower = np.full(N, np.nan)
    upper = np.full(N, np.nan)

    # Case 1: y0 ≤ 0 → (-π/4, π/4)
    mask_full = (y0 <= atol)
    lower[mask_full] = -np.pi / 4.0
    upper[mask_full] = np.pi / 4.0

    # Case 2: y0 > 0
    mask_pos = (y0 > atol)

    if np.any(mask_pos):
        c0 = np.cos(vartheta_0[mask_pos])
        s0 = np.sin(vartheta_0[mask_pos])
        sin2v2 = np.sin(2.0 * vartheta_2[mask_pos])

        inner_val = (c0 * c0) ** 2 + (s0 * s0) ** 2 * (sin2v2 ** 2)

        # Handle near-zero denominator
        valid_inner = inner_val > atol
        arg = np.full(inner_val.shape, np.nan)
        arg[valid_inner] = y0[mask_pos][valid_inner] / (
                np.sqrt(2.0) * np.sqrt(inner_val[valid_inner])
        )

        # Clip domain to [-1,1]
        arg = np.clip(arg, -1.0, 1.0)

        zeta0 = np.arccos(arg)
        zeta_star = np.arctan2(s0 * s0 * np.sin(2.0 * vartheta_2[mask_pos]), c0 * c0)

        abs_theta_A = np.abs(zeta_star + zeta0)
        abs_theta_A = np.minimum(abs_theta_A, np.pi / 4.0)

        lower[mask_pos] = -abs_theta_A
        upper[mask_pos] = abs_theta_A

    return lower, upper


def theta_B_interval_vec(beta, vartheta_0, vartheta_2, theta_A, atol=1e-5):
    """
    Vectorized version of theta_B_interval.
    Returns a single NumPy array of shape (4, N):
        [θB_pos_lower, θB_pos_upper, θB_neg_lower, θB_neg_upper]
    """

    beta = np.asarray(beta)
    vartheta_0 = np.asarray(vartheta_0)
    vartheta_2 = np.asarray(vartheta_2)
    theta_A = np.asarray(theta_A)
    N = beta.size

    y0 = -beta / 2.0

    # Output array: 4 × N
    out = np.full((4, N), np.nan)

    # ---------- Case 1: |y0| < atol ⇒ full (-π/4, π/4)
    mask_trivial = np.abs(y0) < atol
    if np.any(mask_trivial):
        out[:, mask_trivial] = np.array([[-np.pi / 4, np.pi / 4, -np.pi / 4, np.pi / 4]]).T

    # ---------- Case 2: remaining indices
    mask_rest = ~mask_trivial
    if not np.any(mask_rest):
        return out.T

    # Compute trigonometric components
    c0 = np.cos(vartheta_0[mask_rest])
    s0 = np.sin(vartheta_0[mask_rest])
    c2A = np.cos(2.0 * theta_A[mask_rest])
    sin2v2 = np.sin(2.0 * vartheta_2[mask_rest])

    # Compute the inner term and denominator for ζ0
    inner = np.maximum(c0 ** 4 + (s0 ** 4) * (sin2v2 ** 2), 0.0)
    denom = np.sqrt(2.0) * np.sqrt(inner)
    valid_inner = denom > atol

    # y0 / denom → argument of arccos
    arg = np.full_like(inner, np.nan)
    arg[valid_inner] = y0[mask_rest][valid_inner] / denom[valid_inner]
    arg = np.clip(arg, -1.0, 1.0)

    # ζ0 and ζ*
    zeta0 = np.arccos(arg)
    zeta_star = np.arctan2((s0 * s0) * np.sin(2.0 * vartheta_2[mask_rest]), (c0 * c0))

    # ---- Case cos(2θ_A) ≈ 0
    mask_c2A_small = np.abs(c2A) < atol
    if np.any(mask_c2A_small):
        cos_term = np.abs(np.cos(np.minimum(2.0 * zeta_star + 2.0 * zeta0, np.pi / 2.0)))
        full_mask = mask_c2A_small & (cos_term < atol)

        # Map local mask indices to absolute indices in full array
        abs_idx_full = np.nonzero(mask_rest)[0][full_mask]

        # Assign full-range twice for these indices
        out[:, abs_idx_full] = np.array([[-np.pi / 4, np.pi / 4, -np.pi / 4, np.pi / 4]]).T

        # Remaining valid cos(2θ_A)
        mask_valid_c2A = (~mask_c2A_small) & (~full_mask)
    else:
        mask_valid_c2A = np.ones_like(c2A, dtype=bool)

    # ---- Remaining (|cos(2θ_A)| ≥ atol)
    if np.any(mask_valid_c2A):
        z0v = zeta0[mask_valid_c2A]
        zv = zeta_star[mask_valid_c2A]
        c2v = c2A[mask_valid_c2A]

        # ratio_check = cos(max(2ζ*−2ζ0,0)) / cos(2θ_A)
        ratio_check = np.cos(np.maximum(2.0 * zv - 2.0 * z0v, 0.0)) / c2v
        single_branch = ratio_check > (1.0 - atol)

        # ---- Single-branch
        if np.any(single_branch):
            z0_s = z0v[single_branch]
            zs_s = zv[single_branch]
            c2A_s = c2v[single_branch]

            x = np.cos(np.minimum(2.0 * zs_s + 2.0 * z0_s, np.pi / 2.0)) / c2A_s
            x = np.clip(x, -1.0, 1.0)
            theta_B = 0.5 * np.arccos(x)

            # Map indices to full array positions
            abs_idx_single = np.nonzero(mask_rest)[0][mask_valid_c2A][single_branch]
            out[:, abs_idx_single] = np.vstack([-theta_B, theta_B, -theta_B, theta_B])

        # ---- Double-branch
        double_branch = ~single_branch
        if np.any(double_branch):
            z0_d = z0v[double_branch]
            zs_d = zv[double_branch]
            c2A_d = c2v[double_branch]

            x1 = np.cos(np.minimum(2.0 * zs_d + 2.0 * z0_d, np.pi / 2.0)) / c2A_d
            x1 = np.clip(x1, -1.0, 1.0)
            theta_B1 = 0.5 * np.arccos(x1)

            x2 = np.cos(np.maximum(2.0 * zs_d - 2.0 * z0_d, 0.0)) / c2A_d
            x2 = np.clip(x2, -1.0, 1.0)
            theta_B2 = 0.5 * np.arccos(x2)

            # Map indices to full array positions
            abs_idx_double = np.nonzero(mask_rest)[0][mask_valid_c2A][double_branch]

            # Our convention is:
            # positive branch endpoints, negative branch endpoints. We put the lower points first and upper bound later in each branch.
            # return positive-lower, positive-higher, negative-lower, negative-higher
            out[:, abs_idx_double] = np.vstack([theta_B2, theta_B1, -theta_B1, -theta_B2])

    return out.T


def varphi_0_interval_vec(beta, vartheta_0, vartheta_2, theta_A, theta_B, atol=5e-5):
    """
    Vectorized version of varphi_0_interval.

    Inputs:
        beta, vartheta_0, vartheta_2, theta_A, theta_B : 1D NumPy arrays (same length)
    Returns:
        (phi_lower, phi_upper): two arrays of same length
    """

    beta = np.asarray(beta)
    vartheta_0 = np.asarray(vartheta_0)
    vartheta_2 = np.asarray(vartheta_2)
    theta_A = np.asarray(theta_A)
    theta_B = np.asarray(theta_B)

    N = beta.size
    y0 = -beta / 2.0

    # Precompute trigonometric terms
    cv0 = np.cos(vartheta_0)
    sv0 = np.sin(vartheta_0)
    s2v = np.sin(2.0 * vartheta_2)
    c2A = np.cos(2.0 * theta_A)
    c2B = np.cos(2.0 * theta_B)
    sA, cA = np.sin(theta_A), np.cos(theta_A)
    sB, cB = np.sin(theta_B), np.cos(theta_B)

    # Preallocate outputs
    phi_lower = np.full(N, np.nan)
    phi_upper = np.full(N, np.nan)

    # Compute temp1, temp2
    temp1 = y0 - (sv0 ** 2) * s2v * np.sqrt(np.maximum(0.0, 1.0 - c2A * c2B))
    temp2 = np.sqrt(2.0) * (cv0 ** 2) * cA * cB

    # --- Case 1: temp1 <= temp2  ⇒ φ₀ ∈ [0, π]
    mask_case1 = (temp1 <= temp2 + atol)
    phi_lower[mask_case1] = 0.0
    phi_upper[mask_case1] = np.pi

    # --- Case 2: s_{θA} s_{θB} c_{vartheta_0} ≈ 0 ⇒ invalid (None)
    mask_invalid = np.abs(sA * sB * cv0) < atol
    temp_delet=np.abs(sA * sB * cv0)
    mask_remaining = (~mask_case1) & (~mask_invalid)

    # --- Case 3: Compute valid φ₀ range
    if np.any(mask_remaining):
        y0_r = y0[mask_remaining]
        sv0_r = sv0[mask_remaining]
        cv0_r = cv0[mask_remaining]
        s2v_r = s2v[mask_remaining]
        c2A_r = c2A[mask_remaining]
        c2B_r = c2B[mask_remaining]
        sA_r, cA_r = sA[mask_remaining], cA[mask_remaining]
        sB_r, cB_r = sB[mask_remaining], cB[mask_remaining]

        temp1_r = y0_r - (sv0_r ** 2) * s2v_r * np.sqrt(np.maximum(0.0, 1.0 - c2A_r * c2B_r))
        temp2_r = np.sqrt(2.0) * (cv0_r ** 2) * cA_r * cB_r

        numer = np.sqrt(np.maximum(0.0, temp1_r ** 2 - temp2_r ** 2))
        denom = np.sqrt(2.0) * np.abs(sA_r * sB_r) * (cv0_r ** 2)

        # Avoid division by zero
        arg = np.zeros_like(numer)
        valid_denom = denom > atol
        arg[valid_denom] = numer[valid_denom] / denom[valid_denom]

        # Clip argument to [0,1]
        arg = np.clip(arg, 0.0, 1.0)

        phi = np.arcsin(arg)

        phi_lower[mask_remaining] = phi
        phi_upper[mask_remaining] = np.pi - phi

    return phi_lower, phi_upper


def vartheta_1_interval_vec(beta, vartheta_0, vartheta_2, theta_A, theta_B, varphi_0, atol=1e-2):
    """
    Vectorized version of vartheta_1_interval.
    Returns a NumPy array of shape (12, N), consistent with other interval functions.
    """

    beta = np.asarray(beta)
    vartheta_0 = np.asarray(vartheta_0)
    vartheta_2 = np.asarray(vartheta_2)
    theta_A = np.asarray(theta_A)
    theta_B = np.asarray(theta_B)
    varphi_0 = np.asarray(varphi_0)
    N = beta.size

    # ---- Precompute quantities ----
    y0 = -beta / 2.0
    cv0 = np.cos(vartheta_0)
    sv0 = np.sin(vartheta_0)
    s2v2 = np.sin(2.0 * vartheta_2)
    c2A = np.cos(2.0 * theta_A)
    c2B = np.cos(2.0 * theta_B)
    sA, cA = np.sin(theta_A), np.cos(theta_A)
    sB, cB = np.sin(theta_B), np.cos(theta_B)
    c2A2B = c2A * c2B

    # ---- Denominator ----
    denom = np.sqrt(2.0) * (cv0 ** 2) * np.sqrt(cA ** 2 * cB ** 2 + (sA ** 2) * (sB ** 2) * (np.sin(varphi_0) ** 2))

    # Initialize output: 12 × N array filled with NaN
    out = np.full((12, N), np.nan)

    # ---- Case denom < atol ----
    mask_small = denom < atol
    if np.any(mask_small):
        # Return (-π/2, π/2) * 6 (12 total values)
        out[:, mask_small] = np.tile(np.array([-np.pi / 2, np.pi / 2] * 6)[:, None], (1, np.count_nonzero(mask_small)))

    # ---- Remaining valid entries ----
    mask_valid = ~mask_small
    if not np.any(mask_valid):
        return out.T

    # Extract valid entries
    y0v = y0[mask_valid]
    sv0v = sv0[mask_valid]
    s2v2v = s2v2[mask_valid]
    c2Av = c2A[mask_valid]
    c2Bv = c2B[mask_valid]
    sAv, cAv = sA[mask_valid], cA[mask_valid]
    sBv, cBv = sB[mask_valid], cB[mask_valid]
    c2A2Bv = c2A2B[mask_valid]
    denomv = denom[mask_valid]

    # Clip c2A2B into [0,1] range
    c2A2Bv = np.clip(c2A2Bv, 0.0, 1.0)

    # vartheta_1^(0)
    vartheta_1_0 = 0.5 * np.arctan2(sAv * sBv * np.sin(varphi_0[mask_valid]), cAv * cBv)

    temp = (sv0v ** 2) * s2v2v * np.sqrt(np.maximum(0.0, 1.0 - c2Av * c2Bv))

    argBig = np.clip((y0v - temp) / denomv, -1.0, 1.0)
    argSmall = np.clip((y0v + temp) / denomv, -1.0, 1.0)

    angleBig = 0.5 * np.arccos(argBig)
    angleSmall = 0.5 * np.arccos(argSmall)

    # ---- Case 1: angleBig + vartheta_1_0 < π/2 ----
    mask_case1 = (angleBig + vartheta_1_0) < (np.pi / 2)
    mask_case2 = ~mask_case1

    # --- Absolute index mapping to the full array (CRUCIAL FIX) ---
    abs_idx_valid = np.nonzero(mask_valid)[0]
    abs_idx_case1 = abs_idx_valid[mask_case1]
    abs_idx_case2 = abs_idx_valid[mask_case2]

    # ---- Case 1 branch
    if np.any(mask_case1):
        vals = np.stack([
                            -angleBig - vartheta_1_0,
                            -angleSmall - vartheta_1_0,
                            angleSmall - vartheta_1_0,
                            angleBig - vartheta_1_0
                        ] * 3, axis=0)
        out[:, abs_idx_case1] = vals[:, mask_case1]

    # ---- Case 2 branch
    if np.any(mask_case2):
        vals2 = np.stack([
                             -np.pi / 2 * np.ones_like(angleBig),
                             -angleSmall - vartheta_1_0,
                             angleSmall - vartheta_1_0,
                             angleBig - vartheta_1_0,
                             -angleBig - vartheta_1_0 + np.pi,
                             np.pi / 2 * np.ones_like(angleBig)
                         ] * 2, axis=0)
        out[:, abs_idx_case2] = vals2[:, mask_case2]

    return out.T


def varphi_d_points_vec(beta, vartheta_0, vartheta_2, theta_A, theta_B, vartheta_1, varphi_0, atol=1e-12):
    """
    Vectorized version of varphi_d_points.
    Returns two NumPy arrays of length N:
        varphi_d_plus, varphi_d_minus
    """

    # Ensure inputs are NumPy arrays

    print("varphi_d_points_vec beta: ", beta[68])

    beta = np.asarray(beta)
    vartheta_0 = np.asarray(vartheta_0)
    vartheta_2 = np.asarray(vartheta_2)
    theta_A = np.asarray(theta_A)
    theta_B = np.asarray(theta_B)
    vartheta_1 = np.asarray(vartheta_1)
    varphi_0 = np.asarray(varphi_0)

    # Precompute trigonometric shorthands
    s_v0, c_v0 = np.sin(vartheta_0), np.cos(vartheta_0)
    s_2v2 = np.sin(2.0 * vartheta_2)
    s_tA, c_tA = np.sin(theta_A), np.cos(theta_A)
    s_tB, c_tB = np.sin(theta_B), np.cos(theta_B)
    s_v1, c_v1 = np.sin(vartheta_1), np.cos(vartheta_1)
    s_p0 = np.sin(varphi_0)
    c2A, c2B = np.cos(2.0 * theta_A), np.cos(2.0 * theta_B)

    # Base phase offset
    varphi_d_base = np.arctan2(np.sin(theta_B + theta_A), np.sin(theta_B - theta_A))

    # Numerator and denominator
    numerator = (
            beta
            + 2.0 * np.sqrt(2.0) * (c_v0 ** 2)
            * (c_tA * c_tB * np.cos(2.0 * vartheta_1)
               - s_tA * s_tB * np.sin(2.0 * vartheta_1) * s_p0)
    )
    denominator = 2.0 * (s_v0 ** 2) * s_2v2 * np.sqrt(np.maximum(0.0, 1.0 - c2A * c2B))

    # Mask for normal (non-degenerate) cases
    mask_valid = (
            (np.abs(vartheta_0) > atol)
            & (np.abs(vartheta_2) > atol)
            & (np.abs(vartheta_2 - np.pi / 2) > atol)
            & ~((np.abs(theta_A) < atol) & (np.abs(theta_B) < atol))
    )

    # Initialize outputs
    varphi_d_plus = np.zeros_like(beta)
    varphi_d_minus = np.zeros_like(beta)

    # Compute only for valid entries
    if np.any(mask_valid):
        arg = -numerator[mask_valid] / denominator[mask_valid]
        arg = np.clip(arg, -1.0, 1.0)
        acos_term = np.arccos(arg)

        varphi_d_plus_raw = varphi_d_base[mask_valid] + acos_term
        varphi_d_minus_raw = varphi_d_base[mask_valid] - acos_term

        two_pi = 2.0 * np.pi
        varphi_d_plus[mask_valid] = varphi_d_plus_raw - two_pi * np.floor((varphi_d_plus_raw + np.pi) / two_pi)
        varphi_d_minus[mask_valid] = varphi_d_minus_raw - two_pi * np.floor((varphi_d_minus_raw + np.pi) / two_pi)

        theta_A, theta_B, vartheta_0, vartheta_1, vartheta_2, varphi_0, varphi_d = np.array(
            [theta_A[68]]), \
            np.array([theta_B[68]]), \
            np.array([vartheta_0[68]]), \
            np.array([vartheta_1[68]]), \
            np.array([vartheta_2[68]]), \
            np.array([varphi_0[68]]), \
            np.array([varphi_d_plus[68]])

        computed_beta = compute_beta(vartheta_0, vartheta_1, vartheta_2, theta_A, theta_B, varphi_0, varphi_d)

        print(f"in computing varphi_points, computed_beta is {computed_beta}")
        print(f"in, computing varphi_points, we have vartheta_0, vartheta_1, vartheta_2, theta_A, theta_B, varphi_0, varphi_d = {vartheta_0, vartheta_1, vartheta_2, theta_A, theta_B, varphi_0, varphi_d}")


    # For degenerate entries, they remain 0.0 (as per rule)
    return varphi_d_plus, varphi_d_minus
