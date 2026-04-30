import numpy as np

def Fidel_func_3D(theta_perp, theta_n, phi, c_r, c_i, ct_1, ct_2, xi_3, delta):
    return ((c_r**2 + c_i**2) * np.cos(phi/2)**2
            + np.cos(theta_perp)**2 *
              (ct_1**2 * np.cos(theta_n)**2 +
               ct_2**2 * np.sin(theta_n)**2) *
              np.sin(phi/2)**2
            - xi_3 * np.cos(theta_perp) * np.cos(theta_n + delta) * np.sin(phi))

def bisection_vec(theta_perp_max, theta_n_max, phi_max,
              theta_perp_current, theta_n_current, phi_current,
              c_r, c_i, ct_1, ct_2, xi_3, delta,
              target, atol=1e-10, maxiter=20):

    # --- endpoint check (inline, no res_max variable) ---
    if np.any(Fidel_func_3D(theta_perp_max, theta_n_max, phi_max,
                            c_r, c_i, ct_1, ct_2, xi_3, delta) <= target):
        fidel_max = Fidel_func_3D(theta_perp_max, theta_n_max, phi_max,
                          c_r, c_i, ct_1, ct_2, xi_3, delta)
        bad = fidel_max <= target
        if np.any(bad):
            raise ValueError(f"'max' endpoint violates Fidel > target at indices {np.where(bad)} "
                             f"with values {fidel_max[bad]}")


    # --- which indices already satisfy the condition (inline, no res_cur variable) ---
    converged = Fidel_func_3D(theta_perp_current, theta_n_current, phi_current,
                              c_r, c_i, ct_1, ct_2, xi_3, delta) >= target

    N = np.size(converged)

    theta_perp_sol = np.empty(N)
    theta_n_sol = np.empty(N)
    phi_sol = np.empty(N)

    # assign max endpoint where converged already true
    theta_perp_sol[converged] = theta_perp_max[converged]
    theta_n_sol[converged] = theta_n_max[converged]
    phi_sol[converged] = phi_max[converged]

    # active indices = those that require bisection
    active = ~converged
    if not np.any(active):
        return theta_perp_sol, theta_n_sol, phi_sol

    # initialize t bounds
    t_lo = np.zeros(N)
    t_hi = np.ones(N)

    # shortest angular path for phi
    dphi = ((phi_max - phi_current + np.pi) % (2*np.pi)) - np.pi

    # --- bisection loop (vectorized) ---
    for _ in range(maxiter):

        if not np.any(active):
            break

        t_mid = 0.5 * (t_lo + t_hi)

        theta_perp_mid = theta_perp_current + t_mid * (theta_perp_max - theta_perp_current)
        theta_n_mid    = theta_n_current    + t_mid * (theta_n_max    - theta_n_current)
        phi_mid        = phi_current        + t_mid * dphi
        phi_mid        = (phi_mid + np.pi) % (2*np.pi) - np.pi

        # --- ONLY residual needed (matches scalar code) ---
        res_mid = Fidel_func_3D(theta_perp_mid, theta_n_mid, phi_mid,
                                c_r, c_i, ct_1, ct_2, xi_3, delta) - target

        # convergence mask
        conv_now = (np.abs(res_mid) <= atol) & active
        if np.any(conv_now):
            theta_perp_sol[conv_now] = theta_perp_mid[conv_now]
            theta_n_sol[conv_now]    = theta_n_mid[conv_now]
            phi_sol[conv_now]        = phi_mid[conv_now]
            active[conv_now] = False

        # hi/lo masks exactly as scalar logic
        hi_mask = (res_mid > 0) & active
        lo_mask = ~hi_mask & active

        t_hi[hi_mask] = t_mid[hi_mask]
        t_lo[lo_mask] = t_mid[lo_mask]

    # final midpoint for still-active indices
    if np.any(active):
        t_mid = 0.5 * (t_lo + t_hi)
        theta_perp_mid = theta_perp_current + t_mid * (theta_perp_max - theta_perp_current)
        theta_n_mid    = theta_n_current    + t_mid * (theta_n_max    - theta_n_current)
        phi_mid        = phi_current        + t_mid * dphi
        phi_mid        = (phi_mid + np.pi) % (2*np.pi) - np.pi

        theta_perp_sol[active] = theta_perp_mid[active]
        theta_n_sol[active]    = theta_n_mid[active]
        phi_sol[active]        = phi_mid[active]

    return theta_perp_sol, theta_n_sol, phi_sol


def orthogonalize_triplet_vec(c, atol=1e-9):
    """
    Vectorized version of orthogonalize_triplet.
    Handles the same four cases as the scalar code:

      CASE A  (no axis)            : ct_real≈0 and ct_imag≈0
      CASE B  (real zero before φ) : ct_real≈0 < ct_imag
      CASE C  (imag zero before φ) : ct_imag≈0 < ct_real
      CASE P  (phase needed)       : neither A nor B nor C

         Inside P:
         CASE B2 (real zero after φ)
         CASE C2 (imag zero after φ)
         CASE D  (general 2-axis)

    All masks & order match the scalar code exactly.
    No idx, no mask_rest, no unnecessary variables.
    """

    c = np.asarray(c)
    N = len(c)

    # Singlet part
    c0 = c[:, 0]

    # Triplet (x,y,z)
    c_trip = c[:, 1:]

    # Initial real/imag triplet components
    real0 = np.real(c_trip)
    imag0 = np.imag(c_trip)

    ct_real0 = np.linalg.norm(real0, axis=1)
    ct_imag0 = np.linalg.norm(imag0, axis=1)

    # Output arrays
    real_axis = np.zeros((N, 3))
    imag_axis = np.zeros((N, 3))
    perp_axis = np.zeros((N, 3))
    temp_axis = np.zeros((N, 3))

    c_r = np.zeros(N)
    c_i = np.zeros(N)

    ct_real_vec = np.zeros((N, 3))
    ct_imag_vec = np.zeros((N, 3))

    ct_real = np.zeros(N)
    ct_imag = np.zeros(N)

    if_2_axis = np.zeros(N, dtype=bool)
    if_bad = np.zeros(N, dtype=bool)

    # ============================================================
    # CASE A: both axes ≈ 0 (same as scalar code)
    # ============================================================
    maskA = (ct_real0 < atol) & (ct_imag0 < atol)
    if np.any(maskA):
        # Arbitrary orthonormal frame
        real_axis[maskA] = np.array([1, 0, 0])
        imag_axis[maskA] = np.array([0, 1, 0])
        perp_axis[maskA] = np.array([0, 0, 1])

        # Singlet unchanged
        c_r[maskA] = np.real(c0[maskA])
        c_i[maskA] = np.imag(c0[maskA])

    # ============================================================
    # CASE B: real0≈0 but imag0 not → promote imaginary axis
    # ============================================================
    maskB = (~maskA) & (ct_real0 < atol) & (ct_imag0 >= atol)
    if np.any(maskB):

        # real := imag / ‖imag‖
        real_axis[maskB] = imag0[maskB] / ct_imag0[maskB, None]
        ct_real[maskB] = ct_imag0[maskB]
        ct_imag[maskB] = 0

        # Choose orthogonal imaginary axis
        temp_axis[maskB] = np.cross(real_axis[maskB], np.array([0, 1, 0]))
        if_bad = (np.linalg.norm(temp_axis, axis=1) < atol) & maskB
        if np.any(if_bad):
            temp_axis[if_bad] = np.cross(real_axis[if_bad], np.array([0, 0, 1]))
        imag_axis[maskB] = temp_axis[maskB] / np.linalg.norm(temp_axis[maskB], axis=1)[:, None]

        # Singlet swap
        c_i[maskB] = -np.real(c0[maskB])
        c_r[maskB] = np.imag(c0[maskB])

    # ============================================================
    # CASE C: imag0≈0 but real0 not → normalize real axis
    # ============================================================
    maskC = (~maskA) & (~maskB) & (ct_imag0 < atol) & (ct_real0 >= atol)
    if np.any(maskC):

        real_axis[maskC] = real0[maskC] / ct_real0[maskC, None]
        ct_real[maskC] = ct_real0[maskC]
        ct_imag[maskC] = 0

        # Choose orthogonal imaginary axis
        temp_axis[maskC] = np.cross(real_axis[maskC], np.array([1, 0, 0]))
        if_bad = np.zeros(N, dtype=bool)
        if_bad = (np.linalg.norm(temp_axis, axis=1) < atol) & maskC
        if np.any(if_bad):
            temp_axis[if_bad] = np.cross(real_axis[if_bad], np.array([0, 0, 1]))
        imag_axis[maskC] = temp_axis[maskC] / np.linalg.norm(temp_axis[maskC], axis=1)[:, None]

        # Singlet unchanged
        c_r[maskC] = np.real(c0[maskC])
        c_i[maskC] = np.imag(c0[maskC])

    # ============================================================
    # CASE G: remaining states → must compute global phase
    # ============================================================
    maskG = ~(maskA | maskB | maskC)
    if np.any(maskG):

        cx = np.abs(c_trip[:, 0])
        cy = np.abs(c_trip[:, 1])
        cz = np.abs(c_trip[:, 2])

        varphi_x = np.angle(c_trip[:, 0])
        varphi_y = np.angle(c_trip[:, 1])
        varphi_z = np.angle(c_trip[:, 2])

        sin_sum = cx ** 2 * np.sin(2 * varphi_x) + cy ** 2 * np.sin(2 * varphi_y) + cz ** 2 * np.sin(2 * varphi_z)
        cos_sum = cx ** 2 * np.cos(2 * varphi_x) + cy ** 2 * np.cos(2 * varphi_y) + cz ** 2 * np.cos(2 * varphi_z)

        global_phase = np.zeros(N)
        mask_phase = ~((np.abs(sin_sum) < atol) & (np.abs(cos_sum) < atol))

        # print(mask_phase)

        global_phase[mask_phase] = 0.5 * np.arctan2(-sin_sum[mask_phase], cos_sum[mask_phase])

        # Rotate triplet
        c_trip_new = c_trip * np.exp(1j * global_phase)[:, None]

        ct_real_vec[maskG] = np.real(c_trip_new[maskG])
        ct_imag_vec[maskG] = np.imag(c_trip_new[maskG])

        ct_real[maskG] = np.linalg.norm(ct_real_vec[maskG], axis=1)
        ct_imag[maskG] = np.linalg.norm(ct_imag_vec[maskG], axis=1)

        # -----------------------
        # CASE B2: real disappears
        # -----------------------
        maskB2 = maskG & (ct_real < atol)

        if np.any(maskB2):

            real_axis[maskB2] = ct_imag_vec[maskB2] / ct_imag[maskB2, None]
            ct_real[maskB2] = ct_imag[maskB2]
            ct_imag[maskB2] = 0

            temp_axis[maskB2] = np.cross(real_axis[maskB2], np.array([0, 1, 0]))
            if_bad = np.zeros(N, dtype=bool)
            if_bad = (np.linalg.norm(temp_axis, axis=1) < atol) & maskB2
            if np.any(if_bad):
                temp_axis[if_bad] = np.cross(real_axis[if_bad], np.array([0, 0, 1]))
            imag_axis[maskB2] = temp_axis[maskB2] / np.linalg.norm(temp_axis[maskB2], axis=1)[:, None]

            # singlet rotates with extra -i
            c_rot = -1j * c0[maskB2] * np.exp(1j * global_phase[maskB2])
            c_r[maskB2] = np.real(c_rot)
            c_i[maskB2] = np.imag(c_rot)

        # -----------------------
        # CASE C2: imag disappears
        # -----------------------
        if_bad = np.zeros(N, dtype=bool)
        maskC2 = maskG & (~maskB2) & (ct_imag < atol)
        if np.any(maskC2):

            real_axis[maskC2] = ct_real_vec[maskC2] / ct_real[maskC2, None]
            ct_imag[maskC2] = 0

            temp_axis[maskC2] = np.cross(real_axis[maskC2], np.array([1, 0, 0]))
            if_bad = np.zeros(N, dtype=bool)
            if_bad = (np.linalg.norm(temp_axis, axis=1) < atol) & maskC2
            if np.any(if_bad):
                temp_axis[if_bad] = np.cross(real_axis[if_bad], np.array([0, 0, 1]))
            imag_axis[maskC2] = temp_axis[maskC2] / np.linalg.norm(temp_axis[maskC2], axis=1)[:, None]

            c_rot = c0[maskC2] * np.exp(1j * global_phase[maskC2])
            c_r[maskC2] = np.real(c_rot)
            c_i[maskC2] = np.imag(c_rot)

        # -----------------------
        # CASE D: true 2-axis
        # -----------------------
        maskD = maskG & (~maskB2) & (~maskC2)
        if np.any(maskD):
            real_axis[maskD] = ct_real_vec[maskD] / ct_real[maskD, None]
            imag_axis[maskD] = ct_imag_vec[maskD] / ct_imag[maskD, None]

            c_rot = c0[maskD] * np.exp(1j * global_phase[maskD])
            c_r[maskD] = np.real(c_rot)
            c_i[maskD] = np.imag(c_rot)

            if_2_axis[maskD] = True

    p = np.cross(real_axis, imag_axis)
    perp_axis = p / np.linalg.norm(p, axis=1)[:, None]

    return c_r, c_i, ct_real, ct_imag, real_axis, imag_axis, perp_axis, if_2_axis


def Find_Maxima_vec(xi_0, xi_1, xi_2, xi_3, delta, atol=1e-12):
    N = len(delta)

    # ============================================================
    # 1. Polynomial coefficients
    # ============================================================
    c_delta = np.cos(delta)
    s_delta = np.sin(delta)

    a5 = -(xi_3 ** 2) * s_delta * (c_delta ** 2)
    a4 = -8 * xi_2 * (xi_1 + xi_2) * c_delta + (xi_3 ** 2) * c_delta * (3 * c_delta ** 2 - 2)
    a3 = -8 * xi_2 * (xi_1 - xi_2) * s_delta + (xi_3 ** 2) * s_delta * (2 * c_delta ** 2 - 1)
    a2 = -8 * xi_2 * (xi_1 + xi_2) * c_delta + (xi_3 ** 2) * c_delta * (2 * c_delta ** 2 - 1)
    a1 = -8 * xi_2 * (xi_1 - xi_2) * s_delta + (xi_3 ** 2) * s_delta * (3 * c_delta ** 2 - 1)
    a0 = (xi_3 ** 2) * c_delta * (s_delta ** 2)

    coeffs = np.stack([a5, a4, a3, a2, a1, a0], axis=1)  # (N,6)

    # ============================================================
    # 2. Polynomial roots (simple masked hybrid)
    #     - compute vectorized companion/eig only for safe rows
    #     - loop over unsafe rows and use np.roots(trimmed)
    # ============================================================

    # make mask separating safe vs unsafe rows
    safe = np.abs(coeffs[:, 0]) > atol  # True where a5 is not small and coeffs finite
    N_safe = np.sum(safe)

    unsafe_idx = np.where(~safe)[0]

    # prepare output
    roots = np.full((N, 5), np.nan + 0j, dtype=complex)

    # ---- 2a (unchanged logic) but only on safe rows ----

    # compute Normalized_coeffs only for safe rows to avoid divide-by-zero
    Normalized_coeffs_safe = coeffs[safe, 1:] / coeffs[safe, 0][:, None]

    Companion = np.zeros((N_safe, 5, 5), float)
    Companion[:, 0, :] = -Normalized_coeffs_safe
    Companion[:, np.arange(1, 5), np.arange(0, 4)] = 1.0

    roots[safe] = np.linalg.eigvals(Companion)  # (n_safe,5)

    # ---- 2b: handle unsafe rows with a simple loop using np.roots ----
    for i in unsafe_idx:
        c = coeffs[i]  # [a5, a4, a3, a2, a1, a0]
        try:
            r = np.roots(c)  # np.roots auto-handles leading zeros
        except Exception:
            continue

        k = min(len(r), 5)
        roots[i, :k] = r[:k]

    '''
    # ============================================================
    # 2a. Companion matrix batch root solving  (OLD) 
    # ============================================================
    Normalized_coeffs = coeffs[:,1:] / coeffs[:,0][:,None]    # normalize leading coefficient

    Companion = np.zeros((N,5,5), float)
    Companion[:,0,:] = -Normalized_coeffs
    Companion[:, np.arange(1,5), np.arange(0,4)] = 1.0

    roots = np.linalg.eigvals(Companion)   # (N,5)
    '''

    # ---- 2c: keeping only real roots ----

    is_real = (np.abs(roots.imag) < atol)
    t_real = roots.real * is_real

    # theta_poly and phi_poly contains only the solutions due to polynomial root not those due to special cases
    theta_poly = np.arctan(t_real)  # (N,5)

    # φ for polynomial roots
    num = xi_3[:, None] * np.sin(delta[:, None] + theta_poly)
    den = 2 * xi_2[:, None] * np.sin(2 * theta_poly)

    phi_poly = 2 * np.arctan2(num, den)
    phi_poly = (phi_poly + np.pi) % (2 * np.pi) - np.pi

    # ============================================================
    # 3. Candidate arrays (N,20)
    # ============================================================
    theta_n = np.zeros((N, 20))
    phi = np.zeros((N, 20))
    MASK = np.zeros((N, 20), dtype=bool)

    # polynomial candidates
    theta_n[:, 0:5] = theta_poly
    phi[:, 0:5] = phi_poly
    MASK[:, 0:5] = is_real

    # slot 5: (any,0)
    theta_n[:, 5] = 0.0
    phi[:, 5] = 0.0
    MASK[:, 5] = True

    # ============================================================
    # 4. MASKS (replacing isclose with |x|<atol)
    # ============================================================
    m_xi2_0 = (np.abs(xi_2) < atol)
    m_xi3_0 = (np.abs(xi_3) < atol)

    m_delta_0 = (np.abs(delta) < atol)
    m_delta_pi = (np.abs(delta - np.pi) < atol)
    m_dp2 = (np.abs(delta - np.pi / 2) < atol)
    m_dm2 = (np.abs(delta + np.pi / 2) < atol)

    # ============================================================
    # slot 6–7: xi2 = 0 & xi3 ≠ 0
    # ============================================================
    m67 = m_xi2_0 & (~m_xi3_0)
    phi_val = np.arctan2(1.0, -xi_1 / xi_3)

    theta_n[:, 6] = -delta
    phi[:, 6] = phi_val
    MASK[:, 6] = m67

    theta_n[:, 7] = -delta
    phi[:, 7] = (phi_val + 2 * np.pi) % (2 * np.pi) - np.pi
    MASK[:, 7] = m67

    # ============================================================
    # slot 8–9: xi2 = 0 → (-δ ± π/2, π)
    # ============================================================
    th_pos = -delta + np.pi / 2
    th_neg = -delta - np.pi / 2
    th_sel = np.where(-delta < 0, th_pos, th_neg)

    theta_n[:, 8] = th_sel
    phi[:, 8] = np.pi
    MASK[:, 8] = m_xi2_0

    theta_n[:, 9] = th_sel
    phi[:, 9] = np.pi
    MASK[:, 9] = False  # unused in original logic

    # ============================================================
    # slot 10–11: xi3 = 0
    # ============================================================
    theta_n[:, 10] = 0.0
    phi[:, 10] = np.pi
    MASK[:, 10] = m_xi3_0

    theta_n[:, 11] = np.pi / 2
    phi[:, 11] = np.pi
    MASK[:, 11] = m_xi3_0

    # ============================================================
    # slot 12–13: delta = 0
    # ============================================================
    val0 = np.arctan2(xi_3, xi_2 - xi_1)
    theta_n[:, 12] = 0.0
    phi[:, 12] = val0
    MASK[:, 12] = m_delta_0

    theta_n[:, 13] = 0.0
    phi[:, 13] = (val0 + 2 * np.pi) % (2 * np.pi) - np.pi
    MASK[:, 13] = m_delta_0

    # ============================================================
    # slot 14–15: delta = π
    # ============================================================
    valpi = np.arctan2(-xi_3, xi_2 - xi_1)
    theta_n[:, 14] = 0.0
    phi[:, 14] = valpi
    MASK[:, 14] = m_delta_pi

    theta_n[:, 15] = 0.0
    phi[:, 15] = (valpi + 2 * np.pi) % (2 * np.pi) - np.pi
    MASK[:, 15] = m_delta_pi

    # ============================================================
    # slot 16–17: delta = ±π/2
    # ============================================================
    vdp = np.arctan2(-xi_3, -(xi_1 + xi_2))
    vdm = np.arctan2(xi_3, -(xi_1 + xi_2))

    theta_n[:, 16] = np.pi / 2
    phi[:, 16] = vdp
    MASK[:, 16] = m_dp2

    theta_n[:, 17] = np.pi / 2
    phi[:, 17] = vdm
    MASK[:, 17] = m_dm2

    # ============================================================
    # slot 18: delta = ±π/2 → (0,π)
    # ============================================================
    m18 = m_dp2 | m_dm2
    theta_n[:, 18] = 0.0
    phi[:, 18] = np.pi
    MASK[:, 18] = m18

    # ============================================================
    # slot 19: delta = 0 or π → (π/2, π)
    # ============================================================
    m19 = m_delta_0 | m_delta_pi
    theta_n[:, 19] = np.pi / 2
    phi[:, 19] = np.pi
    MASK[:, 19] = m19

    # ============================================================
    # 5. Fidelity
    # ============================================================
    fidel = (
            xi_0[:, None]
            + xi_1[:, None] * np.cos(phi)
            + xi_2[:, None] * np.cos(2 * theta_n)
            - xi_2[:, None] * np.cos(phi) * np.cos(2 * theta_n)
            - xi_3[:, None] * np.cos(delta[:, None] + theta_n) * np.sin(phi)
    )

    fidel = np.where(MASK, fidel, -np.inf)

    # ============================================================
    # 6. Argmax
    # ============================================================
    idx = np.argmax(fidel, axis=1)
    theta_max = theta_n[np.arange(N), idx]
    phi_max = phi[np.arange(N), idx]

    ### temp delet
    # print(f" maximum fidle: {fidel}")
    ### temp delet

    # ============================================================
    # 7. Range correction
    # ============================================================
    cond1 = (phi_max < 0) & (theta_max <= 0)
    cond2 = (phi_max < 0) & (theta_max > 0)

    theta_max = np.where(cond1, theta_max + np.pi, theta_max)
    phi_max = np.where(cond1, -phi_max, phi_max)

    theta_max = np.where(cond2, theta_max - np.pi, theta_max)
    phi_max = np.where(cond2, -phi_max, phi_max)

    # print(f"theta_max, phi_max: {theta_max, phi_max}")

    return theta_max, phi_max


def solve_phi_vec(theta_n, xi_0, xi_1, xi_2, xi_3, delta, threshold,
                  atol=1e-12):
    """
    Vectorized version of solve_phi.

    Instead of enforcing exactly one φ in (0, π],
    we return the smaller valid φ whenever there are two.


    Parameters
    ----------
    theta_n, xi_0, xi_1, xi_2, xi_3, delta, threshold : arrays of shape (N,)
    atol  : numerical tolerance for clamping
    tol   : small tolerance for intermediary checks

    Returns
    -------
    phi : array (N,)
        The unique φ in (0, π] for each input index.
    """

    # ============================================================
    # 1. Compute numerator and denominator of the "val" expression
    # ============================================================

    cos2 = np.cos(2 * theta_n)
    cos_d = np.cos(delta + theta_n)

    denom = np.sqrt((xi_1 - xi_2 * cos2) ** 2 + (xi_3 * cos_d) ** 2)

    # numerical safety: denom must not be zero
    if np.any(denom < atol):
        raise ValueError("Denominator too small; invalid configuration.")

    val = (threshold ** 2 - xi_0 - xi_2 * cos2) / denom

    # ============================================================
    # 2. Clamp val to [-1,1] only if inside tolerance
    # ============================================================
    # mask where val is slightly > 1 within atol
    mask_hi = (val > 1) & (np.abs(val - 1) < atol)
    mask_lo = (val < -1) & (np.abs(val + 1) < atol)

    val = np.where(mask_hi, 1.0, val)
    val = np.where(mask_lo, -1.0, val)

    # if still outside [-1,1], that's a true error
    if np.any(val > 1) or np.any(val < -1):
        if_bad = np.where((val > 1) | (val < -1))[0][:10]
        raise ValueError(f"cos argument out of [-1,1] at indices {if_bad} and value is {val[if_bad]}")

    # ============================================================
    # 3. Compute phase offset: atan2 term
    # ============================================================
    offset = np.arctan2(xi_3 * cos_d, xi_1 - xi_2 * cos2)

    # ============================================================
    # 4. Compute two branches phi0, phi1
    # ============================================================
    acos_val = np.arccos(val)

    phi0 = acos_val - offset
    phi1 = -acos_val - offset

    # print(f"phi0, phi1: {phi0, phi1}")

    # Wrap to (0,2π)
    phi0 = (phi0 + 2 * np.pi) % (2 * np.pi)
    phi1 = (phi1 + 2 * np.pi) % (2 * np.pi)

    # ============================================================
    # 5. Identify which solutions fall into (0, π]
    # ============================================================
    in0 = (phi0 > 0) & (phi0 <= np.pi)
    in1 = (phi1 > 0) & (phi1 <= np.pi)

    # For each index, valid φ are:
    # - φ0 if in0
    # - φ1 if in1
    # Possibly both!
    # ============================================================
    # 6. Choose φ:
    #    - If both valid: choose smaller φ (correct physical rotation)
    #    - If one valid: choose that one
    #    - If neither valid: error
    # ============================================================

    # Initialize output
    phi = np.zeros_like(phi0)

    # Case 1: only φ0 valid
    mask0 = in0 & (~in1)
    phi[mask0] = phi0[mask0]

    # Case 2: only φ1 valid
    mask1 = in1 & (~in0)
    phi[mask1] = phi1[mask1]

    # Case 3: both valid → choose smaller φ
    mask_both = in0 & in1
    phi_both = np.minimum(phi0[mask_both], phi1[mask_both])
    phi[mask_both] = phi_both

    # Case 4: neither valid → error
    mask_none = (~in0) & (~in1)
    if np.any(mask_none):
        idx_bad = np.where(mask_none)[0][:10]
        raise ValueError(f"No valid φ in (0,π] at indices {idx_bad[0]}.")

    return phi