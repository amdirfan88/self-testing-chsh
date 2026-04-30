import numpy as np
import matplotlib.pyplot as plt
import time

import params,st_fidelity, rotations

# renaming import from 'params' file
compute_beta = params.compute_beta
vartheta_0_interval_vec= params.vartheta_0_interval_vec
vartheta_2_interval_vec= params.vartheta_2_interval_vec

theta_A_interval_vec=params.theta_A_interval_vec
theta_B_interval_vec=params.theta_B_interval_vec

varphi_0_interval_vec=params.varphi_0_interval_vec
vartheta_1_interval_vec=params.vartheta_1_interval_vec
varphi_d_points_vec=params.varphi_d_points_vec

# renaming import from 'st_fidelity'
Fidel_func_3D = st_fidelity.Fidel_func_3D
bisection_vec = st_fidelity.bisection_vec
orthogonalize_triplet_vec = st_fidelity.orthogonalize_triplet_vec
Find_Maxima_vec = st_fidelity.Find_Maxima_vec
solve_phi_vec = st_fidelity.solve_phi_vec

# renaming import from 'rotations'
so3_vec = rotations.so3_vec
rot_ideal_ops_vec = rotations.rot_ideal_ops_vec

def sing_trip_to_sym_bell_vec(Mat):
    """
    Mat shape: (M,4)
    Performs: row i = U† @ Mat[i]
    i.e., vectorized version of scalar
    """

    # Unitary matrix: columns are (Psi_s, Psi_x, Psi_y, Psi_z)
    # rows are cc of (singlet, upup,downdown, Sz=0)

    U_sym_bell_to_sing_trip = np.array([
        [1, 0, 0, 0],
        [0, -1 / np.sqrt(2), 1j / np.sqrt(2), 0],
        [0, 1 / np.sqrt(2), 1j / np.sqrt(2), 0],
        [0, 0, 0, 1]
    ], dtype=complex)
    return (U_sym_bell_to_sing_trip.conj().T @ Mat.T).T


def compute_min_op_fid(threshold, vartheta_0, vartheta_1, vartheta_2,
                       theta_A, theta_B, varphi_0, varphi_d, varphi_u, if_full_optimize=True,atol=1e-12):
    '''


    :param threshold:
    :param vartheta_0:
    :param vartheta_1:
    :param vartheta_2:
    :param theta_A:
    :param theta_B:
    :param varphi_0:
    :param varphi_d:
    :param varphi_u:
    :param if_full_optimize: refers to how deep the maximization process will go. True refers to full optimization
    with iterations, while False refers to no iterations, after initial rotation
    :param atol:
    :return:
    '''

    # Finding N
    N = len(vartheta_0)

    # --------------------------------------------------------
    # Ideal and physical operators broadcast for all N
    # --------------------------------------------------------

    # basis vectors in 3D for operators
    x_hat = np.array([1.0, 0.0, 0.0])
    y_hat = np.array([0.0, 1.0, 0.0])
    z_hat = np.array([0.0, 0.0, 1.0])

    A0_ideal = np.repeat(x_hat[None, :], N, axis=0)
    A1_ideal = np.repeat(y_hat[None, :], N, axis=0)
    B0_ideal = np.repeat((np.cos(np.pi / 4) * (x_hat + y_hat))[None, :], N, axis=0)
    B1_ideal = np.repeat((np.cos(np.pi / 4) * (x_hat - y_hat))[None, :], N, axis=0)

    # Convert to (N,1) for broadcasting
    theta_A = theta_A[:, None]
    theta_B = theta_B[:, None]

    # physical A and B operators
    A0 = np.cos(theta_A) * x_hat - np.sin(theta_A) * y_hat
    A1 = -np.sin(theta_A) * x_hat + np.cos(theta_A) * y_hat

    B0 = np.cos(np.pi / 4 + theta_B) * x_hat + np.sin(np.pi / 4 + theta_B) * y_hat
    B1 = np.cos(np.pi / 4 + theta_B) * x_hat - np.sin(np.pi / 4 + theta_B) * y_hat

    # -------------------------------------------
    # Builnding state and Orthogonalize for later steps
    # -------------------------------------------

    # Build singlet-triplet basis amplitudes
    c_s = np.cos(vartheta_0) * np.cos(vartheta_1)
    c_u = np.sin(vartheta_0) * np.cos(vartheta_2) * np.exp(1j * varphi_u)
    c_d = np.sin(vartheta_0) * np.sin(vartheta_2) * np.exp(1j * (varphi_u + varphi_d - np.pi / 4))
    c_0 = np.cos(vartheta_0) * np.sin(vartheta_1) * np.exp(1j * varphi_0)

    c_sing_trip = np.stack([c_s, c_u, c_d, c_0], axis=1).astype(complex)

    c = sing_trip_to_sym_bell_vec(c_sing_trip)

    # if following necessary
    arrays = [vartheta_0, vartheta_1, vartheta_2, theta_A, theta_B, varphi_0, varphi_d, varphi_u]
    N = arrays[0].shape[0]
    for a in arrays:
        assert a.shape[0] == N, f"input lengths mismatch: {a.shape}"

    (c_r, c_i,
     ct_real, ct_imag,
     real_axis, imag_axis,
     perp_axis, if_2_axis) = orthogonalize_triplet_vec(c)

    # mask of states where high state fidelity condition is not satisfied
    mask_low_f_s = np.abs(c_s) < (threshold - atol)

    # --------------------------------------------------------
    # two-axis cases: xi_0 ... xi_3 only on masked states
    # --------------------------------------------------------

    xi_0 = np.zeros(N)
    xi_1 = np.zeros(N)
    xi_2 = np.zeros(N)
    xi_3 = np.zeros(N)
    delta = np.zeros(N)

    xi_0 = 0.5 * (c_r ** 2 + c_i ** 2) \
           + 0.25 * (ct_real ** 2 + ct_imag ** 2)

    xi_1 = 0.5 * (c_r ** 2 + c_i ** 2) \
           - 0.25 * (ct_real ** 2 + ct_imag ** 2)

    xi_2 = 0.25 * (ct_real ** 2 - ct_imag ** 2)

    xi_3 = np.sqrt((c_i * ct_real) ** 2 +
                   (c_r * ct_imag) ** 2)

    delta = np.arctan2(c_r * ct_imag,
                       c_i * ct_real)

    # --------------------------------------------------------
    # two-axis cases: Maxima of fidelity
    # --------------------------------------------------------
    theta_perp_max = np.zeros(N)
    theta_n_max = np.zeros(N)
    phi_max = np.zeros(N)

    theta_n_max, phi_max = Find_Maxima_vec(
        xi_0, xi_1, xi_2, xi_3, delta
    )

    angle0 = np.zeros(N)

    #idx_theta = np.where(mask_low_f_s)[0]
    #err_index = idx_theta[270]

    #print(f"at_com_min_op: theta_n_max, xi_0, xi_1, xi_2, xi_3,delta, threshold: {err_index, theta_n_max[err_index], xi_0[err_index], xi_1[err_index], xi_2[err_index], xi_3[err_index],delta[err_index], threshold[err_index]}")

    angle0[mask_low_f_s] = solve_phi_vec(
        theta_n_max[mask_low_f_s],
        xi_0[mask_low_f_s], xi_1[mask_low_f_s], xi_2[mask_low_f_s], xi_3[mask_low_f_s],
        delta[mask_low_f_s], threshold[mask_low_f_s]
    )

    # --------------------------------------------------------
    # two-axis cases: Rotation on Physical operator
    # --------------------------------------------------------

    axis0 = np.zeros((N, 3))

    axis0 = (
            np.cos(theta_n_max)[:, None] * real_axis +
            np.sin(theta_n_max)[:, None] * imag_axis
    )

    A0_rotated = A0.copy()
    A1_rotated = A1.copy()
    B0_rotated = B0.copy()
    B1_rotated = B1.copy()

    A0_rotated = so3_vec(
        A0, axis0, angle0 / 2)

    A1_rotated = so3_vec(
        A1, axis0, angle0 / 2)

    B0_rotated = so3_vec(
        B0, axis0, -angle0 / 2)

    B1_rotated = so3_vec(
        B1, axis0, -angle0 / 2)

    # --------------------------------------------------------
    # two-axis cases: Rotation on ideal operators
    # --------------------------------------------------------

    # --------------------------------------------------------
    # Rotation on ideal operators
    # --------------------------------------------------------

    A0_idl_rot = A0_ideal.copy()
    A1_idl_rot = A1_ideal.copy()
    B0_idl_rot = B0_ideal.copy()
    B1_idl_rot = B1_ideal.copy()

    # using the original ideal operator
    (A0_idl_rot_0,
     A1_idl_rot_0,
     B0_idl_rot_0,
     B1_idl_rot_0) = rot_ideal_ops_vec(
        A0_ideal, A0_rotated,
        A1_ideal, A1_rotated,
        B0_ideal, B0_rotated,
        B1_ideal, B1_rotated
    )

    fidA0 = np.sum(A0_idl_rot_0 * A0_rotated, axis=1)
    fidA1 = np.sum(A1_idl_rot_0 * A1_rotated, axis=1)
    fidB0 = np.sum(B0_idl_rot_0 * B0_rotated, axis=1)
    fidB1 = np.sum(B1_idl_rot_0 * B1_rotated, axis=1)

    lowest_op_fid_0 = np.minimum.reduce([fidA0, fidA1, fidB0, fidB1])

    # using pi rotated ideal operator
    A0_idl_rot_1 = so3_vec(A0_ideal, z_hat, np.pi)
    A1_idl_rot_1 = so3_vec(A1_ideal, z_hat, np.pi)
    B0_idl_rot_1 = so3_vec(B0_ideal, z_hat, np.pi)
    B1_idl_rot_1 = so3_vec(B1_ideal, z_hat, np.pi)

    (A0_idl_rot_1,
     A1_idl_rot_1,
     B0_idl_rot_1,
     B1_idl_rot_1) = rot_ideal_ops_vec(
        A0_idl_rot_1, A0_rotated,
        A1_idl_rot_1, A1_rotated,
        B0_idl_rot_1, B0_rotated,
        B1_idl_rot_1, B1_rotated
    )

    fidA0 = np.sum(A0_idl_rot_1 * A0_rotated, axis=1)
    fidA1 = np.sum(A1_idl_rot_1 * A1_rotated, axis=1)
    fidB0 = np.sum(B0_idl_rot_1 * B0_rotated, axis=1)
    fidB1 = np.sum(B1_idl_rot_1 * B1_rotated, axis=1)

    lowest_op_fid_1 = np.minimum.reduce([fidA0, fidA1, fidB0, fidB1])

    # picking the best one among the two config
    mask_pi_rot = lowest_op_fid_1 > lowest_op_fid_0

    A0_idl_rot[mask_pi_rot] = A0_idl_rot_1[mask_pi_rot]
    A1_idl_rot[mask_pi_rot] = A1_idl_rot_1[mask_pi_rot]
    B0_idl_rot[mask_pi_rot] = B0_idl_rot_1[mask_pi_rot]
    B1_idl_rot[mask_pi_rot] = B1_idl_rot_1[mask_pi_rot]

    A0_idl_rot[~mask_pi_rot] = A0_idl_rot_0[~mask_pi_rot]
    A1_idl_rot[~mask_pi_rot] = A1_idl_rot_0[~mask_pi_rot]
    B0_idl_rot[~mask_pi_rot] = B0_idl_rot_0[~mask_pi_rot]
    B1_idl_rot[~mask_pi_rot] = B1_idl_rot_0[~mask_pi_rot]

    lowest_op_fid = lowest_op_fid_0.copy()
    lowest_op_fid[mask_pi_rot] = lowest_op_fid_1[mask_pi_rot]

    # -------------------------

    # keep best seen (max) across iterations
    best_lowest_op_fid = lowest_op_fid.copy()

    # Creating vars for loop
    theta_n_current = theta_n_max.copy()
    phi_current = angle0.copy()
    theta_perp = np.zeros(N, dtype=float)

    theta_n_prev = theta_n_current.copy()
    phi_prev = phi_current.copy()

    # print(f"lowest_op_fid: {lowest_op_fid}")

    need_iter = (lowest_op_fid < threshold) & mask_low_f_s & if_full_optimize

    if np.any(need_iter):
        iter_number = 40

        for k in range(iter_number):
            if not np.any(need_iter):
                break

            # print("in the loop")

            n2 = 5.0 + k / 2.0
            Inv_inertia_loop = 0.3 - 0.2 * k / iter_number

            axis_raw_a0 = np.cross(A0_idl_rot, A0_rotated)
            axis_raw_a1 = np.cross(A1_idl_rot, A1_rotated)
            axis_raw_b0 = np.cross(B0_idl_rot, B0_rotated)
            axis_raw_b1 = np.cross(B1_idl_rot, B1_rotated)

            axis_norm_a0 = np.linalg.norm(axis_raw_a0, axis=1)
            axis_norm_a1 = np.linalg.norm(axis_raw_a1, axis=1)
            axis_norm_b0 = np.linalg.norm(axis_raw_b0, axis=1)
            axis_norm_b1 = np.linalg.norm(axis_raw_b1, axis=1)

            max_axis_norm = np.maximum.reduce([axis_norm_a0, axis_norm_a1, axis_norm_b0, axis_norm_b1])

            axis_raw1 = np.zeros((N, 3), dtype=float)
            mask_nonzero = max_axis_norm > atol
            if np.any(mask_nonzero):
                axis_raw1[mask_nonzero] = (
                                                  -axis_raw_a0[mask_nonzero] * (
                                                      axis_norm_a0[mask_nonzero][:, None] ** (n2 - 1))
                                                  - axis_raw_a1[mask_nonzero] * (
                                                              axis_norm_a1[mask_nonzero][:, None] ** (n2 - 1))
                                                  + axis_raw_b0[mask_nonzero] * (
                                                              axis_norm_b0[mask_nonzero][:, None] ** (n2 - 1))
                                                  + axis_raw_b1[mask_nonzero] * (
                                                              axis_norm_b1[mask_nonzero][:, None] ** (n2 - 1))
                                          ) / (max_axis_norm[mask_nonzero][:, None] ** n2)

            norm_axis_raw1 = np.linalg.norm(axis_raw1, axis=1)
            axis1 = np.zeros((N, 3), dtype=float)
            mask_small_axis1 = norm_axis_raw1 < atol
            axis1[mask_small_axis1] = z_hat
            axis1[~mask_small_axis1] = axis_raw1[~mask_small_axis1] / norm_axis_raw1[~mask_small_axis1][:, None]

            angle1 = Inv_inertia_loop * norm_axis_raw1

            c0 = np.cos(angle0 / 2.0)
            v0 = axis0 * np.sin(angle0 / 2.0)[:, None]
            c1 = np.cos(angle1 / 2.0)
            v1 = axis1 * np.sin(angle1 / 2.0)[:, None]

            c = c1 * c0 - np.sum(v1 * v0, axis=1)
            v = c1[:, None] * v0 + c0[:, None] * v1 + np.cross(v1, v0)

            c = np.clip(c, -1.0, 1.0)
            angle = 2.0 * np.arccos(c)
            s = np.sin(angle / 2.0)

            vec_sigma = np.zeros((N, 3), dtype=float)
            small_s_mask = np.abs(s) < atol
            if np.any(small_s_mask):
                vnorm = np.linalg.norm(v[small_s_mask], axis=1)
                vnorm_safe = np.where(vnorm > 0.0, vnorm, 1.0)
                axis_est = v[small_s_mask] / vnorm_safe[:, None]
                vec_sigma[small_s_mask] = angle[small_s_mask][:, None] * axis_est
            ok_mask = ~small_s_mask
            if np.any(ok_mask):
                vec_sigma[ok_mask] = angle[ok_mask][:, None] * v[ok_mask] / s[ok_mask][:, None]

            real_component = np.sum(vec_sigma * real_axis, axis=1)
            imag_component = np.sum(vec_sigma * imag_axis, axis=1)
            perp_component = np.sum(vec_sigma * perp_axis, axis=1)

            theta_perp = np.arctan2(perp_component, np.sqrt(imag_component ** 2 + real_component ** 2))
            theta_perp = np.clip(theta_perp, -np.pi / 2.0, np.pi / 2.0)

            theta_n_new = np.arctan2(imag_component, real_component)
            phi_new = np.sqrt(perp_component ** 2 + real_component ** 2 + imag_component ** 2)

            j = np.floor((theta_n_prev - theta_n_new) / np.pi).astype(int)

            theta1 = theta_n_new + j * np.pi
            phi1 = ((-1.0) ** j) * phi_new
            phi1 = phi1 + 2.0 * np.pi * np.round((phi_prev - phi1) / (2.0 * np.pi))

            theta2 = theta_n_new + (j + 1.0) * np.pi
            phi2 = ((-1.0) ** (j + 1.0)) * phi_new
            phi2 = phi2 + 2.0 * np.pi * np.round((phi_prev - phi2) / (2.0 * np.pi))

            d1 = np.hypot(theta1 - theta_n_prev, phi1 - phi_prev)
            d2 = np.hypot(theta2 - theta_n_prev, phi2 - phi_prev)

            choose1 = d1 < d2
            theta_n_current = np.where(choose1, theta1, theta2)
            phi_current = np.where(choose1, phi1, phi2)

            fid_mid = Fidel_func_3D(theta_perp, theta_n_current, phi_current,
                                    c_r, c_i, ct_real, ct_imag, xi_3, delta)

            mask_bisect = (fid_mid < threshold ** 2) & need_iter

            if np.any(mask_bisect):
                tperp_b, tn_b, ph_b = bisection_vec(
                    theta_perp_max[mask_bisect], theta_n_max[mask_bisect], phi_max[mask_bisect],
                    theta_perp[mask_bisect], theta_n_current[mask_bisect], phi_current[mask_bisect],
                    c_r[mask_bisect], c_i[mask_bisect], ct_real[mask_bisect], ct_imag[mask_bisect], xi_3[mask_bisect],
                    delta[mask_bisect],
                    threshold[mask_bisect] ** 2, atol=1e-10, maxiter=80
                )
                theta_perp[mask_bisect] = tperp_b
                theta_n_current[mask_bisect] = tn_b
                phi_current[mask_bisect] = ph_b

            axis0_raw = (
                                np.sin(theta_perp)[:, None] * perp_axis
                                + np.cos(theta_perp)[:, None] * (
                                            np.cos(theta_n_current)[:, None] * real_axis + np.sin(theta_n_current)[:,
                                                                                           None] * imag_axis)
                        ) * phi_current[:, None]

            angle0_new = np.linalg.norm(axis0_raw, axis=1)
            mask_update = angle0_new > atol

            if np.any(mask_update):
                axis0[mask_update] = axis0_raw[mask_update] / angle0_new[mask_update][:, None]
                angle0[mask_update] = angle0_new[mask_update]
                A0_rotated[mask_update] = so3_vec(A0[mask_update], axis0[mask_update], angle0[mask_update] / 2.0)
                A1_rotated[mask_update] = so3_vec(A1[mask_update], axis0[mask_update], angle0[mask_update] / 2.0)
                B0_rotated[mask_update] = so3_vec(B0[mask_update], axis0[mask_update], -angle0[mask_update] / 2.0)
                B1_rotated[mask_update] = so3_vec(B1[mask_update], axis0[mask_update], -angle0[mask_update] / 2.0)

            (A0_idl_rot,
             A1_idl_rot,
             B0_idl_rot,
             B1_idl_rot) = rot_ideal_ops_vec(
                A0_idl_rot, A0_rotated,
                A1_idl_rot, A1_rotated,
                B0_idl_rot, B0_rotated,
                B1_idl_rot, B1_rotated
            )

            fidA0 = np.sum(A0_idl_rot * A0_rotated, axis=1)
            fidA1 = np.sum(A1_idl_rot * A1_rotated, axis=1)
            fidB0 = np.sum(B0_idl_rot * B0_rotated, axis=1)
            fidB1 = np.sum(B1_idl_rot * B1_rotated, axis=1)

            lowest_op_fid = np.minimum.reduce([fidA0, fidA1, fidB0, fidB1])

            # update running best (keep the larger fidelity)
            improved = lowest_op_fid > best_lowest_op_fid
            if np.any(improved):
                best_lowest_op_fid[improved] = lowest_op_fid[improved]

            need_iter = (best_lowest_op_fid < threshold) & mask_low_f_s

            # print(f"best_lowest_op_fid: {best_lowest_op_fid}")

            if not np.any(need_iter):
                break

    return best_lowest_op_fid


class MC_chain:
    # list all 1D attributes that must be truncated
    one_d_attrs = [
        "beta",
        "vartheta_0", "vartheta_0_lower", "vartheta_0_upper",
        "vartheta_1", "vartheta_1_lower", "vartheta_1_upper",
        "vartheta_2", "vartheta_2_lower", "vartheta_2_upper",
        "theta_A", "theta_A_lower", "theta_A_upper",
        "theta_B", "theta_B_lower", "theta_B_upper",
        "varphi_0", "varphi_0_lower", "varphi_0_upper",
        "varphi_d", "varphi_d_plus", "varphi_d_minus",
        "varphi_u",
    ]

    def __init__(self, beta_val, M, selection_matrix, selection_mask_varphi_d):
        self.M = int(M)
        self.i = np.arange(self.M)
        self.beta = np.full(self.M, beta_val)

        # provided inputs stored as attributes
        self.selection_matrix = selection_matrix
        self.selection_mask_varphi_d = selection_mask_varphi_d

        # compute vartheta_0 bounds (vectorized helper)
        self.vartheta_0_lower, self.vartheta_0_upper = vartheta_0_interval_vec(self.beta)

        # allocate remaining 1D arrays
        for name in self.one_d_attrs:
            if name in ("beta", "vartheta_0_lower", "vartheta_0_upper"):
                continue
            setattr(self, name, np.empty(self.M))

        # perform the first initialization (fills arrays)
        self.initialize_chain()


    def initialize_chain(self, index_arr=None):
        """
        Update entries indexed by index_arr. If index_arr is None, update all indices.
        If selection_matrix or selection_mask_varphi_d are not provided, use the
        values stored on the instance (self.selection_matrix, self.selection_mask_varphi_d).
        Assumes helper interval functions are available in module scope.
        """
        if index_arr is None:
            index_arr = self.i

        n = len(index_arr)

        # vartheta_0
        self.vartheta_0[index_arr] = (
            self.vartheta_0_lower[index_arr]
            + (self.vartheta_0_upper[index_arr] - self.vartheta_0_lower[index_arr])
            * np.random.rand(n)
        )

        # vartheta_2
        vartheta_2_outputs = vartheta_2_interval_vec(
            self.beta, self.vartheta_0
        )

        self.vartheta_2_lower[index_arr] = vartheta_2_outputs[
            index_arr, 2 * self.selection_matrix[index_arr, 0]
        ]
        self.vartheta_2_upper[index_arr] = vartheta_2_outputs[
            index_arr, 2 * self.selection_matrix[index_arr, 0] + 1
        ]

        self.vartheta_2[index_arr] = (
            self.vartheta_2_lower[index_arr]
            + (self.vartheta_2_upper[index_arr] - self.vartheta_2_lower[index_arr])
            * np.random.rand(n)
        )

        # theta_A
        self.theta_A_lower[index_arr], self.theta_A_upper[index_arr] = (
            theta_A_interval_vec(
                self.beta[index_arr],
                self.vartheta_0[index_arr],
                self.vartheta_2[index_arr]
            )
        )

        self.theta_A[index_arr] = (
            self.theta_A_lower[index_arr]
            + (self.theta_A_upper[index_arr] - self.theta_A_lower[index_arr])
            * np.random.rand(n)
        )

        # theta_B
        theta_B_outputs = theta_B_interval_vec(
            self.beta,
            self.vartheta_0,
            self.vartheta_2,
            self.theta_A
        )

        self.theta_B_lower[index_arr] = theta_B_outputs[
            index_arr, 2 * self.selection_matrix[index_arr, 1]
        ]
        self.theta_B_upper[index_arr] = theta_B_outputs[
            index_arr, 2 * self.selection_matrix[index_arr, 1] + 1
        ]

        self.theta_B[index_arr] = (
            self.theta_B_lower[index_arr]
            + (self.theta_B_upper[index_arr] - self.theta_B_lower[index_arr])
            * np.random.rand(n)
        )

        # varphi_0
        self.varphi_0_lower[index_arr], self.varphi_0_upper[index_arr] = (
            varphi_0_interval_vec(
                self.beta[index_arr],
                self.vartheta_0[index_arr],
                self.vartheta_2[index_arr],
                self.theta_A[index_arr],
                self.theta_B[index_arr]
            )
        )

        self.varphi_0[index_arr] = (
            self.varphi_0_lower[index_arr]
            + (self.varphi_0_upper[index_arr] - self.varphi_0_lower[index_arr])
            * np.random.rand(n)
        )

        # vartheta_1
        vartheta_1_outputs = vartheta_1_interval_vec(
            self.beta,
            self.vartheta_0,
            self.vartheta_2,
            self.theta_A,
            self.theta_B,
            self.varphi_0
        )

        self.vartheta_1_lower[index_arr] = vartheta_1_outputs[
            index_arr, 2 * self.selection_matrix[index_arr, 2]
        ]
        self.vartheta_1_upper[index_arr] = vartheta_1_outputs[
            index_arr, 2 * self.selection_matrix[index_arr, 2] + 1
        ]

        self.vartheta_1[index_arr] = (
            self.vartheta_1_lower[index_arr]
            + (self.vartheta_1_upper[index_arr] - self.vartheta_1_lower[index_arr])
            * np.random.rand(n)
        )

        # varphi_d
        varphi_d_plus_temp, varphi_d_minus_temp = varphi_d_points_vec(
            self.beta[index_arr],
            self.vartheta_0[index_arr],
            self.vartheta_2[index_arr],
            self.theta_A[index_arr],
            self.theta_B[index_arr],
            self.vartheta_1[index_arr],
            self.varphi_0[index_arr],
        )

        self.varphi_d[index_arr] = np.where(
            self.selection_mask_varphi_d[index_arr],
            varphi_d_plus_temp,
            varphi_d_minus_temp,
        )

        # varphi_u
        self.varphi_u[index_arr] = np.random.uniform(-np.pi, np.pi, n)

    def drop_chain(self, index_arr):
        """
        Keep only the entries indexed by index_arr (in-place).
        """

        # update scalar size info
        self.M = len(index_arr)
        self.i = np.arange(self.M)

        for name in self.one_d_attrs:
            arr = getattr(self, name, None)
            if arr is not None:
                setattr(self, name, arr[index_arr])

        # truncate selection data
        self.selection_mask_varphi_d = self.selection_mask_varphi_d[index_arr]
        self.selection_matrix = self.selection_matrix[index_arr, :]

    def copy_from(self, other, index_arr=None):
        """
        Copy selected positions from `other` into `self` (in-place).
        If index_arr is None, copy all positions.
        """
        if index_arr is None:
            index_arr = self.i
        else:
            index_arr = np.asarray(index_arr, dtype=int)

        for name in self.one_d_attrs:
            getattr(self, name)[index_arr] = getattr(other, name)[index_arr]

        # selection data
        self.selection_matrix[index_arr, :] = other.selection_matrix[index_arr, :]
        self.selection_mask_varphi_d[index_arr] = other.selection_mask_varphi_d[index_arr]

    def next_candidate(self, mc_candidate,
                       step_size_vartheta,
                       step_size_theta,
                       step_size_varphi,
                       index_arr=None):

        if index_arr is None:
            index_arr = self.i
        else:
            index_arr = np.asarray(index_arr, dtype=int)

        i = index_arr
        n = len(i)

        beta = self.beta
        selection_matrix = self.selection_matrix
        selection_mask_varphi_d = self.selection_mask_varphi_d

        # --------------------------------------------------------
        # Update vartheta_0
        # --------------------------------------------------------
        mc_candidate.vartheta_0[i] = (
            self.vartheta_0[i]
            + step_size_vartheta[0][i] * (2*np.random.rand(n) - 1)
        )
        mc_candidate.vartheta_0[i] = np.clip(
            mc_candidate.vartheta_0[i],
            self.vartheta_0_lower[i],
            self.vartheta_0_upper[i]
        )

        # --------------------------------------------------------
        # Update vartheta_2
        # --------------------------------------------------------
        vartheta_2_outputs = vartheta_2_interval_vec(
            beta[i], mc_candidate.vartheta_0[i]
        )

        mc_candidate.vartheta_2_lower[i] = vartheta_2_outputs[
            np.arange(n), 2 * selection_matrix[i, 0]
        ]
        mc_candidate.vartheta_2_upper[i] = vartheta_2_outputs[
            np.arange(n), 2 * selection_matrix[i, 0] + 1
        ]

        mc_candidate.vartheta_2[i] = (
            self.vartheta_2[i]
            + step_size_vartheta[2][i] * (2*np.random.rand(n) - 1)
        )
        mc_candidate.vartheta_2[i] = np.clip(
            mc_candidate.vartheta_2[i],
            mc_candidate.vartheta_2_lower[i],
            mc_candidate.vartheta_2_upper[i]
        )

        # --------------------------------------------------------
        # Update theta_A
        # --------------------------------------------------------
        mc_candidate.theta_A_lower[i], mc_candidate.theta_A_upper[i] = (
            theta_A_interval_vec(
                beta[i],
                mc_candidate.vartheta_0[i],
                mc_candidate.vartheta_2[i]
            )
        )

        mc_candidate.theta_A[i] = (
            self.theta_A[i]
            + step_size_theta[0][i] * (2*np.random.rand(n) - 1)
        )
        mc_candidate.theta_A[i] = np.clip(
            mc_candidate.theta_A[i],
            mc_candidate.theta_A_lower[i],
            mc_candidate.theta_A_upper[i]
        )

        # --------------------------------------------------------
        # Update theta_B
        # --------------------------------------------------------
        theta_B_outputs = theta_B_interval_vec(
            beta[i],
            mc_candidate.vartheta_0[i],
            mc_candidate.vartheta_2[i],
            mc_candidate.theta_A[i]
        )

        # the reason of using 'np.arange(n)' instead of i is size of theta_B_outputs is 'n' instead of the full array
        mc_candidate.theta_B_lower[i] = theta_B_outputs[
            np.arange(n), 2 * selection_matrix[i, 1]
        ]
        mc_candidate.theta_B_upper[i] = theta_B_outputs[
            np.arange(n), 2 * selection_matrix[i, 1] + 1
        ]

        mc_candidate.theta_B[i] = (
            self.theta_B[i]
            + step_size_theta[1][i] * (2*np.random.rand(n) - 1)
        )
        mc_candidate.theta_B[i] = np.clip(
            mc_candidate.theta_B[i],
            mc_candidate.theta_B_lower[i],
            mc_candidate.theta_B_upper[i]
        )

        # --------------------------------------------------------
        # Update varphi_0
        # --------------------------------------------------------
        mc_candidate.varphi_0_lower[i], mc_candidate.varphi_0_upper[i] = (
            varphi_0_interval_vec(
                beta[i],
                mc_candidate.vartheta_0[i],
                mc_candidate.vartheta_2[i],
                mc_candidate.theta_A[i],
                mc_candidate.theta_B[i],
            )
        )

        mc_candidate.varphi_0[i] = (
            self.varphi_0[i]
            + step_size_varphi[0][i] * (2*np.random.rand(n) - 1)
        )
        mc_candidate.varphi_0[i] = np.clip(
            mc_candidate.varphi_0[i],
            mc_candidate.varphi_0_lower[i],
            mc_candidate.varphi_0_upper[i]
        )

        # --------------------------------------------------------
        # Update vartheta_1
        # --------------------------------------------------------
        vartheta_1_outputs = vartheta_1_interval_vec(
            beta[i],
            mc_candidate.vartheta_0[i],
            mc_candidate.vartheta_2[i],
            mc_candidate.theta_A[i],
            mc_candidate.theta_B[i],
            mc_candidate.varphi_0[i],
        )

        mc_candidate.vartheta_1_lower[i] = vartheta_1_outputs[
            np.arange(n), 2 * selection_matrix[i, 2]
        ]
        mc_candidate.vartheta_1_upper[i] = vartheta_1_outputs[
            np.arange(n), 2 * selection_matrix[i, 2] + 1
        ]

        mc_candidate.vartheta_1[i] = (
            self.vartheta_1[i]
            + step_size_vartheta[1][i] * (2*np.random.rand(n) - 1)
        )
        mc_candidate.vartheta_1[i] = np.clip(
            mc_candidate.vartheta_1[i],
            mc_candidate.vartheta_1_lower[i],
            mc_candidate.vartheta_1_upper[i]
        )

        # --------------------------------------------------------
        # Update varphi_d, varphi_u
        # --------------------------------------------------------
        varphi_d_plus, varphi_d_minus = varphi_d_points_vec(
            beta[i],
            mc_candidate.vartheta_0[i],
            mc_candidate.vartheta_2[i],
            mc_candidate.theta_A[i],
            mc_candidate.theta_B[i],
            mc_candidate.vartheta_1[i],
            mc_candidate.varphi_0[i],
        )

        mc_candidate.varphi_d[i] = np.where(
            selection_mask_varphi_d[i],
            varphi_d_plus,
            varphi_d_minus
        )

        mc_candidate.varphi_u[i] = (
            self.varphi_u[i]
            + step_size_varphi[1][i] * (2*np.random.rand(n) - 1)
        )
        mc_candidate.varphi_u[i] = np.mod(
            mc_candidate.varphi_u[i] + np.pi, 2*np.pi
        ) - np.pi


    def sort_chain(self, sort_idx):
        """
        Reorder all chain attributes in-place according to sort_idx.
        """
        sort_idx = np.asarray(sort_idx, dtype=int)

        # reorder all 1D attributes
        for name in self.one_d_attrs:
            setattr(self, name, getattr(self, name)[sort_idx])

        # reorder selection data
        self.selection_matrix = self.selection_matrix[sort_idx, :]
        self.selection_mask_varphi_d = self.selection_mask_varphi_d[sort_idx]

        # update index array
        self.i = np.arange(self.M)


def simul_anneal_proc(beta_val=-1.99, M_steps = 50, M = 4000, K_steps = 10, K = 800, Tmax = 0.0017,     cascaded_rand=False,details=False):

    '''
    :param beta_val:
    :param M_steps: Number of steps need to follow to find an smaller sample from larger sample
    :param M: size of the larger sample
    :param details:
    :return:
    '''

    # setting_a
    a = 0.5
    less_than_a = []

    starttime = time.time()

    # Linear temperature ladder: T[i] from 0 to Tmax
    i = np.arange(M)

    # Try Tmax=0.035
    #Tmax = 0.0017                     # from your Δ statistics;
    T = Tmax * (i / (M - 1))           # shape (M,)
    T_safe = T + 1e-15                 # avoid division by zero for i=0 chain


    # ============================================================
    # 1. SELECTION MATRIX (M,3)
    # ============================================================

    # selection_matrix randomly selects interval of the parameters
    selection_matrix = np.zeros((M,3), dtype=int)
    selection_matrix[:,0] = np.random.randint(0, 6, M)   # vartheta_2 choices
    selection_matrix[:,1] = np.random.randint(0, 2, M)   # theta_B choices
    selection_matrix[:,2] = np.random.randint(0, 6, M)   # vartheta_1 choices

    selection_mask_varphi_d = np.random.rand(M) < 0.5     # varphi_d choices

    # --------------------------------------------------
    # Create MC_chain objects
    # --------------------------------------------------
    current_chain = MC_chain(
        beta_val=beta_val,
        M=M,
        selection_matrix=selection_matrix.copy(),
        selection_mask_varphi_d=selection_mask_varphi_d.copy()
    )

    history_chain = MC_chain(
        beta_val=beta_val,
        M=M,
        selection_matrix=selection_matrix.copy(),
        selection_mask_varphi_d=selection_mask_varphi_d.copy()
    )

    candidate_chain = MC_chain(
        beta_val=beta_val,
        M=M,
        selection_matrix=selection_matrix.copy(),
        selection_mask_varphi_d=selection_mask_varphi_d.copy()
    )


    threshold = np.full(M,-beta_val/(2*np.sqrt(2)))

    if_full_optimize = False

    # initializing fidelity array
    lowest_op_fid = compute_min_op_fid(threshold, current_chain.vartheta_0, current_chain.vartheta_1, current_chain.vartheta_2,
                        current_chain.theta_A, current_chain.theta_B, current_chain.varphi_0, current_chain.varphi_d, current_chain.varphi_u, if_full_optimize=if_full_optimize)

    lowest_op_fid_history = lowest_op_fid.copy()

    step_size_vartheta = np.array([
        np.full(M, 0.15),
        np.full(M, 0.15),
        np.full(M, 0.10),
    ])

    step_size_theta = np.array([
        np.full(M, 0.10),
        np.full(M, 0.10),
    ])

    step_size_varphi = np.array([
        np.full(M, 0.10),
        np.full(M, 0.10),
    ])

    p_accept = np.ones(M)

    # loop starts
    for step in range(M_steps+K_steps):

        # Copying history to original value at every 100 steps
        if (step%100==0 and step>0) or step==M_steps:
            lowest_op_fid = lowest_op_fid_history.copy()
            current_chain.copy_from(history_chain)

        # changing step_size
        if (step == 250 or step == 600):

            n_smooth = 125 if step == 250 else 300 if step == 600 else None

            step_size_vartheta[:, :n_smooth] = np.array([[0.005], [0.005], [0.005]])
            step_size_theta[:, :n_smooth] = np.array([[0.005], [0.005]])
            step_size_varphi[:, :n_smooth] = np.array([[0.005], [0.005]])

        # changing step_size
        if (step == 200 or step == 600) :

            n_med_smooth = 300 if step == 200 else 600 if step == 600 else None
            step_size_vartheta[:, :n_med_smooth] = np.array([[0.015], [0.015], [0.01]])
            step_size_theta[:, :n_med_smooth] = np.array([[0.01], [0.01]])
            step_size_varphi[:, :n_med_smooth] = np.array([[0.01], [0.001]])

            i_temp = np.arange(M)
            i_temp = np.clip(i_temp - n_med_smooth, 0, None)
            T = Tmax * (i_temp / (M - n_med_smooth - 1))  # shape (M,)
            T[: n_med_smooth+1] = 1e-15

        # Randomizing Tail
        if step%200 == 1 and step<M_steps:
            tail_n= 500
            #print(f"before assignment np.sum(lowest_op_fid < {a}): {np.sum(lowest_op_fid < a)}")
            i_tail = i[-tail_n:]

            history_chain.initialize_chain(i_tail)
            current_chain.initialize_chain(i_tail)
            lowest_op_fid_history[i_tail]=1.0
            lowest_op_fid[i_tail] = 1.0

        # ============================================================
        # From large sample to small sample
        # ============================================================
        if step==M_steps:

            # reshaping step_size
            '''
            step_size_varphi=step_size_varphi[:, M:]
            step_size_theta=step_size_theta[:, M:]
            step_size_vartheta=step_size_vartheta[:, M:]
            '''
            step_size_vartheta = np.array([
                np.full(M, 0.005),
                np.full(M, 0.005),
                np.full(M, 0.005),
            ])

            step_size_theta = np.array([
                np.full(M, 0.005),
                np.full(M, 0.005),
            ])

            step_size_varphi = np.array([
                np.full(M, 0.005),
                np.full(M, 0.005),
            ])

            n_smooth=550
            step_size_vartheta[:, :n_smooth] = np.array([[0.003], [0.003], [0.003]])
            step_size_theta[:, :n_smooth] = np.array([[0.003], [0.003]])
            step_size_varphi[:, :n_smooth] = np.array([[0.003], [0.003]])


            # reshaping and re initializing vars for smaller-more complex minimization process
            if_full_optimize = True
            M=K

            #i=i[: M]
            i = np.arange(M)
            T = Tmax * (i / (M - 1))  # shape (M,)
            T_safe = T + 1e-15  # avoid division by zero for i=0 chain

            threshold = threshold[:M]
            '''
            exponent = exponent[: M]

            sort_idx=sort_idx[: M]

            lowest_op_fid=lowest_op_fid[: M]
            lowest_op_fid_history=lowest_op_fid_history[: M]
            lowest_op_fid_new=lowest_op_fid_new[: M]
            #beta = beta[:M]

            p_accept = p_accept[:M]
            #u = u[:M]
            accept_mask = accept_mask[:M]
            decrease_mask = decrease_mask[:M]
            '''

            #Truncating chain
            history_chain.drop_chain(i)
            current_chain.drop_chain(i)
            candidate_chain.drop_chain(i)

            lowest_op_fid = compute_min_op_fid(threshold,
                                                   current_chain.vartheta_0,
                                                   current_chain.vartheta_1,
                                                   current_chain.vartheta_2,
                                                   current_chain.theta_A,
                                                   current_chain.theta_B,
                                                   current_chain.varphi_0,
                                                   current_chain.varphi_d,
                                                   current_chain.varphi_u,
                                                   if_full_optimize=if_full_optimize)

            lowest_op_fid_history = lowest_op_fid.copy()

            print(f"Small sample started; Lowest fidelity = {lowest_op_fid[2]}, and array shape is {len(lowest_op_fid)}.")

        # ============================================================
        # SORT ALL CHAINS BY CURRENT LOWEST FIDELITY (Temperature ladder must NOT be sorted, but selection matrix do)
        # ============================================================

        sort_idx = np.argsort(lowest_op_fid)   # ascending: smallest first, largest last

        # ------------------------------------------------------------
        # Sort the objective values
        # ------------------------------------------------------------
        lowest_op_fid = lowest_op_fid[sort_idx]
        lowest_op_fid_history = lowest_op_fid_history[sort_idx]

        # ------------------------------------------------------------
        # Sort chains
        # ------------------------------------------------------------
        current_chain.sort_chain(sort_idx)
        history_chain.sort_chain(sort_idx)

        current_chain.next_candidate(candidate_chain,
                       step_size_vartheta,
                       step_size_theta,
                       step_size_varphi)


        # --------------------------------------------------------
        # Compute fidelity
        # --------------------------------------------------------
        '''
        The message "RuntimeWarning: divide by zero encountered in divide" is generated by np.errstate in vartheta_2_interval_vec
        np.errstate check if there is any division by zero. If so, then, it show the message and put inf or nan in that error index
        '''
        lowest_op_fid_new = compute_min_op_fid(threshold,
                                            candidate_chain.vartheta_0,
                                            candidate_chain.vartheta_1,
                                            candidate_chain.vartheta_2,
                                            candidate_chain.theta_A,
                                            candidate_chain.theta_B,
                                            candidate_chain.varphi_0,
                                            candidate_chain.varphi_d,
                                            candidate_chain.varphi_u,
                                            if_full_optimize=if_full_optimize)


        # ============================================================
        # 10. Accept or Reject  (Metropolis with linear T ladder)
        # ============================================================

        # Metropolis acceptance probabilities
        # Safe exponent to avoid overflow
        exponent = -(lowest_op_fid_new - lowest_op_fid) / T_safe
        exponent = np.clip(exponent, -50, 50)  # <= fizing overflow

        p_accept = np.exp(exponent)

        # Final accept mask: always accept better, sometimes accept worse
        accept_mask =  np.random.rand(M) < p_accept

        # ------------------------------------------------------------
        # Update variables ONLY where accepted
        # ------------------------------------------------------------

        current_chain.copy_from(candidate_chain, accept_mask)
        lowest_op_fid[accept_mask] = lowest_op_fid_new[accept_mask]

        # ------------------------------------------------------------
        # HISTORY UPDATE: ONLY when newer value is smaller than historical best`
        # ------------------------------------------------------------
        decrease_mask = (lowest_op_fid_new - lowest_op_fid_history) < 0

        lowest_op_fid_history[decrease_mask] = lowest_op_fid_new[decrease_mask]
        history_chain.copy_from(candidate_chain,decrease_mask)

        if step==M_steps:
            print(f"lowest_op_fid: {lowest_op_fid}.")

        if details:
            print(f"Lowest fidelity = {np.min(lowest_op_fid_history)} at step={step} from a sample of size {len(lowest_op_fid_history)}")
            print(f"Number of samples  less than {100*a}% fidelity is = {np.sum(lowest_op_fid < a)}")

        less_than_a.append(np.sum(lowest_op_fid < a))

    print("-------------------")

    endtime = time.time()

    if details:
        print(f"Number of samples  less than {100*a}% fidelity is = {np.sum(lowest_op_fid < a)}")
        print(f"Lowest fidelity = {lowest_op_fid[0]}.")
        print(f"theta_A, theta_B,vartheta_0,vartheta_1,vartheta_2,varphi_0,varphi_d,varphi_u= {current_chain.theta_A[0], current_chain.theta_B[0], current_chain.vartheta_0[0], current_chain.vartheta_1[0], current_chain.vartheta_2[0], current_chain.varphi_0[0], current_chain.varphi_d[0], current_chain.varphi_u[0]}")

        print(f"Number of samples  less than {100*a}% fidelity (from history) is = {np.sum(lowest_op_fid_history < a)}")
        print(f"Number of samples  more than {100 * 0.65}% fidelity (from history) is = {np.sum(lowest_op_fid_history > 0.65)}")

        print(f"Running time is {endtime - starttime} secs for simulation steps = {M_steps} and number of chain = {M}")

        plt.hist(lowest_op_fid_history, bins=50)
        plt.xlabel("value")
        plt.ylabel("count")
        plt.title(f"Histogram of lowest_op_fid_history with {a} at step {step}")
        plt.show()

        print(f"First some entries of lowest_op_fid_history: {lowest_op_fid_history[:20]}")

    return np.min(lowest_op_fid_history), less_than_a