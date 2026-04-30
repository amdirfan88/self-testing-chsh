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

    def copy_from(self, source_chain, index_arr=None):
        """
        Copy selected positions from `source_chain` into `self` (in-place).
        If index_arr is None, copy all positions.
        """
        if index_arr is None:
            index_arr = self.i
        else:
            index_arr = np.asarray(index_arr, dtype=int)

        for name in self.one_d_attrs:
            getattr(self, name)[index_arr] = getattr(source_chain, name)[index_arr]

        # selection data
        self.selection_matrix[index_arr, :] = source_chain.selection_matrix[index_arr, :]
        self.selection_mask_varphi_d[index_arr] = source_chain.selection_mask_varphi_d[index_arr]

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

import numpy as np
import copy

# -------------------------------------------------
# Parameters
# -------------------------------------------------
M = 50
beta_val = -1.95

# -------------------------------------------------
# Correct selection_matrix initialization
# -------------------------------------------------
selection_matrix = np.zeros((M, 3), dtype=int)
selection_matrix[:, 0] = np.random.randint(0, 3, size=M)
selection_matrix[:, 1] = np.random.randint(0, 2, size=M)
selection_matrix[:, 2] = np.random.randint(0, 3, size=M)

selection_mask_varphi_d = np.random.rand(M) < 0.5

# -------------------------------------------------
# Create chains
# -------------------------------------------------
mc = MC_chain(beta_val, M, selection_matrix.copy(), selection_mask_varphi_d.copy())
mc2 = MC_chain(beta_val, M, selection_matrix.copy(), selection_mask_varphi_d.copy())

# -------------------------------------------------
# Step sizes (FULL ARRAYS, AS REQUESTED)
# -------------------------------------------------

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

# -------------------------------------------------
# next_candidate test
# -------------------------------------------------
mc_candidate = copy.deepcopy(mc)

idx = np.array([5, 6, 7])
before = mc_candidate.vartheta_0[idx].copy()

mc.next_candidate(
    mc_candidate,
    step_size_vartheta,
    step_size_theta,
    step_size_varphi,
    index_arr=idx
)

after = mc_candidate.vartheta_0[idx]
assert not np.allclose(before, after)

print("✔ next_candidate with vector step sizes passed")

# -------------------------------------------------
print("TEST COMPLETED SUCCESSFULLY")
