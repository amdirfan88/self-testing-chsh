import time
import numpy as np
import matplotlib.pyplot as plt
import simul_anneal
import json



# Importing from 'simul_anneal'
compute_min_op_fid = simul_anneal.compute_min_op_fid
simul_anneal_proc = simul_anneal.simul_anneal_proc

np.random.seed(489)

'''
betas = np.arange(-1.5, -2.0, -0.02)  # -1.90 → -1.99
common = dict(M_steps=10000, M=1000, K_steps=1000, K=700, Tmax=0.001,
              cascaded_rand=False, details=True)

for beta in betas:
    fid = simul_anneal_proc(beta_val=float(beta), **common)
    fname = f"result_beta_{beta:.2f}.npz"
    np.savez(fname, lowest_op_fid=fid, beta=float(beta), params=json.dumps(common))
    print("saved", fname)

'''

#threshold, vartheta_0_candidate, vartheta_1_candidate, vartheta_2_candidate, theta_A_candidate, theta_B_candidate, varphi_0_candidate, varphi_d_candidate, varphi_u_candidate, full_optimize = (np.array([0.7035712472806147]), np.array([1.5707963267948966]), np.array([0.32983697521749533]), np.array([0.8553484182422878]]), np.array([-0.7809054571237365]), np.array([ -0.697287498630964]), np.array([ 1.752391258687277]), np.array([0.007885361634832552]), np.array([-1.3096997854128314]), False)


time_0=time.time()
lowest_op_fid, less_than_a = simul_anneal_proc(beta_val=-1.99,  M_steps = 103, M = 1700, K_steps = 11, K = 700, Tmax = 0.001, cascaded_rand=False, details=True)
time_1=time.time()

print(f" total time taken: {time_1-time_0} and lowest_op_fid: {lowest_op_fid}")

time = np.arange(len(less_than_a))

plt.figure(figsize=(10, 5))
plt.plot(time, less_than_a, marker='.', linestyle='-', linewidth=1.5)

plt.title("Time Series of less_than a")
plt.xlabel("Time Index")
plt.ylabel("count of less_than a")

plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

x=1