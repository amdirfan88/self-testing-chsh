# Self-testing CHSH (Quantum Certification)

Python routines for exploring quantum state and measurement fidelity at a fixed CHSH witness. Start with the [run instructions](#running-the-example).

## Overview

Self-testing uses observed measurement statistics to bound how closely an unknown quantum state and its measurement observables match an ideal reference. The method assumes that each of Alice's two observables is jointly measurable with each of Bob's. This compatibility assumption applies regardless of the parties' spatial separation or the Hilbert-space dimension.

For the CHSH witness,

$$
\beta = \langle A_0B_0 + A_0B_1 + A_1B_0 - A_1B_1 \rangle,
$$

the classical bound is $|\beta| \leq 2$, and the maximum quantum magnitude is $2\sqrt{2}$. The reference state is a maximally entangled two-qubit singlet, with an ideal pair of anticommuting Pauli observables for each party. The code uses the convention in which the ideal singlet and observables give $\beta=-2\sqrt{2}$.

The method uses Jordan's lemma to reduce the optimization to four-dimensional subspaces. Here $\tilde{\beta}$ denotes the witness within a subspace, and $\beta$ denotes the full-system witness. Each run explores one subspace witness specified by `beta_val`. Obtaining full-system bounds requires taking the lower convex hull of optimized subspace values across witness values.

## Full-system fidelity bounds

The fidelity bounds depend on whether the basis is chosen to prioritize the measurement observables or the state.

Let $F_{\Psi}$ denote state fidelity and $F_M = \min_{M\in\{A,B\},\,r\in\{0,1\}} F_{M_r}$ the minimum fidelity among the four measurement observables. The bounds use the relative deviation $\epsilon$ from maximal CHSH violation.

$$
\epsilon = 1 - \frac{|\beta|}{2\sqrt{2}},
\qquad 2 \leq |\beta| \leq 2\sqrt{2}.
$$

| Basis choice | Fidelity bounds | Method |
| --- | --- | --- |
| Measurement-optimized basis | $F_M \geq 1-\epsilon$ | Analytical derivation |
| State-optimized basis | $F_{\Psi} \geq (1-\epsilon)^2 = \beta^2/8$ and $F_M \geq 1-1.81\epsilon$ | Numerical minimax analysis |

The state-fidelity bound exceeds $1/2$ throughout the CHSH-violating regime and reaches unity at maximal violation.

## How the numerical search works

1. Use the intervals in `params.py` to sample state and measurement parameters consistent with a fixed subspace witness.
2. For each candidate, seek local basis rotations that maximize the minimum of the four measurement fidelities under the state-fidelity constraint $F_\Psi \geq \tilde{\beta}^2/8$. The code passes the square-root threshold $-\tilde{\beta}/(2\sqrt{2})$ to the rotation optimizer.
3. Use simulated annealing to search for configurations with the lowest resulting measurement fidelity. The run starts with a larger set of Markov chains and switches to a smaller set and more thorough rotation optimization during refinement.

## Repository structure

| File | Purpose |
| --- | --- |
| [`main.py`](main.py) | Example annealing run, random seed, timing, and diagnostic plots. |
| [`simul_anneal.py`](simul_anneal.py) | Markov chains, annealing procedure, and constrained measurement-fidelity optimization. |
| [`params.py`](params.py) | CHSH witness evaluation and admissible parameter intervals. |
| [`st_fidelity.py`](st_fidelity.py) | State-fidelity calculations, maxima, and threshold-solving routines. |
| [`rotations.py`](rotations.py) | Vectorized three-dimensional rotations and iterative alignment of ideal observables. |
| [`temp.py`](temp.py) | Additional experimental routines. |

## Installation

Use Python 3 with NumPy and Matplotlib. Run these commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib
```

## Running the example

```bash
python main.py
```

The script seeds NumPy with `489` and runs at `beta_val=-1.99` with 1,700 chains for 103 exploration steps, then 700 chains for 11 refinement steps. It displays a histogram of the final recorded per-chain minima, prints timing and the smallest recorded fidelity, and plots the number of active chains with measurement fidelity below `0.5` at each step. Close the histogram window to reach the time-series plot.

The default `-1.99` lies on the classical side of the CHSH threshold. To explore a violation, choose a negative witness strictly between $-2\sqrt{2}$ and $-2$. Edit the call to `simul_anneal_proc` in `main.py` for an interactive run with different settings.

## Short run from Python

From the repository root, run this in Python for a small search at `beta_val=-2.259` with plots disabled.

```python
import numpy as np

from simul_anneal import simul_anneal_proc

np.random.seed(489)
lowest_op_fid, less_than_a = simul_anneal_proc(
    beta_val=-2.259,
    M=128,
    M_steps=1,
    K=80,
    K_steps=2,
    Tmax=0.001,
    details=False,
)
print(f"Lowest recorded measurement fidelity: {lowest_op_fid:.6f}")
print(f"Chains below 0.5 at each step: {list(map(int, less_than_a))}")
```

| Argument | Meaning |
| --- | --- |
| `beta_val` | Target subspace CHSH witness value. |
| `M`, `M_steps` | Initial chain count and number of exploration steps. |
| `K`, `K_steps` | Retained chain count and number of refinement steps. Use `69 <= K <= M` with the current diagnostics, which inspect chain index `68`. |
| `Tmax` | Maximum temperature in the annealing schedule. |
| `details` | Enable per-step diagnostics and the final histogram. |

`lowest_op_fid` is the smallest measurement fidelity in the chain history at the end of the run. The refinement phase recomputes fidelities for the retained chains and starts a fresh history. `less_than_a` contains `M_steps + K_steps` counts of active chains with measurement fidelity below `0.5`. Compare raw counts within a phase, since the chain count changes from `M` to `K` at refinement.

The current implementation prints intermediate diagnostics even with `details=False`. NumPy may also emit divide-by-zero warnings during the search. The short example completes with a finite fidelity and three counts.

## Research credit

Abu Ashik Md. Irfan and Gerardo Ortiz, *Minimax-Based Tight Bounds on Quantum Bipartite Correlation Sets*.
