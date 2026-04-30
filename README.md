# Self-testing CHSH (Quantum Certification)

This project implements a minimax-based framework for self-testing quantum states using the CHSH inequality.

## Overview

We reduce an infinite-dimensional optimization problem to a finite-dimensional one, enabling numerical computation of tight fidelity bounds.

## Features

* Simulated annealing optimization
* Gradient descent refinement
* CHSH witness evaluation
* Numerical fidelity bounds

## Structure

* `src/` → core implementation
* `results/` → plots and outputs
* `paper/` → research paper

## How to run

```bash
pip install -r requirements.txt
python src/main.py
```

## Reference

Based on our research work on quantum self-testing and CHSH correlations.
