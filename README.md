# NOVA: 6-DoF Aerospace Flight Simulation Engine

NOVA is a deterministic 6-Degree-of-Freedom (6-DoF) aerospace and astrodynamics simulation engine designed with a modular pipeline for launch trajectories, orbital mechanics, custom vehicle specs, and structural load analysis.

## System Architecture

NOVA runs a deterministic simulation pipeline with a clean separation between physics/state updates, viewport/UI rendering, and vehicle rendering:

- **Physics Core:** RK4 numerical integrator evolving a 13-dimensional state vector.
- **Kinematics:** Quaternion-based attitude representation ($\mathbb{H}$) paired with $\mathrm{SO}(3)$ manifold rotational integration to prevent gimbal lock and manifold drift.
- **Vehicle Builder & Specs:** Kerbal-style interactive part builder with live mass, thrust-to-weight ratio ($\mathrm{TWR}$), and $\Delta v$ recalculation, plus JSON/TOML spec loading and launch failure checks.
- **Guidance & Control:** SAS rate-damping and control surface deflection modeling.
- **Structural Analysis:** Multibody component evaluation for buckling and shear yield margins.

### Mathematical Baseline

The simulation evolves the vehicle state $\mathbf{y}(t)$ using the following dynamics:

Translational:

$$\dot{\mathbf{v}}_{\text{ECI}} = \frac{\mathbf{F}_{\text{net}}}{m}$$

Rotational:

$$\dot{\boldsymbol{\omega}}_{\text{body}} = \mathbf{I}^{-1} \left( \boldsymbol{\tau}_{\text{net}} - \boldsymbol{\omega} \times (\mathbf{I}\boldsymbol{\omega}) \right)$$

Kinematic:

$$\dot{\mathbf{q}} = \frac{1}{2} \mathbf{q} \otimes \boldsymbol{\omega}_{\text{body}}$$

## Release & Version Roadmap

- [x] **v1.0.0** — Core deterministic 6-DoF engine, RK4 pipeline, N-body astrodynamics, HUD, and validation suite.
- [x] **v2.0.0** — $\mathrm{SO}(3)$ manifold rotational integration and Lie algebra $\mathfrak{so}(3)$ attitude control.
  - [x] **v2.1.0** — Revamped UI fonts and splash screen layout, Kerbal-style interactive rocket part builder with live specs, JSON/TOML ship upload, multi-part SpaceX/NASA rocket styling (with white triangle fallback and zoom scaling), and launch failure handling.
- [ ] **v3.0.0** — Euler-Bernoulli modal bending and aeroelastic coupling.
- [ ] **v4.0.0** — Autonomous GNC engine (EKF, Trajectory Optimizer, and MPC).
- [ ] **Post-v4.0.0** — Full rigid 3D body-frame mesh rendering and camera projection.

## Installation

To clone the repository and run the simulation:

```bash
git clone [https://github.com/caidenvirk123-create/nova-6dof.git](https://github.com/caidenvirk123-create/nova-6dof.git)
cd nova-6dof
pip install numpy pygame pytest
python3 main.py --mode sim --t_max 600