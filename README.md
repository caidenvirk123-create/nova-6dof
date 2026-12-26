# NOVA: 6-DoF Aerospace Flight Simulation Engine

NOVA is a deterministic 6-Degree-of-Freedom (6-DoF) aerospace and astrodynamics simulation engine designed with a modular pipeline for launch trajectories, orbital mechanics, custom vehicle specs, aeroelasticity, and structural load analysis.

## System Architecture

NOVA runs a deterministic simulation pipeline with a clean separation between physics/state updates, viewport/UI rendering, and vehicle rendering:

- **Physics Core:** RK4 / RKMK4 numerical integrator evolving the baseline 13-dimensional state vector, with optional modal coordinate augmentation (`eta`, `eta_dot`) when structural bending modes are enabled.
- **Kinematics:** Quaternion-based attitude representation ($\mathbb{H}$) paired with $\mathrm{SO}(3)$ manifold rotational integration to prevent gimbal lock and manifold drift.
- **Vehicle Builder & Specs:** Kerbal-style interactive part builder with live mass, thrust-to-weight ratio ($\mathrm{TWR}$), and $\Delta v$ recalculation, plus JSON/TOML spec loading, structural limits, and launch failure checks.
- **Guidance & Control:** SAS rate-damping, control surface deflection modeling, IMU bending-rate pickup, and a 2nd-order notch filter to suppress modal spillover.
- **Structural & Aeroelastic Analysis:** Free-free Euler-Bernoulli beam solver (`nova/structural/beam_model.py`), two-way aeroelastic coupling (`nova/structural/aeroelastic.py`), bending-stress/margin evaluation, multibody buckling and shear yield checks, and isolated flex-ascent telemetry/HUD rendering.

### Mathematical Baseline

The simulation evolves the rigid-body state $\mathbf{y}(t)$ using the following dynamics (extended with modal coordinates $\boldsymbol{\eta}, \dot{\boldsymbol{\eta}}$ and generalized forces $\mathbf{Q}$ when `n_modes > 0`):

Translational:

$$\dot{\mathbf{v}}_{\text{ECI}} = \frac{\mathbf{F}_{\text{net}}}{m}$$

Rotational:

$$\dot{\boldsymbol{\omega}}_{\text{body}} = \mathbf{I}^{-1} \left( \boldsymbol{\tau}_{\text{net}} - \boldsymbol{\omega} \times (\mathbf{I}\boldsymbol{\omega}) \right)$$

Kinematic:

$$\dot{\mathbf{q}} = \frac{1}{2} \mathbf{q} \otimes \boldsymbol{\omega}_{\text{body}}$$

## Release & Version Roadmap

- [x] **v1.0.0** — Core deterministic 6-DoF engine, RK4 pipeline, N-body astrodynamics, HUD, and validation suite.
- [x] **v2.0.0** — $\mathrm{SO}(3)$ manifold rotational integration and Lie algebra $\mathfrak{so}(3)$ attitude control.
  - [x] **v2.1.0** — Interactive part builder, JSON/TOML ship importing, multi-part craft rendering, launch failure checks, and revamped UI.
- [x] **v3.0.0** — Euler-Bernoulli modal bending and aeroelastic coupling.
- [ ] **v4.0.0** — Autonomous GNC engine (EKF, Trajectory Optimizer, and MPC).
- [ ] **Post-v4.0.0** — Full rigid 3D body-frame mesh rendering and camera projection.

## Installation

To clone the repository and run the simulation:

```bash
git clone [https://github.com/caidenvirk123-create/nova-6dof.git](https://github.com/caidenvirk123-create/nova-6dof.git)
cd nova-6dof
pip install numpy pygame pytest
python3 main.py --mode sim --t_max 600