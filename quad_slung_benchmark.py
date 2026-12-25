"""
Underactuated Quadrotor Slung-Load Control Benchmark (All-in-One Runner)
========================================================================
A self-contained, reproducible graduate-level controls & simulation benchmark
running natively on Windows 11.

What this single script does automatically:
  1. Physics Verification (MuJoCo + Analytical Lagrangian Dynamics):
     - Checks zero-damping mechanical energy conservation across timesteps.
     - Matches MuJoCo free-hover swing FFT peak against the exact analytical
       coupled natural frequency: omega_n = sqrt((g / L) * (1 + m_p / m_q)).
     - Cross-checks analytical RK4 trajectories directly against MuJoCo.
  2. State Estimation & Controllers (Fair Comparison with Identical Q, R):
     - Extended Kalman Filter (EKF): Estimates full 8D state from noisy 5D
       sensors [x, z, theta, phi, dtheta] (unmeasured velocities estimated).
     - Discrete LQR Baseline: Linearized around hover with thrust clamping.
     - Constrained Nonlinear MPC (CasADi + IPOPT): Multiple-shooting nonlinear
       optimization enforcing physical rotor thrust limits [0, F_max] and soft
       pitch bounds, with LQR terminal cost for guaranteed stability.
  3. Head-to-Head Showcase + Monte Carlo Stress Test:
     - Tests aggressive waypoint tracking + impulse wind gusts + randomized
       payload mass mismatch (+/-25%) across N paired trials.
     - Logs 100% real, measured metrics to `results/metrics_summary.json`.
  4. Automatic Publication Figures & Animated GIF:
     - `results/fig1_physics_verification.png`
     - `results/fig2_trajectory_comparison.png`
     - `results/fig3_montecarlo_summary.png`
     - `results/quad_slung_demo.gif` (side-by-side LQR vs. NMPC animation)
  5. Optional RTX 5060 GPU RL Extension (`--train-rl`):
     - Wraps MuJoCo in a domain-randomized Gymnasium environment and trains
       a PyTorch CUDA PPO policy on your GPU, then benchmarks all 3 controllers.

Usage:
  Quick full run (~1-2 min):      python quad_slung_benchmark.py
  Larger CV Monte Carlo run:      python quad_slung_benchmark.py --trials 100
  Live 3D MuJoCo viewer demo:     python quad_slung_benchmark.py --viewer
  Add RTX 5060 GPU PPO training:  python quad_slung_benchmark.py --train-rl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Use non-interactive Matplotlib backend so figures save cleanly on Windows
# without freezing the script waiting for popup windows to close.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

# Verify core scientific dependencies with friendly error messages.
try:
    import mujoco
except ImportError:
    sys.exit(
        "[ERROR] 'mujoco' is not installed. Run the 1-line pip install command first."
    )

try:
    import casadi as ca
except ImportError:
    sys.exit(
        "[ERROR] 'casadi' is not installed. Run the 1-line pip install command first."
    )

try:
    from scipy.linalg import expm, solve_discrete_are
except ImportError:
    sys.exit(
        "[ERROR] 'scipy' is not installed. Run the 1-line pip install command first."
    )


# =============================================================================
# 1. PHYSICAL PARAMETERS & COORDINATE CONVENTIONS
# =============================================================================
@dataclass
class QuadSlungParams:
    """
    Physical parameters of the 2D planar quadrotor with a suspended payload.

    Generalized coordinates (4 DOF, 8 states):
      x     : Quadrotor horizontal CoM position [m] (+x right)
      z     : Quadrotor vertical CoM position [m] (+z up)
      theta : Quadrotor pitch angle [rad] (+theta rotates body-up toward +x)
      phi   : World payload swing angle [rad] (+phi swings payload toward +x)

    State vector:
      s = [x, z, theta, phi, dx, dz, dtheta, dphi]^T

    Control inputs (2 underactuated actuators):
      u = [F1, F2]^T  (left and right rotor thrusts [N], bounded in [0, F_max])
      Net thrust:     T   = F1 + F2          along [sin(theta), cos(theta)]
      Pitch torque:   tau = d * (F1 - F2)    around +y (rotates toward +x)
    """

    m_q: float = 1.20       # Quadrotor mass [kg]
    m_p: float = 0.40       # Nominal suspended payload mass [kg]
    I_y: float = 0.015      # Quadrotor pitch moment of inertia [kg*m^2]
    L: float = 0.80         # Cable length [m]
    d: float = 0.22         # Half rotor arm length [m]
    g: float = 9.81         # Gravitational acceleration [m/s^2]
    f_min: float = 0.0      # Minimum rotor thrust [N]
    f_max: float = 18.0     # Maximum rotor thrust [N] (TWR ~ 2.29 at nominal)

    @property
    def m_total(self) -> float:
        return self.m_q + self.m_p

    @property
    def hover_thrust_per_rotor(self) -> float:
        return 0.5 * self.m_total * self.g

    @property
    def analytical_swing_omega(self) -> float:
        """Exact linearized coupled free-hover swing frequency [rad/s]."""
        return math.sqrt((self.g / self.L) * (1.0 + self.m_p / self.m_q))


# =============================================================================
# 2. MUJOCO RIGID-BODY MODEL (IN-MEMORY MJCF)
# =============================================================================
def build_mjcf_xml(params: QuadSlungParams, sim_dt: float = 0.002) -> str:
    """
    Generate the MuJoCo MJCF XML string directly in memory.

    Coordinate mapping between MuJoCo joints and world state:
      - `qx`       (slide  +x) -> x
      - `qz`       (slide  +z) -> z
      - `qtheta`   (hinge  +y) -> theta
      - `qphi_rel` (hinge  -y) -> phi_rel = phi + theta
    Because the payload is attached via a frictionless pin at the quadrotor CoM
    with negligible self-spin inertia (1e-8 kg*m^2 vs m_p*L^2 = 0.256 kg*m^2),
    the world swing angle is exact: phi = qphi_rel - qtheta.
    """
    return f"""
    <mujoco model="planar_quad_slung">
      <compiler angle="radian" inertiafromgeom="auto"/>
      <option timestep="{sim_dt:.6f}" gravity="0 0 -{params.g:.6f}" integrator="RK4"/>
      <visual>
        <global offwidth="800" offheight="600"/>
      </visual>
      <asset>
        <texture type="skybox" builtin="gradient" rgb1="0.96 0.98 1.0" rgb2="0.84 0.89 0.95" width="256" height="256"/>
        <material name="quad_mat" rgba="0.10 0.32 0.62 1"/>
        <material name="rotor_mat" rgba="0.86 0.24 0.18 1"/>
        <material name="cable_mat" rgba="0.22 0.24 0.28 1"/>
        <material name="payload_mat" rgba="0.92 0.52 0.10 1"/>
      </asset>
      <worldbody>
        <light pos="1.0 -5.0 6.0" dir="0 1 -1" diffuse="0.9 0.9 0.9"/>
        <camera name="side_cam" pos="1.25 -5.8 1.8" xyaxes="1 0 0 0 0 1"/>
        <site name="target_marker" pos="2.5 0 2.2" size="0.08" rgba="0.12 0.72 0.32 0.65"/>

        <body name="quad" pos="0 0 0">
          <inertial pos="0 0 0" mass="{params.m_q:.6f}" diaginertia="{params.I_y:.6f} {params.I_y:.6f} {params.I_y:.6f}"/>
          <joint name="qx" type="slide" axis="1 0 0" damping="0"/>
          <joint name="qz" type="slide" axis="0 0 1" damping="0"/>
          <joint name="qtheta" type="hinge" axis="0 1 0" damping="0"/>

          <geom name="arm" type="capsule" fromto="-{params.d:.4f} 0 0 {params.d:.4f} 0 0" size="0.025" material="quad_mat" contype="0" conaffinity="0"/>
          <geom name="hub" type="box" size="0.06 0.04 0.032" material="quad_mat" contype="0" conaffinity="0"/>
          <site name="rotor_left" pos="-{params.d:.4f} 0 0" size="0.035" rgba="0.86 0.24 0.18 1"/>
          <site name="rotor_right" pos="{params.d:.4f} 0 0" size="0.035" rgba="0.86 0.24 0.18 1"/>

          <body name="payload" pos="0 0 0">
            <inertial pos="0 0 -{params.L:.6f}" mass="{params.m_p:.6f}" diaginertia="1e-8 1e-8 1e-8"/>
            <joint name="qphi_rel" type="hinge" axis="0 -1 0" damping="0"/>
            <geom name="cable" type="capsule" fromto="0 0 0 0 0 -{params.L:.6f}" size="0.008" material="cable_mat" contype="0" conaffinity="0"/>
            <geom name="load_mass" type="sphere" pos="0 0 -{params.L:.6f}" size="0.065" material="payload_mat" contype="0" conaffinity="0"/>
          </body>
        </body>
      </worldbody>

      <actuator>
        <general name="thrust_left" site="rotor_left" gear="0 0 1 0 0 0" ctrllimited="true" ctrlrange="{params.f_min:.4f} {params.f_max:.4f}"/>
        <general name="thrust_right" site="rotor_right" gear="0 0 1 0 0 0" ctrllimited="true" ctrlrange="{params.f_min:.4f} {params.f_max:.4f}"/>
      </actuator>
    </mujoco>
    """


class MuJoCoPlant:
    """Thin wrapper around MuJoCo providing clean world-frame 8D state I/O."""

    def __init__(self, params: QuadSlungParams, sim_dt: float = 0.002):
        self.params = params
        self.sim_dt = sim_dt
        xml = build_mjcf_xml(params, sim_dt=sim_dt)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.payload_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "payload"
        )
        self.target_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "target_marker"
        )

    def reset(self, state: np.ndarray) -> np.ndarray:
        """Reset MuJoCo to an exact world-frame 8D state vector."""
        mujoco.mj_resetData(self.model, self.data)
        x, z, theta, phi, dx, dz, dtheta, dphi = state
        self.data.qpos[0] = x
        self.data.qpos[1] = z
        self.data.qpos[2] = theta
        self.data.qpos[3] = phi + theta
        self.data.qvel[0] = dx
        self.data.qvel[1] = dz
        self.data.qvel[2] = dtheta
        self.data.qvel[3] = dphi + dtheta
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    def get_state(self) -> np.ndarray:
        """Read world-frame 8D state [x, z, theta, phi, dx, dz, dtheta, dphi]."""
        x = self.data.qpos[0]
        z = self.data.qpos[1]
        theta = self.data.qpos[2]
        phi = self.data.qpos[3] - theta
        dx = self.data.qvel[0]
        dz = self.data.qvel[1]
        dtheta = self.data.qvel[2]
        dphi = self.data.qvel[3] - dtheta
        return np.array([x, z, theta, phi, dx, dz, dtheta, dphi], dtype=float)

    def set_target_marker(self, x_ref: float, z_ref: float) -> None:
        self.model.site_pos[self.target_site_id] = [x_ref, 0.0, z_ref]

    def step(
        self, u: np.ndarray, n_substeps: int = 1, wind_force_x: float = 0.0
    ) -> np.ndarray:
        """
        Apply clamped rotor thrusts u = [F1, F2] and optional horizontal wind
        force on the payload CoM, stepping MuJoCo forward by n_substeps.
        """
        u_clamped = np.clip(u, self.params.f_min, self.params.f_max)
        self.data.ctrl[0] = float(u_clamped[0])
        self.data.ctrl[1] = float(u_clamped[1])
        self.data.xfrc_applied[:] = 0.0
        self.data.xfrc_applied[self.payload_body_id, 0] = float(wind_force_x)
        for _ in range(n_substeps):
            mujoco.mj_step(self.model, self.data)
        return self.get_state()


# =============================================================================
# 3. EXACT ANALYTICAL LAGRANGIAN DYNAMICS & LINEARIZATION
# =============================================================================
def analytical_rhs(
    state: np.ndarray,
    u: np.ndarray,
    p: QuadSlungParams,
    wind_force_x: float = 0.0,
) -> np.ndarray:
    """
    Exact closed-form Euler-Lagrange equations of motion (zero approximations).
    Derived from L = K - U for point-mass payload on a massless cable at CoM.
    """
    _, _, theta, phi, dx, dz, dtheta, dphi = state
    F1, F2 = u[0], u[1]
    T = F1 + F2
    tau = p.d * (F1 - F2)
    M = p.m_q + p.m_p

    s_th, c_th = math.sin(theta), math.cos(theta)
    s_ph, c_ph = math.sin(phi), math.cos(phi)

    # Exact closed-form payload angular acceleration
    ddphi = -(T * math.sin(theta + phi)) / (p.m_q * p.L) + (
        wind_force_x * c_ph
    ) / (p.m_p * p.L)

    # Exact quadrotor translational & rotational accelerations
    ddx = (
        T * s_th
        + wind_force_x
        + p.m_p * p.L * (dphi ** 2) * s_ph
        - p.m_p * p.L * ddphi * c_ph
    ) / M
    ddz = (
        T * c_th
        - M * p.g
        - p.m_p * p.L * (dphi ** 2) * c_ph
        - p.m_p * p.L * ddphi * s_ph
    ) / M
    ddtheta = tau / p.I_y

    return np.array([dx, dz, dtheta, dphi, ddx, ddz, ddtheta, ddphi], dtype=float)


def rk4_step(
    state: np.ndarray,
    u: np.ndarray,
    dt: float,
    p: QuadSlungParams,
    wind_force_x: float = 0.0,
) -> np.ndarray:
    """Classical 4th-order Runge-Kutta integrator for the analytical EOM."""
    k1 = analytical_rhs(state, u, p, wind_force_x)
    k2 = analytical_rhs(state + 0.5 * dt * k1, u, p, wind_force_x)
    k3 = analytical_rhs(state + 0.5 * dt * k2, u, p, wind_force_x)
    k4 = analytical_rhs(state + dt * k3, u, p, wind_force_x)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def casadi_rhs(x: ca.SX, u: ca.SX, p: QuadSlungParams) -> ca.SX:
    """Exact CasADi symbolic equivalent of `analytical_rhs` for Nonlinear MPC."""
    theta = x[2]
    phi = x[3]
    dx = x[4]
    dz = x[5]
    dtheta = x[6]
    dphi = x[7]

    F1, F2 = u[0], u[1]
    T = F1 + F2
    tau = p.d * (F1 - F2)
    M = p.m_q + p.m_p

    s_th, c_th = ca.sin(theta), ca.cos(theta)
    s_ph, c_ph = ca.sin(phi), ca.cos(phi)

    ddphi = -(T * ca.sin(theta + phi)) / (p.m_q * p.L)
    ddx = (
        T * s_th
        + p.m_p * p.L * (dphi ** 2) * s_ph
        - p.m_p * p.L * ddphi * c_ph
    ) / M
    ddz = (
        T * c_th
        - M * p.g
        - p.m_p * p.L * (dphi ** 2) * c_ph
        - p.m_p * p.L * ddphi * s_ph
    ) / M
    ddtheta = tau / p.I_y

    return ca.vertcat(dx, dz, dtheta, dphi, ddx, ddz, ddtheta, ddphi)


def oscillation_energy(state: np.ndarray, p: QuadSlungParams) -> float:
    """
    Total conservative oscillation energy during constant-hover-thrust motion
    (T = (m_q + m_p)*g, theta = 0):
      E_osc = K + m_p * g * L * (1 - cos(phi))
    """
    _, _, _, phi, dx, dz, dtheta, dphi = state
    dx_p = dx + p.L * dphi * math.cos(phi)
    dz_p = dz + p.L * dphi * math.sin(phi)
    K_q = 0.5 * p.m_q * (dx ** 2 + dz ** 2) + 0.5 * p.I_y * (dtheta ** 2)
    K_p = 0.5 * p.m_p * (dx_p ** 2 + dz_p ** 2)
    U_osc = p.m_p * p.g * p.L * (1.0 - math.cos(phi))
    return K_q + K_p + U_osc


def linearize_hover(
    p: QuadSlungParams, dt: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact continuous-time (A, B) and ZOH discrete-time (Ad, Bd) linearization
    around the hover equilibrium (theta=0, phi=0, F1=F2=(m_q+m_p)*g/2).
    """
    M = p.m_q + p.m_p
    A = np.zeros((8, 8), dtype=float)
    B = np.zeros((8, 2), dtype=float)

    # Kinematics: dq/dt = v
    A[0:4, 4:8] = np.eye(4)

    # Dynamics linearized at hover
    A[4, 2] = (M / p.m_q) * p.g           # d(ddx)/d(theta)
    A[4, 3] = (p.m_p / p.m_q) * p.g       # d(ddx)/d(phi)
    A[7, 2] = -(M * p.g) / (p.m_q * p.L)  # d(ddphi)/d(theta)
    A[7, 3] = -(M * p.g) / (p.m_q * p.L)  # d(ddphi)/d(phi)

    B[5, 0] = 1.0 / M                     # d(ddz)/dF1
    B[5, 1] = 1.0 / M                     # d(ddz)/dF2
    B[6, 0] = p.d / p.I_y                 # d(ddtheta)/dF1
    B[6, 1] = -p.d / p.I_y                # d(ddtheta)/dF2

    # Exact zero-order hold discretization via matrix exponential
    aug = np.zeros((10, 10), dtype=float)
    aug[0:8, 0:8] = A * dt
    aug[0:8, 8:10] = B * dt
    M_exp = expm(aug)
    Ad = M_exp[0:8, 0:8]
    Bd = M_exp[0:8, 8:10]
    return A, B, Ad, Bd


# =============================================================================
# 4. STAGE 1: PHYSICS VERIFICATION (ENERGY, COUPLED FREQUENCY, ODE MATCH)
# =============================================================================
def run_physics_verification(p: QuadSlungParams) -> Dict:
    """
    Prove simulator physical fidelity before running any controller:
      1. Mechanical energy conservation across timesteps dt in {0.005, 0.002, 0.001} s.
      2. Coupled swing frequency FFT vs. analytical sqrt((g/L)*(1 + m_p/m_q)).
      3. Analytical RK4 trajectory vs. MuJoCo under dynamic thrust/torque chirp.
    """
    print("\n[Stage 1/4] Verifying MuJoCo physics & analytical Lagrangian dynamics...")
    u_hov = np.array([p.hover_thrust_per_rotor, p.hover_thrust_per_rotor])

    # --- Test A: Energy conservation across timesteps (large 20-deg swing) ---
    dts = [0.005, 0.002, 0.001]
    energy_results = {}
    t_energy = 12.0
    x0_energy = np.array([0.0, 1.5, 0.0, math.radians(20.0), 0.0, 0.0, 0.0, 0.0])

    for dt in dts:
        plant = MuJoCoPlant(p, sim_dt=dt)
        state = plant.reset(x0_energy)
        n_steps = int(round(t_energy / dt))
        energies = np.empty(n_steps + 1)
        times = np.linspace(0.0, t_energy, n_steps + 1)
        energies[0] = oscillation_energy(state, p)
        for k in range(n_steps):
            state = plant.step(u_hov, n_substeps=1)
            energies[k + 1] = oscillation_energy(state, p)
        rel_drift = np.abs(energies - energies[0]) / max(energies[0], 1e-12)
        energy_results[dt] = {
            "times": times,
            "rel_drift": rel_drift,
            "max_rel_drift": float(np.max(rel_drift)),
        }

    # --- Test B: Coupled linear swing frequency FFT (small 2-deg swing) ---
    dt_fft = 0.002
    t_fft = 35.0
    n_fft_steps = int(round(t_fft / dt_fft))
    plant_fft = MuJoCoPlant(p, sim_dt=dt_fft)
    x0_fft = np.array([0.0, 1.5, 0.0, math.radians(2.0), 0.0, 0.0, 0.0, 0.0])
    state = plant_fft.reset(x0_fft)
    phi_hist = np.empty(n_fft_steps)
    for k in range(n_fft_steps):
        phi_hist[k] = state[3]
        state = plant_fft.step(u_hov, n_substeps=1)

    # Hann-windowed zero-padded FFT for sub-millihertz peak resolution
    window = np.hanning(n_fft_steps)
    n_pad = 1 << 18
    spectrum = np.abs(np.fft.rfft((phi_hist - np.mean(phi_hist)) * window, n=n_pad))
    freqs_hz = np.fft.rfftfreq(n_pad, d=dt_fft)
    peak_idx = int(np.argmax(spectrum[1:]) + 1)
    # Quadratic interpolation around peak bin
    if 1 <= peak_idx < len(spectrum) - 1:
        y0, y1, y2 = spectrum[peak_idx - 1], spectrum[peak_idx], spectrum[peak_idx + 1]
        delta_bin = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2 + 1e-18)
        f_meas_hz = (peak_idx + delta_bin) * (freqs_hz[1] - freqs_hz[0])
    else:
        f_meas_hz = float(freqs_hz[peak_idx])

    omega_meas = 2.0 * math.pi * f_meas_hz
    omega_exact = p.analytical_swing_omega
    omega_err_pct = abs(omega_meas - omega_exact) / omega_exact * 100.0

    # --- Test C: Analytical RK4 vs. MuJoCo under aggressive dynamic excitation ---
    dt_cmp = 0.002
    t_cmp = 3.0
    n_cmp = int(round(t_cmp / dt_cmp))
    x0_cmp = np.array([0.0, 1.5, 0.08, -0.15, 0.2, 0.0, 0.0, 0.3])
    plant_cmp = MuJoCoPlant(p, sim_dt=dt_cmp)
    s_mj = plant_cmp.reset(x0_cmp)
    s_ode = x0_cmp.copy()
    mj_traj = np.empty((n_cmp + 1, 8))
    ode_traj = np.empty((n_cmp + 1, 8))
    mj_traj[0], ode_traj[0] = s_mj, s_ode
    t_cmp_arr = np.linspace(0.0, t_cmp, n_cmp + 1)

    for k in range(n_cmp):
        t_now = k * dt_cmp
        # Time-varying open-loop thrust + pitch torque excitation
        f_base = p.hover_thrust_per_rotor + 0.8 * math.sin(2.5 * t_now)
        f_diff = 0.12 * math.cos(4.2 * t_now)
        u_cmd = np.array([f_base + f_diff, f_base - f_diff])
        s_mj = plant_cmp.step(u_cmd, n_substeps=1)
        s_ode = rk4_step(s_ode, u_cmd, dt_cmp, p)
        mj_traj[k + 1], ode_traj[k + 1] = s_mj, s_ode

    pos_rmse = float(np.sqrt(np.mean((mj_traj[:, 0:2] - ode_traj[:, 0:2]) ** 2)))
    ang_rmse = float(np.sqrt(np.mean((mj_traj[:, 2:4] - ode_traj[:, 2:4]) ** 2)))

    print(
        f"  -> Energy drift (dt=0.002s): {energy_results[0.002]['max_rel_drift']:.2e} "
        f"(dt=0.001s: {energy_results[0.001]['max_rel_drift']:.2e})"
    )
    print(
        f"  -> Coupled swing freq: MuJoCo={omega_meas:.5f} rad/s vs. "
        f"Analytical={omega_exact:.5f} rad/s (error={omega_err_pct:.4f}%)"
    )
    print(
        f"  -> MuJoCo vs. Analytical RK4 (3s dynamic chirp): "
        f"pos RMSE={pos_rmse:.2e} m, angle RMSE={ang_rmse:.2e} rad"
    )

    return {
        "energy_results": energy_results,
        "freqs_hz": freqs_hz,
        "spectrum": spectrum / (np.max(spectrum) + 1e-12),
        "omega_meas_rad_s": float(omega_meas),
        "omega_exact_rad_s": float(omega_exact),
        "omega_error_pct": float(omega_err_pct),
        "t_cmp": t_cmp_arr,
        "mj_traj": mj_traj,
        "ode_traj": ode_traj,
        "ode_match_pos_rmse_m": pos_rmse,
        "ode_match_ang_rmse_rad": ang_rmse,
    }


# =============================================================================
# 5. EXTENDED KALMAN FILTER (NOISY 5D SENSORS -> FULL 8D STATE)
# =============================================================================
class ExtendedKalmanFilter:
    """
    Discrete Extended Kalman Filter estimating the full 8D state from 5 noisy
    sensor channels: y = [x, z, theta, phi, dtheta]^T.
    Unmeasured velocities [dx, dz, dphi] are reconstructed via the nonlinear
    Lagrangian dynamics model.
    """

    def __init__(self, params: QuadSlungParams, dt: float):
        self.p = params
        self.dt = dt
        # Measurement matrix H selects [x, z, theta, phi, dtheta]
        self.H = np.zeros((5, 8), dtype=float)
        self.H[0, 0] = 1.0  # x (mocap/position)
        self.H[1, 1] = 1.0  # z (mocap/altimeter)
        self.H[2, 2] = 1.0  # theta (IMU pitch)
        self.H[3, 3] = 1.0  # phi (cable encoder / vision)
        self.H[4, 6] = 1.0  # dtheta (IMU gyroscope)

        # Realistic sensor noise standard deviations
        self.meas_std = np.array([0.015, 0.015, 0.010, 0.012, 0.020], dtype=float)
        self.R_meas = np.diag(self.meas_std ** 2)
        self.Q_proc = np.diag(
            [1e-5, 1e-5, 1e-5, 2e-5, 8e-3, 8e-3, 5e-3, 1.5e-2]
        )
        self.x_hat = np.zeros(8, dtype=float)
        self.P = np.eye(8, dtype=float) * 0.05

    def reset(self, x0: np.ndarray) -> None:
        self.x_hat = x0.copy()
        self.P = np.diag([1e-3, 1e-3, 1e-3, 1e-3, 2e-2, 2e-2, 1e-2, 2e-2])

    def sample_measurement(self, true_state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Generate noisy 5D measurement vector from ground-truth MuJoCo state."""
        return self.H @ true_state + rng.normal(0.0, self.meas_std)

    def _step_model(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Two RK4 substeps over control interval dt."""
        x_mid = rk4_step(x, u, 0.5 * self.dt, self.p)
        return rk4_step(x_mid, u, 0.5 * self.dt, self.p)

    def _numerical_jacobian(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Central finite-difference Jacobian F = df/dx around (x, u)."""
        eps = 1e-5
        F = np.zeros((8, 8), dtype=float)
        for i in range(8):
            dx = np.zeros(8, dtype=float)
            dx[i] = eps
            F[:, i] = (
                self._step_model(x + dx, u) - self._step_model(x - dx, u)
            ) / (2.0 * eps)
        return F

    def predict(self, u_prev: np.ndarray) -> np.ndarray:
        F = self._numerical_jacobian(self.x_hat, u_prev)
        self.x_hat = self._step_model(self.x_hat, u_prev)
        self.P = F @ self.P @ F.T + self.Q_proc
        return self.x_hat

    def update(self, y: np.ndarray) -> np.ndarray:
        innov = y - (self.H @ self.x_hat)
        S = self.H @ self.P @ self.H.T + self.R_meas
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x_hat = self.x_hat + K @ innov
        # Joseph-form covariance update preserves symmetry & positive-definiteness
        I_KH = np.eye(8) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R_meas @ K.T
        return self.x_hat


# =============================================================================
# 6. CONTROLLERS: DISCRETE LQR & CONSTRAINED NONLINEAR MPC (CASADI + IPOPT)
# =============================================================================
# Shared cost weights so LQR and Nonlinear MPC are compared fairly
Q_SHARED = np.diag([18.0, 26.0, 2.5, 24.0, 4.5, 5.5, 0.4, 3.5])
R_SHARED = np.diag([0.04, 0.04])


class LQRController:
    """Discrete-time LQR baseline around hover with physical thrust clamping."""

    def __init__(self, params: QuadSlungParams, dt: float):
        self.p = params
        self.dt = dt
        self.u_hov = np.array([params.hover_thrust_per_rotor] * 2, dtype=float)
        _, _, Ad, Bd = linearize_hover(params, dt)
        self.P_riccati = solve_discrete_are(Ad, Bd, Q_SHARED, R_SHARED)
        self.K = np.linalg.inv(R_SHARED + Bd.T @ self.P_riccati @ Bd) @ (
            Bd.T @ self.P_riccati @ Ad
        )

    def reset(self) -> None:
        pass

    def compute(self, x_est: np.ndarray, x_ref: np.ndarray) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        u = self.u_hov - self.K @ (x_est - x_ref)
        u = np.clip(u, self.p.f_min, self.p.f_max)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return u, latency_ms


class NonlinearMPCController:
    """
    Multiple-shooting Nonlinear MPC solved with CasADi + IPOPT.
    Enforces hard physical thrust bounds [0, F_max] and soft pitch limits
    (|theta| <= 40 deg via slack variables so IPOPT never becomes infeasible),
    using the LQR discrete Riccati matrix P as the terminal cost.
    """

    def __init__(
        self,
        params: QuadSlungParams,
        dt: float,
        horizon: int = 25,
        pitch_limit_deg: float = 40.0,
    ):
        self.p = params
        self.dt = dt
        self.N = horizon
        self.u_hov = np.array([params.hover_thrust_per_rotor] * 2, dtype=float)
        self.lqr_backup = LQRController(params, dt)

        # Build symbolic RK4 integrator (2 substeps per control interval)
        x_sym = ca.SX.sym("x", 8)
        u_sym = ca.SX.sym("u", 2)
        h = 0.5 * dt
        x_next = x_sym
        for _ in range(2):
            k1 = casadi_rhs(x_next, u_sym, params)
            k2 = casadi_rhs(x_next + 0.5 * h * k1, u_sym, params)
            k3 = casadi_rhs(x_next + 0.5 * h * k2, u_sym, params)
            k4 = casadi_rhs(x_next + h * k3, u_sym, params)
            x_next = x_next + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.f_step = ca.Function("f_step", [x_sym, u_sym], [x_next])

        # Build multiple-shooting NLP once (reused with warm-starting every step)
        self.opti = ca.Opti()
        self.X = self.opti.variable(8, horizon + 1)
        self.U = self.opti.variable(2, horizon)
        self.S = self.opti.variable(1, horizon + 1)  # Soft pitch slack >= 0

        self.P_x0 = self.opti.parameter(8)
        self.P_xref = self.opti.parameter(8)

        Q_ca = ca.DM(Q_SHARED)
        R_ca = ca.DM(R_SHARED)
        P_term = ca.DM(self.lqr_backup.P_riccati)
        u_hov_ca = ca.DM(self.u_hov)

        cost = 0
        self.opti.subject_to(self.X[:, 0] == self.P_x0)
        for k in range(horizon):
            err = self.X[:, k] - self.P_xref
            du = self.U[:, k] - u_hov_ca
            cost += ca.mtimes([err.T, Q_ca, err]) + ca.mtimes([du.T, R_ca, du])
            self.opti.subject_to(
                self.X[:, k + 1] == self.f_step(self.X[:, k], self.U[:, k])
            )

        err_N = self.X[:, horizon] - self.P_xref
        cost += ca.mtimes([err_N.T, P_term, err_N]) + 1500.0 * ca.sumsqr(self.S)

        # Physical actuator bounds (hard) + pitch safety corridor (soft)
        pitch_lim = math.radians(pitch_limit_deg)
        self.opti.subject_to(self.opti.bounded(params.f_min, self.U, params.f_max))
        self.opti.subject_to(self.S >= 0)
        self.opti.subject_to(self.X[2, :] <= pitch_lim + self.S)
        self.opti.subject_to(self.X[2, :] >= -pitch_lim - self.S)

        self.opti.minimize(cost)
        self.opti.solver(
            "ipopt",
            {
                "print_time": 0,
                "ipopt.print_level": 0,
                "ipopt.sb": "yes",
                "ipopt.max_iter": 75,
                "ipopt.tol": 1e-4,
                "ipopt.acceptable_tol": 1e-3,
                "ipopt.warm_start_init_point": "yes",
            },
        )

        self.X_guess: Optional[np.ndarray] = None
        self.U_guess: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.X_guess = None
        self.U_guess = None

    def compute(self, x_est: np.ndarray, x_ref: np.ndarray) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        self.opti.set_value(self.P_x0, x_est)
        self.opti.set_value(self.P_xref, x_ref)

        if self.X_guess is None or self.U_guess is None:
            self.X_guess = np.tile(x_est[:, None], (1, self.N + 1))
            self.U_guess = np.tile(self.u_hov[:, None], (1, self.N))

        self.opti.set_initial(self.X, self.X_guess)
        self.opti.set_initial(self.U, self.U_guess)
        self.opti.set_initial(self.S, 0.0)

        try:
            sol = self.opti.solve()
            X_sol = np.array(sol.value(self.X))
            U_sol = np.array(sol.value(self.U))
            u_cmd = U_sol[:, 0]
            # Shift warm-start guess forward by one timestep
            self.X_guess = np.hstack([X_sol[:, 1:], X_sol[:, -1:]])
            self.U_guess = np.hstack([U_sol[:, 1:], U_sol[:, -1:]])
        except RuntimeError:
            # Retrieve best available iterate or safely fall back to LQR
            try:
                u_cmd = np.array(self.opti.debug.value(self.U[:, 0]), dtype=float)
                if not np.all(np.isfinite(u_cmd)):
                    u_cmd, _ = self.lqr_backup.compute(x_est, x_ref)
            except Exception:
                u_cmd, _ = self.lqr_backup.compute(x_est, x_ref)
            self.X_guess = None
            self.U_guess = None

        u_cmd = np.clip(u_cmd, self.p.f_min, self.p.f_max)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return u_cmd, latency_ms


# =============================================================================
# 7. CLOSED-LOOP ROLLOUT ENGINE & METRICS COMPUTATION
# =============================================================================
def run_closed_loop_episode(
    controller,
    nominal_params: QuadSlungParams,
    true_params: QuadSlungParams,
    x_init: np.ndarray,
    x_target: np.ndarray,
    seed: int,
    duration_s: float = 7.0,
    ctrl_dt: float = 0.04,
    sim_dt: float = 0.002,
    step_time_s: float = 0.20,
    wind_window: Tuple[float, float] = (3.2, 3.6),
    wind_force_n: float = 2.8,
    use_ekf: bool = True,
) -> Dict:
    """
    Execute a single closed-loop episode on the MuJoCo plant with realistic
    noisy sensors, EKF state estimation, and impulse wind disturbance.
    """
    rng = np.random.default_rng(seed)
    plant = MuJoCoPlant(true_params, sim_dt=sim_dt)
    n_substeps = int(round(ctrl_dt / sim_dt))
    n_steps = int(round(duration_s / ctrl_dt))

    ekf = ExtendedKalmanFilter(nominal_params, dt=ctrl_dt)
    controller.reset()

    state = plant.reset(x_init)
    ekf.reset(x_init)
    u_prev = np.array([nominal_params.hover_thrust_per_rotor] * 2, dtype=float)

    times = np.linspace(0.0, duration_s, n_steps + 1)
    true_hist = np.zeros((n_steps + 1, 8))
    est_hist = np.zeros((n_steps + 1, 8))
    ref_hist = np.zeros((n_steps + 1, 8))
    u_hist = np.zeros((n_steps, 2))
    wind_hist = np.zeros(n_steps)
    latencies_ms = np.zeros(n_steps)

    true_hist[0] = state
    est_hist[0] = state
    ref_hist[0] = x_init

    survived = True
    fail_step = n_steps

    for k in range(n_steps):
        t_now = k * ctrl_dt
        x_ref = x_target if t_now >= step_time_s else x_init
        ref_hist[k] = x_ref

        if use_ekf:
            if k > 0:
                ekf.predict(u_prev)
            y_meas = ekf.sample_measurement(state, rng)
            x_est = ekf.update(y_meas)
        else:
            x_est = state.copy()
        est_hist[k] = x_est

        u_cmd, lat_ms = controller.compute(x_est, x_ref)
        u_hist[k] = u_cmd
        latencies_ms[k] = lat_ms

        wind_f = wind_force_n if (wind_window[0] <= t_now <= wind_window[1]) else 0.0
        wind_hist[k] = wind_f

        state = plant.step(u_cmd, n_substeps=n_substeps, wind_force_x=wind_f)
        true_hist[k + 1] = state
        u_prev = u_cmd

        # Check physical survival limits (flip, crash, or divergence)
        if (
            abs(state[2]) > math.radians(80.0)
            or abs(state[3]) > math.radians(85.0)
            or state[1] < 0.20
            or abs(state[0] - x_ref[0]) > 6.5
            or not np.all(np.isfinite(state))
        ):
            survived = False
            fail_step = k + 1
            true_hist[k + 2 :] = state
            est_hist[k + 1 :] = x_est
            ref_hist[k + 1 :] = x_ref
            break

    ref_hist[n_steps] = x_target
    est_hist[n_steps] = ekf.x_hat if use_ekf else state

    valid = slice(0, fail_step + 1)
    pos_err = true_hist[valid, 0:2] - ref_hist[valid, 0:2]
    pos_rmse = float(np.sqrt(np.mean(np.sum(pos_err ** 2, axis=1))))
    max_swing_deg = float(np.degrees(np.max(np.abs(true_hist[valid, 3]))))
    max_pitch_deg = float(np.degrees(np.max(np.abs(true_hist[valid, 2]))))
    ekf_pos_rmse = float(
        np.sqrt(
            np.mean(
                np.sum((est_hist[valid, 0:2] - true_hist[valid, 0:2]) ** 2, axis=1)
            )
        )
    )
    ekf_phi_rmse_deg = float(
        np.degrees(np.sqrt(np.mean((est_hist[valid, 3] - true_hist[valid, 3]) ** 2)))
    )
    ctrl_energy = float(np.sum(u_hist[:fail_step] ** 2) * ctrl_dt)
    mean_lat = float(np.mean(latencies_ms[: max(fail_step, 1)]))
    p95_lat = float(np.percentile(latencies_ms[: max(fail_step, 1)], 95))

    return {
        "times": times,
        "true_hist": true_hist,
        "est_hist": est_hist,
        "ref_hist": ref_hist,
        "u_hist": u_hist,
        "wind_hist": wind_hist,
        "survived": survived,
        "metrics": {
            "survived": bool(survived),
            "pos_rmse_m": pos_rmse,
            "max_swing_deg": max_swing_deg,
            "max_pitch_deg": max_pitch_deg,
            "ctrl_energy_n2s": ctrl_energy,
            "mean_latency_ms": mean_lat,
            "p95_latency_ms": p95_lat,
            "ekf_pos_rmse_m": ekf_pos_rmse,
            "ekf_phi_rmse_deg": ekf_phi_rmse_deg,
        },
    }


def run_monte_carlo_suite(
    controllers: Dict[str, object],
    nominal_params: QuadSlungParams,
    n_trials: int,
    ctrl_dt: float = 0.04,
) -> Dict[str, Dict]:
    """
    Run paired Monte Carlo trials across randomized payload mass mismatch
    (+/-25%), randomized aggressive waypoint jumps, and impulse wind gusts.
    Every controller faces the EXACT same sequence of environments and noise.
    """
    print(
        f"\n[Stage 3/4] Running {n_trials}-trial paired Monte Carlo benchmark "
        "(+/-25% payload mass, random waypoints, impulse wind gusts, noisy EKF)..."
    )
    rng_env = np.random.default_rng(2026)

    # Pre-generate identical trial specifications for all controllers
    trial_specs = []
    for i in range(n_trials):
        mp_true = float(nominal_params.m_p * rng_env.uniform(0.75, 1.25))
        L_true = float(nominal_params.L * rng_env.uniform(0.92, 1.08))
        x_goal = float(rng_env.uniform(1.6, 3.2))
        z_goal = float(rng_env.uniform(1.2, 2.3))
        wind_f = float(rng_env.choice([-1.0, 1.0]) * rng_env.uniform(1.8, 3.6))
        wind_t0 = float(rng_env.uniform(2.6, 3.6))
        trial_specs.append(
            {
                "seed": 1000 + i,
                "true_params": QuadSlungParams(
                    m_q=nominal_params.m_q,
                    m_p=mp_true,
                    I_y=nominal_params.I_y,
                    L=L_true,
                    d=nominal_params.d,
                    g=nominal_params.g,
                    f_min=nominal_params.f_min,
                    f_max=nominal_params.f_max,
                ),
                "x_init": np.array([0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                "x_target": np.array([x_goal, z_goal, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                "wind_window": (wind_t0, wind_t0 + 0.40),
                "wind_force_n": wind_f,
            }
        )

    results_by_ctrl: Dict[str, Dict] = {}
    for name, ctrl in controllers.items():
        t_start = time.perf_counter()
        trial_metrics = []
        for idx, spec in enumerate(trial_specs):
            ep = run_closed_loop_episode(
                controller=ctrl,
                nominal_params=nominal_params,
                true_params=spec["true_params"],
                x_init=spec["x_init"],
                x_target=spec["x_target"],
                seed=spec["seed"],
                duration_s=6.5,
                ctrl_dt=ctrl_dt,
                wind_window=spec["wind_window"],
                wind_force_n=spec["wind_force_n"],
                use_ekf=True,
            )
            trial_metrics.append(ep["metrics"])
            if (idx + 1) % max(1, n_trials // 4) == 0 or (idx + 1) == n_trials:
                print(
                    f"  [{name}] Completed {idx + 1}/{n_trials} trials "
                    f"({time.perf_counter() - t_start:.1f}s)"
                )

        survived_list = [m for m in trial_metrics if m["survived"]]
        survival_pct = 100.0 * len(survived_list) / max(n_trials, 1)

        def _stat(key: str, only_survived: bool = True) -> Tuple[float, float]:
            src = survived_list if (only_survived and survived_list) else trial_metrics
            vals = [m[key] for m in src]
            return float(np.mean(vals)), float(np.std(vals))

        pos_mean, pos_std = _stat("pos_rmse_m")
        swing_mean, swing_std = _stat("max_swing_deg")
        energy_mean, energy_std = _stat("ctrl_energy_n2s")
        lat_mean, lat_std = _stat("mean_latency_ms", only_survived=False)
        p95_mean, _ = _stat("p95_latency_ms", only_survived=False)

        results_by_ctrl[name] = {
            "n_trials": n_trials,
            "survival_rate_pct": survival_pct,
            "pos_rmse_m_mean": pos_mean,
            "pos_rmse_m_std": pos_std,
            "max_swing_deg_mean": swing_mean,
            "max_swing_deg_std": swing_std,
            "ctrl_energy_mean": energy_mean,
            "ctrl_energy_std": energy_std,
            "latency_ms_mean": lat_mean,
            "latency_ms_std": lat_std,
            "latency_p95_ms_mean": p95_mean,
            "raw_trials": trial_metrics,
        }

    return results_by_ctrl


# =============================================================================
# 8. OPTIONAL RTX 5060 GPU PPO TRAINER (`--train-rl`)
# =============================================================================
def train_and_wrap_gpu_ppo(
    nominal_params: QuadSlungParams,
    out_dir: Path,
    total_timesteps: int = 250_000,
    ctrl_dt: float = 0.04,
):
    """
    Optional Milestone 3: Train a Domain-Randomized PPO policy on your RTX 5060
    GPU using PyTorch + Gymnasium + Stable-Baselines3.
    """
    try:
        import gymnasium as gym
        from gymnasium import spaces
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
    except ImportError as exc:
        print(
            f"\n[INFO] Skipping --train-rl because an optional RL package is missing: {exc}"
        )
        print(
            "       Install when ready with:\n"
            "       pip install gymnasium stable-baselines3\n"
            "       pip install torch --index-url https://download.pytorch.org/whl/cu128"
        )
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"\n[Optional GPU RL] Training Domain-Randomized PPO on {device.upper()} ({gpu_name})...")

    class QuadSlungGymEnv(gym.Env):
        def __init__(self, seed_offset: int = 0):
            super().__init__()
            self.nom = nominal_params
            self.ctrl_dt = ctrl_dt
            self.sim_dt = 0.002
            self.n_substeps = int(round(ctrl_dt / self.sim_dt))
            self.max_steps = int(round(6.5 / ctrl_dt))
            self.rng = np.random.default_rng(42 + seed_offset)
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
            self.observation_space = spaces.Box(
                low=-20.0, high=20.0, shape=(8,), dtype=np.float32
            )
            self.plant = MuJoCoPlant(self.nom, sim_dt=self.sim_dt)
            self.x_ref = np.array([0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            self.step_count = 0
            self.wind_t0 = 3.0
            self.wind_f = 0.0
            self.state = np.zeros(8)

        def _obs(self) -> np.ndarray:
            err = self.state - self.x_ref
            return np.clip(err, -20.0, 20.0).astype(np.float32)

        def reset(self, *, seed=None, options=None):
            if seed is not None:
                self.rng = np.random.default_rng(seed)
            mp = float(self.nom.m_p * self.rng.uniform(0.75, 1.25))
            L = float(self.nom.L * self.rng.uniform(0.92, 1.08))
            p_rand = QuadSlungParams(
                m_q=self.nom.m_q, m_p=mp, I_y=self.nom.I_y, L=L, d=self.nom.d
            )
            self.plant = MuJoCoPlant(p_rand, sim_dt=self.sim_dt)
            x0 = np.array(
                [
                    0.0,
                    1.5,
                    self.rng.uniform(-0.15, 0.15),
                    self.rng.uniform(-0.20, 0.20),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]
            )
            self.x_ref = np.array(
                [
                    self.rng.uniform(-2.5, 2.5),
                    self.rng.uniform(1.1, 2.3),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]
            )
            self.wind_t0 = float(self.rng.uniform(2.0, 4.0))
            self.wind_f = float(self.rng.uniform(-3.5, 3.5))
            self.step_count = 0
            self.state = self.plant.reset(x0)
            return self._obs(), {}

        def step(self, action):
            u_hov = self.nom.hover_thrust_per_rotor
            u = np.clip(u_hov + np.asarray(action, dtype=float) * u_hov, self.nom.f_min, self.nom.f_max)
            t_now = self.step_count * self.ctrl_dt
            wf = self.wind_f if (self.wind_t0 <= t_now <= self.wind_t0 + 0.4) else 0.0
            self.state = self.plant.step(u, n_substeps=self.n_substeps, wind_force_x=wf)
            self.step_count += 1

            err = self.state - self.x_ref
            du = u - u_hov
            cost = float(err @ Q_SHARED @ err + du @ R_SHARED @ du)
            reward = 2.0 - 0.015 * cost

            failed = (
                abs(self.state[2]) > math.radians(75.0)
                or abs(self.state[3]) > math.radians(80.0)
                or self.state[1] < 0.25
                or abs(err[0]) > 6.0
            )
            if failed:
                reward -= 40.0
            truncated = self.step_count >= self.max_steps
            return self._obs(), reward, bool(failed), truncated, {}

    vec_env = DummyVecEnv([lambda i=i: QuadSlungGymEnv(seed_offset=i) for i in range(8)])
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        policy_kwargs=dict(net_arch=[128, 128]),
        device=device,
        verbose=1,
    )
    model.learn(total_timesteps=total_timesteps)
    model_path = out_dir / "ppo_quad_slung.zip"
    model.save(str(model_path))
    print(f"  -> Saved trained PPO policy to {model_path}")

    class PPOWrapper:
        def __init__(self, sb3_model, params: QuadSlungParams):
            self.model = sb3_model
            self.p = params

        def reset(self) -> None:
            pass

        def compute(self, x_est: np.ndarray, x_ref: np.ndarray) -> Tuple[np.ndarray, float]:
            t0 = time.perf_counter()
            obs = np.clip(x_est - x_ref, -20.0, 20.0).astype(np.float32)
            act, _ = self.model.predict(obs, deterministic=True)
            u_hov = self.p.hover_thrust_per_rotor
            u = np.clip(u_hov + np.asarray(act, dtype=float) * u_hov, self.p.f_min, self.p.f_max)
            return u, (time.perf_counter() - t0) * 1000.0

    return PPOWrapper(model, nominal_params)


# =============================================================================
# 9. PUBLICATION-GRADE PLOTS & SIDE-BY-SIDE ANIMATED GIF
# =============================================================================
def save_verification_figure(verif: Dict, out_path: Path) -> None:
    """Figure 1: Energy conservation convergence + Coupled swing FFT + ODE match."""
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=160)

    # Panel A: Energy conservation across timesteps
    ax = axes[0]
    for dt, d in verif["energy_results"].items():
        ax.semilogy(
            d["times"],
            np.maximum(d["rel_drift"], 1e-12),
            lw=1.8,
            label=f"dt = {dt:.3f} s (max {d['max_rel_drift']:.1e})",
        )
    ax.set_title("A. Mechanical Energy Conservation")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Relative Drift |E(t) - E(0)| / E(0)")
    ax.legend(fontsize=8, loc="lower right")

    # Panel B: Coupled swing frequency FFT
    ax = axes[1]
    omega_axis = 2.0 * math.pi * verif["freqs_hz"]
    mask = omega_axis <= 10.0
    ax.plot(omega_axis[mask], verif["spectrum"][mask], color="#1f5aa6", lw=2.0, label="MuJoCo FFT")
    ax.axvline(
        verif["omega_exact_rad_s"],
        color="#d63031",
        ls="--",
        lw=1.8,
        label=f"Analytical $\\omega_n$ = {verif['omega_exact_rad_s']:.4f} rad/s",
    )
    ax.set_title(f"B. Coupled Swing Frequency (Err: {verif['omega_error_pct']:.3f}%)")
    ax.set_xlabel("Angular Frequency $\\omega$ [rad/s]")
    ax.set_ylabel("Normalized FFT Magnitude")
    ax.legend(fontsize=8)

    # Panel C: MuJoCo vs. Analytical Lagrangian RK4 dynamic chirp
    ax = axes[2]
    t_c = verif["t_cmp"]
    ax.plot(t_c, np.degrees(verif["mj_traj"][:, 3]), color="#1f5aa6", lw=2.4, label="MuJoCo $\\phi(t)$")
    ax.plot(
        t_c,
        np.degrees(verif["ode_traj"][:, 3]),
        color="#f39c12",
        ls="--",
        lw=1.8,
        label="Analytical RK4 $\\phi(t)$",
    )
    ax.set_title(
        f"C. MuJoCo vs. Lagrangian ODE\n(Pos RMSE: {verif['ode_match_pos_rmse_m']:.1e} m)"
    )
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Payload Swing Angle $\\phi$ [deg]")
    ax.legend(fontsize=8)

    fig.suptitle(
        "Physics Verification: Planar Quadrotor Slung-Load Simulator",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_trajectory_figure(
    showcase_runs: Dict[str, Dict], params: QuadSlungParams, out_path: Path
) -> None:
    """Figure 2: Head-to-head tracking, swing damping, rotor thrust, and EKF error."""
    colors = {"LQR+EKF": "#d63031", "NMPC+EKF": "#0984e3", "PPO+EKF": "#00b894"}
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=160)

    first_run = next(iter(showcase_runs.values()))
    t = first_run["times"]
    ref = first_run["ref_hist"]
    wind = first_run["wind_hist"]
    wind_idx = np.where(np.abs(wind) > 1e-6)[0]
    w_t0, w_t1 = (t[wind_idx[0]], t[wind_idx[-1]]) if len(wind_idx) else (None, None)

    def _shade_wind(ax):
        if w_t0 is not None:
            ax.axvspan(w_t0, w_t1, color="#fdcb6e", alpha=0.28, label="Wind Gust")

    # (0, 0): Horizontal Position x(t)
    ax = axes[0, 0]
    _shade_wind(ax)
    ax.plot(t, ref[:, 0], "k--", lw=1.4, label="Target $x_{ref}$")
    for name, run in showcase_runs.items():
        ax.plot(t, run["true_hist"][:, 0], lw=2.0, color=colors.get(name, "#333"), label=name)
    ax.set_title("Horizontal Tracking $x(t)$")
    ax.set_ylabel("Position $x$ [m]")
    ax.legend(fontsize=8)

    # (0, 1): Payload Swing Angle phi(t)
    ax = axes[0, 1]
    _shade_wind(ax)
    ax.axhline(0.0, color="k", ls=":", lw=1.0)
    for name, run in showcase_runs.items():
        swing_deg = np.degrees(run["true_hist"][:, 3])
        pk = run["metrics"]["max_swing_deg"]
        ax.plot(
            t,
            swing_deg,
            lw=2.0,
            color=colors.get(name, "#333"),
            label=f"{name} (peak {pk:.1f}°)",
        )
    ax.set_title("Payload Swing Angle $\\phi(t)$")
    ax.set_ylabel("Swing Angle $\\phi$ [deg]")
    ax.legend(fontsize=8)

    # (1, 0): Rotor Thrust Saturation Check
    ax = axes[1, 0]
    _shade_wind(ax)
    ax.axhline(params.f_max, color="#636e72", ls="--", lw=1.2, label=f"Thrust Limit ({params.f_max:.0f} N)")
    ax.axhline(params.f_min, color="#636e72", ls="--", lw=1.2)
    t_u = t[:-1]
    for name, run in showcase_runs.items():
        c = colors.get(name, "#333")
        ax.plot(t_u, run["u_hist"][:, 0], lw=1.7, color=c, label=f"{name} $F_1$")
        ax.plot(t_u, run["u_hist"][:, 1], lw=1.2, ls=":", color=c, alpha=0.8)
    ax.set_title("Rotor Thrust Commands ($F_1$ solid, $F_2$ dotted)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Rotor Thrust [N]")
    ax.legend(fontsize=8)

    # (1, 1): EKF Estimation Fidelity on Unmeasured Swing Velocity
    ax = axes[1, 1]
    _shade_wind(ax)
    ref_name = "NMPC+EKF" if "NMPC+EKF" in showcase_runs else next(iter(showcase_runs))
    ref_run = showcase_runs[ref_name]
    ax.plot(
        t,
        np.degrees(ref_run["true_hist"][:, 7]),
        color="#2d3436",
        lw=2.0,
        label=f"True $\\dot{{\\phi}}$ ({ref_name})",
    )
    ax.plot(
        t,
        np.degrees(ref_run["est_hist"][:, 7]),
        color="#00b894",
        ls="--",
        lw=1.7,
        label="EKF Estimated $\\hat{\\dot{\\phi}}$ (unmeasured)",
    )
    ax.set_title("EKF Reconstruction of Unmeasured Swing Rate $\\dot{\\phi}$")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Swing Velocity $\\dot{\\phi}$ [deg/s]")
    ax.legend(fontsize=8)

    fig.suptitle(
        "Aggressive Waypoint Step + Wind Gust Showcase (MuJoCo + Noisy Sensors)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_montecarlo_figure(mc_summary: Dict[str, Dict], out_path: Path) -> None:
    """Figure 3: Monte Carlo summary bar plots with +/-1 std error bars."""
    names = list(mc_summary.keys())
    colors = ["#d63031", "#0984e3", "#00b894"][: len(names)]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2), dpi=160)

    specs = [
        ("Survival Rate [%]", "survival_rate_pct", None),
        ("Position RMSE [m]", "pos_rmse_m_mean", "pos_rmse_m_std"),
        ("Peak Swing Angle [deg]", "max_swing_deg_mean", "max_swing_deg_std"),
        ("Mean Solve Latency [ms]", "latency_ms_mean", "latency_ms_std"),
    ]

    for ax, (title, mean_key, std_key) in zip(axes, specs):
        means = [mc_summary[n][mean_key] for n in names]
        stds = [mc_summary[n][std_key] for n in names] if std_key else None
        bars = ax.bar(
            names,
            means,
            yerr=stds,
            capsize=5,
            color=colors,
            alpha=0.88,
            edgecolor="#2d3436",
        )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", rotation=12)
        for bar, val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + (0.04 * max(means) if max(means) > 0 else 0.05),
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    n_trials = mc_summary[names[0]]["n_trials"]
    fig.suptitle(
        f"Monte Carlo Perturbation Benchmark ({n_trials} Paired Trials: +/-25% Mass, Wind Gusts, Noisy EKF)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_side_by_side_gif(
    showcase_runs: Dict[str, Dict], params: QuadSlungParams, out_path: Path
) -> None:
    """
    Render a crisp, driver-independent side-by-side animated GIF comparing the
    controllers directly from MuJoCo state trajectories.
    """
    print("  -> Rendering side-by-side animated GIF...")
    names = list(showcase_runs.keys())
    n_panels = len(names)
    t_arr = showcase_runs[names[0]]["times"]
    n_frames = len(t_arr) - 1

    fig, axes = plt.subplots(1, n_panels, figsize=(5.4 * n_panels, 4.6), dpi=100)
    if n_panels == 1:
        axes = [axes]
    canvas = FigureCanvasAgg(fig)
    frames: List[Image.Image] = []

    # Render every 2nd control step (~12.5 fps at 2x speed or 25 fps real-time)
    step_stride = 2
    for k in range(0, n_frames, step_stride):
        t_now = t_arr[k]
        for ax, name in zip(axes, names):
            ax.clear()
            run = showcase_runs[name]
            s = run["true_hist"][k]
            ref = run["ref_hist"][k]
            u = run["u_hist"][min(k, len(run["u_hist"]) - 1)]
            wf = run["wind_hist"][min(k, len(run["wind_hist"]) - 1)]

            x, z, th, phi = s[0], s[1], s[2], s[3]
            # Quadrotor arm endpoints
            dx_arm = params.d * math.cos(th)
            dz_arm = -params.d * math.sin(th)
            x_l, z_l = x - dx_arm, z - dz_arm
            x_r, z_r = x + dx_arm, z + dz_arm

            # Payload position
            xp = x + params.L * math.sin(phi)
            zp = z - params.L * math.cos(phi)

            # History trail of payload
            hist_s = run["true_hist"][max(0, k - 35) : k + 1]
            xp_tr = hist_s[:, 0] + params.L * np.sin(hist_s[:, 3])
            zp_tr = hist_s[:, 1] - params.L * np.cos(hist_s[:, 3])
            ax.plot(xp_tr, zp_tr, color="#f39c12", alpha=0.45, lw=1.6)

            # Target crosshair
            ax.plot(ref[0], ref[1], "g+", markersize=12, markeredgewidth=2.0)
            ax.add_patch(
                plt.Circle((ref[0], ref[1]), 0.14, color="#00b894", fill=False, ls="--", lw=1.2)
            )

            # Cable & payload
            ax.plot([x, xp], [z, zp], color="#2d3436", lw=2.0)
            ax.add_patch(plt.Circle((xp, zp), 0.08, color="#e67e22", zorder=5))

            # Quadrotor body & thrust vectors
            ax.plot([x_l, x_r], [z_l, z_r], color="#0984e3", lw=4.5, solid_capstyle="round", zorder=6)
            ax.plot(x, z, "o", color="#192a56", markersize=6, zorder=7)
            for (rx, rz, fi) in [(x_l, z_l, u[0]), (x_r, z_r, u[1])]:
                scale = 0.032 * fi
                ax.arrow(
                    rx,
                    rz,
                    scale * math.sin(th),
                    scale * math.cos(th),
                    head_width=0.05,
                    head_length=0.06,
                    fc="#d63031",
                    ec="#d63031",
                    zorder=4,
                )

            # Wind gust visual indicator
            if abs(wf) > 1e-3:
                ax.annotate(
                    f"WIND GUST ({wf:+.1f} N)",
                    xy=(xp, zp),
                    xytext=(xp - 0.9 * np.sign(wf), zp + 0.25),
                    color="#d63031",
                    fontweight="bold",
                    fontsize=8.5,
                    arrowprops=dict(arrowstyle="->", color="#d63031", lw=2.0),
                )

            ax.set_xlim(-0.8, 3.8)
            ax.set_ylim(-0.2, 3.3)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.25)
            ax.set_title(
                f"{name} | t={t_now:.2f}s\n"
                f"Swing: {math.degrees(phi):+5.1f}° | Pitch: {math.degrees(th):+5.1f}°",
                fontsize=9.5,
                fontweight="bold",
            )
            ax.set_xlabel("x [m]")
            if ax is axes[0]:
                ax.set_ylabel("z [m]")

        fig.tight_layout()
        canvas.draw()
        rgba = np.asarray(canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba).convert("RGB"))

    plt.close(fig)
    if frames:
        frames[0].save(
            out_path,
            save_all=True,
            append_images=frames[1:],
            duration=int(round(1000 * 0.04 * step_stride)),
            loop=0,
        )


def launch_live_3d_viewer(params: QuadSlungParams, ctrl_dt: float = 0.04) -> None:
    """Optional interactive 3D MuJoCo viewer showing NMPC flying live."""
    try:
        import mujoco.viewer
    except Exception as exc:
        print(f"[WARN] Could not import mujoco.viewer: {exc}")
        return

    print("\n[Live 3D Viewer] Launching interactive MuJoCo viewer (NMPC+EKF)...")
    print("  Close the MuJoCo window when finished.")
    plant = MuJoCoPlant(params, sim_dt=0.002)
    nmpc = NonlinearMPCController(params, dt=ctrl_dt)
    x_init = np.array([0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    x_goal = np.array([2.5, 2.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    plant.reset(x_init)
    plant.set_target_marker(x_goal[0], x_goal[1])
    n_sub = int(round(ctrl_dt / 0.002))

    with mujoco.viewer.launch_passive(plant.model, plant.data) as viewer:
        t_sim = 0.0
        while viewer.is_running() and t_sim < 12.0:
            t_wall = time.perf_counter()
            x_ref = x_goal if t_sim >= 0.4 else x_init
            if t_sim >= 6.5:
                x_ref = x_init
                plant.set_target_marker(x_init[0], x_init[1])
            state = plant.get_state()
            u_cmd, _ = nmpc.compute(state, x_ref)
            wf = 2.8 if (3.2 <= t_sim <= 3.6) else 0.0
            plant.step(u_cmd, n_substeps=n_sub, wind_force_x=wf)
            viewer.sync()
            t_sim += ctrl_dt
            sleep_t = ctrl_dt - (time.perf_counter() - t_wall)
            if sleep_t > 0:
                time.sleep(sleep_t)


# =============================================================================
# 10. MAIN ENTRYPOINT
# =============================================================================
def print_hardware_status() -> None:
    """Print real software & GPU detection status without assuming anything."""
    print("=" * 72)
    print("  UNDERACTUATED QUADROTOR SLUNG-LOAD CONTROL BENCHMARK")
    print("=" * 72)
    print(f"  Python  : {sys.version.split()[0]}")
    print(f"  MuJoCo  : {mujoco.__version__}")
    print(f"  CasADi  : {ca.__version__}")
    try:
        import torch

        if torch.cuda.is_available():
            print(f"  PyTorch : {torch.__version__} | CUDA GPU: {torch.cuda.get_device_name(0)}")
        else:
            print(f"  PyTorch : {torch.__version__} | CUDA: Not active (CPU mode)")
    except ImportError:
        print("  PyTorch : Not installed yet (only needed if running --train-rl)")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Underactuated Quadrotor Slung-Load Control Benchmark"
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=20,
        help="Number of paired Monte Carlo trials (default: 20 for quick run; use 100-500 for final report).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results",
        help="Directory to save plots, GIF, and JSON metrics (default: results).",
    )
    parser.add_argument(
        "--skip-gif",
        action="store_true",
        help="Skip GIF generation to finish slightly faster.",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Launch the live 3D MuJoCo viewer window after benchmarking.",
    )
    parser.add_argument(
        "--train-rl",
        action="store_true",
        help="Also train a domain-randomized PPO policy on your RTX 5060 GPU and include it in the benchmark.",
    )
    parser.add_argument(
        "--rl-steps",
        type=int,
        default=250_000,
        help="PPO training timesteps when --train-rl is enabled (default: 250000).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print_hardware_status()

    params = QuadSlungParams()
    ctrl_dt = 0.04  # 25 Hz control loop

    # 1. Physics Verification
    verif = run_physics_verification(params)

    # 2. Initialize Controllers
    print("\n[Stage 2/4] Building LQR, EKF, and CasADi Nonlinear MPC controllers...")
    controllers: Dict[str, object] = {
        "LQR+EKF": LQRController(params, dt=ctrl_dt),
        "NMPC+EKF": NonlinearMPCController(params, dt=ctrl_dt, horizon=25),
    }

    if args.train_rl:
        ppo_ctrl = train_and_wrap_gpu_ppo(
            params, out_dir=out_dir, total_timesteps=args.rl_steps, ctrl_dt=ctrl_dt
        )
        if ppo_ctrl is not None:
            controllers["PPO+EKF"] = ppo_ctrl

    # Run deterministic showcase episode (aggressive 2.5m jump + 2.8N wind gust)
    print("  -> Running head-to-head aggressive waypoint + wind gust showcase...")
    x_init = np.array([0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    x_goal = np.array([2.5, 2.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    showcase_runs = {}
    for name, ctrl in controllers.items():
        showcase_runs[name] = run_closed_loop_episode(
            controller=ctrl,
            nominal_params=params,
            true_params=params,
            x_init=x_init,
            x_target=x_goal,
            seed=777,
            duration_s=7.0,
            ctrl_dt=ctrl_dt,
            wind_window=(3.2, 3.6),
            wind_force_n=2.8,
            use_ekf=True,
        )

    # 3. Monte Carlo Perturbation Suite
    mc_summary = run_monte_carlo_suite(
        controllers, nominal_params=params, n_trials=args.trials, ctrl_dt=ctrl_dt
    )

    # 4. Save Real Plots, GIF, and JSON Report
    print(f"\n[Stage 4/4] Saving publication figures and verified metrics to '{out_dir}/'...")
    save_verification_figure(verif, out_dir / "fig1_physics_verification.png")
    save_trajectory_figure(showcase_runs, params, out_dir / "fig2_trajectory_comparison.png")
    save_montecarlo_figure(mc_summary, out_dir / "fig3_montecarlo_summary.png")
    if not args.skip_gif:
        save_side_by_side_gif(showcase_runs, params, out_dir / "quad_slung_demo.gif")

    # Export strictly verified numbers (no raw trajectory arrays in JSON)
    export_payload = {
        "params": asdict(params),
        "physics_verification": {
            "energy_max_rel_drift_dt_0_005": verif["energy_results"][0.005]["max_rel_drift"],
            "energy_max_rel_drift_dt_0_002": verif["energy_results"][0.002]["max_rel_drift"],
            "energy_max_rel_drift_dt_0_001": verif["energy_results"][0.001]["max_rel_drift"],
            "coupled_omega_exact_rad_s": verif["omega_exact_rad_s"],
            "coupled_omega_mujoco_rad_s": verif["omega_meas_rad_s"],
            "coupled_omega_error_pct": verif["omega_error_pct"],
            "ode_vs_mujoco_pos_rmse_m": verif["ode_match_pos_rmse_m"],
            "ode_vs_mujoco_ang_rmse_rad": verif["ode_match_ang_rmse_rad"],
        },
        "showcase_metrics": {k: v["metrics"] for k, v in showcase_runs.items()},
        "monte_carlo_summary": {
            name: {k: v for k, v in stats.items() if k != "raw_trials"}
            for name, stats in mc_summary.items()
        },
    }
    json_path = out_dir / "metrics_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(export_payload, f, indent=2)

    # Print clean summary table directly to terminal
    print("\n" + "=" * 72)
    print("  VERIFIED BENCHMARK RESULTS (MEASURED ON YOUR MACHINE)")
    print("=" * 72)
    print(
        f"{'Controller':<12} | {'Survival':>8} | {'Pos RMSE (m)':>13} | "
        f"{'Max Swing':>10} | {'Latency (ms)':>12}"
    )
    print("-" * 72)
    for name, st in mc_summary.items():
        print(
            f"{name:<12} | {st['survival_rate_pct']:>7.1f}% | "
            f"{st['pos_rmse_m_mean']:>6.3f} +/- {st['pos_rmse_m_std']:<4.3f} | "
            f"{st['max_swing_deg_mean']:>5.1f} deg | "
            f"{st['latency_ms_mean']:>6.2f} (p95 {st['latency_p95_ms_mean']:.1f})"
        )
    print("=" * 72)
    print(f"All figures, GIF, and JSON saved to: {out_dir.resolve()}")

    if args.viewer:
        launch_live_3d_viewer(params, ctrl_dt=ctrl_dt)


if __name__ == "__main__":
    main()