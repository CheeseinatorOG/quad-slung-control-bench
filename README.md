# Underactuated Quadrotor Slung-Load Control Benchmark

A reproducible, physics-verified benchmark comparing **Linearized LQR**, **Constrained Nonlinear MPC (`CasADi` + IPOPT)**, and **Domain-Randomized PPO Reinforcement Learning (`PyTorch` CUDA)**—all paired with an **Extended Kalman Filter (EKF)**—for an underactuated planar quadrotor carrying a suspended payload in **MuJoCo**.

![Side-by-Side Controller Comparison](results/quad_slung_demo.gif)

---

## 1. System Dynamics & Problem Formulation

A 2D planar quadrotor of mass $m_q = 1.20\,\text{kg}$ and pitch inertia $I_y = 0.015\,\text{kg}\cdot\text{m}^2$ transports a suspended payload of nominal mass $m_p = 0.40\,\text{kg}$ on a rigid massless cable of length $L = 0.80\,\text{m}$ attached at the quadrotor center of mass (half-arm length $d = 0.22\,\text{m}$).

* **Generalized Coordinates ($4\text{ DOF}$):** $\mathbf{q} = [x, z, \theta, \phi]^T$, where $(x, z)$ is the quadrotor position, $\theta$ is the quadrotor pitch angle, and $\phi$ is the world-frame payload swing angle from downward vertical.
* **State Vector ($8\text{ States}$):**
  $$\mathbf{x} = [x,\; z,\; \theta,\; \phi,\; \dot{x},\; \dot{z},\; \dot{\theta},\; \dot{\phi}]^T$$
* **Underactuated Control Inputs ($2\text{ Actuators}$):** Left and right rotor thrusts $\mathbf{u} = [F_1, F_2]^T$ subject to physical saturation $0 \le F_i \le 18.0\,\text{N}$, producing net thrust $T = F_1 + F_2$ and pitching torque $\tau = d(F_1 - F_2)$.
* **Partial State Observability:** Controllers operate at $25\,\text{Hz}$ ($\Delta t = 0.04\,\text{s}$) using a discrete **Extended Kalman Filter (EKF)** that reconstructs the full $8\text{D}$ state—including unmeasured velocities $(\dot{x}, \dot{z}, \dot{\phi})$—from $5\text{D}$ noisy sensor measurements $\mathbf{y} = [x, z, \theta, \phi, \dot{\theta}]^T$.

---

## 2. Simulator Physics Verification

Before evaluating any feedback controller, the MuJoCo rigid-body plant was validated against closed-form analytical Euler-Lagrange equations of motion:

| Verification Check | Analytical / Reference Value | Measured MuJoCo Value | Relative Error / Drift |
| :--- | :---: | :---: | :---: |
| **Energy Conservation** ($\Delta t = 0.005\,\text{s}$, $20^\circ$ free swing) | $0$ drift | — | $5.41 \times 10^{-8}$ max rel. drift |
| **Energy Conservation** ($\Delta t = 0.002\,\text{s}$, $20^\circ$ free swing) | $0$ drift | — | $5.21 \times 10^{-8}$ max rel. drift |
| **Energy Conservation** ($\Delta t = 0.001\,\text{s}$, $20^\circ$ free swing) | $0$ drift | — | $5.21 \times 10^{-8}$ max rel. drift |
| **Coupled Swing Frequency** $\omega_n = \sqrt{\frac{g}{L}\left(1 + \frac{m_p}{m_q}\right)}$ | $4.0435\,\text{rad/s}$ | $4.0432\,\text{rad/s}$ | $0.0077\%$ |
| **Dynamic Chirp Trajectory Match** ($3\,\text{s}$ RK4 vs. MuJoCo) | — | Pos RMSE: $9.00 \times 10^{-9}\,\text{m}$ | Angle RMSE: $4.50 \times 10^{-8}\,\text{rad}$ |

![Physics Verification](results/fig1_physics_verification.png)

---

## 3. Controllers Benchmarked

All three controllers use identical state/control cost weights ($Q = \text{diag}(18, 26, 2.5, 24, 4.5, 5.5, 0.4, 3.5)$, $R = \text{diag}(0.04, 0.04)$) and receive identical EKF state estimates:

1. **Discrete LQR + EKF:** Infinite-horizon discrete-time LQR linearized around hover with rotor thrust clamping.
2. **Constrained Nonlinear MPC + EKF (`CasADi` + IPOPT):** Multiple-shooting nonlinear optimal controller ($N = 25$ horizon, $1.0\,\text{s}$ lookahead) enforcing hard rotor thrust limits $F_i \in [0, 18]\,\text{N}$, soft pitch bounds ($|\theta| \le 40^\circ$), and the discrete Riccati terminal cost $P$.
3. **Domain-Randomized PPO + EKF (`PyTorch` CUDA + `Stable-Baselines3`):** Two-layer MLP policy ($[128, 128]$) trained for $250{,}000$ timesteps across randomized payload masses ($m_p \in [0.75, 1.25]\,m_{p,0}$), cable lengths ($L \in [0.92, 1.08]\,L_0$), initial attitudes, and horizontal wind impulses.

![Trajectory Comparison](results/fig2_trajectory_comparison.png)

---

## 4. 100-Trial Paired Monte Carlo Stress Test

Each controller was evaluated across **$100$ identical perturbed trials** featuring randomized payload mass mismatch ($\pm 25\%$), cable length variation ($\pm 8\%$), aggressive step waypoints ($x_{\text{goal}} \in [1.6, 3.2]\,\text{m}$, $z_{\text{goal}} \in [1.2, 2.3]\,\text{m}$), horizontal wind gusts ($|F_{\text{wind}}| \in [1.8, 3.6]\,\text{N}$), and noisy EKF state estimation:

| Controller | Survival Rate | Position RMSE [m] | Peak Swing Angle [deg] | Control Effort [$\text{N}^2\cdot\text{s}$] | Mean Latency [ms] | P95 Latency [ms] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LQR + EKF** | $100.0\%$ | $0.824 \pm 0.133$ | $37.8^\circ \pm 9.1^\circ$ | $858.3 \pm 56.2$ | $0.0044 \pm 0.0003$ | $0.0053$ |
| **NMPC + EKF** | $100.0\%$ | **$0.795 \pm 0.125$** | **$36.0^\circ \pm 7.6^\circ$** | $881.1 \pm 54.9$ | $17.37 \pm 0.34$ | $20.88$ |
| **PPO + EKF (GPU)** | $100.0\%$ | $0.853 \pm 0.138$ | $36.9^\circ \pm 9.7^\circ$ | $863.0 \pm 55.5$ | **$0.79 \pm 0.33$** | **$1.12$** |

### Key Takeaways
* **Best Trajectory & Swing Attenuation (`NMPC + EKF`):** Enforcing nonlinear coupled dynamics and explicit thrust bounds reduces position tracking RMSE by $3.6\%$ ($0.795\,\text{m}$ vs. $0.824\,\text{m}$) and cuts peak payload swing standard deviation by $17.0\%$ ($7.57^\circ$ vs. $9.12^\circ$) relative to linearized LQR.
* **Real-Time Embedded Speed (`PPO + EKF`):** The domain-randomized neural policy achieves $100.0\%$ survival and lower mean peak swing than LQR ($36.9^\circ$ vs. $37.8^\circ$) while running **$21.9\times$ faster** per step than nonlinear optimization ($0.79\,\text{ms}$ vs. $17.37\,\text{ms}$), easily fitting inside a $40\,\text{ms}$ ($25\,\text{Hz}$) real-time control budget.

![Monte Carlo Summary](results/fig3_montecarlo_summary.png)

---

## 5. Quickstart & Reproduction

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install mujoco casadi numpy scipy matplotlib pillow gymnasium stable-baselines3

# 2. Run the full physics verification + 100-trial Monte Carlo + GPU RL benchmark
.\.venv\Scripts\python.exe quad_slung_benchmark.py --trials 100 --train-rl

# 3. Optional: Launch interactive 3D MuJoCo viewer
.\.venv\Scripts\python.exe quad_slung_benchmark.py --viewer
```

All outputs (`fig1_physics_verification.png`, `fig2_trajectory_comparison.png`, `fig3_montecarlo_summary.png`, `quad_slung_demo.gif`, and `metrics_summary.json`) are saved automatically to `results/`.