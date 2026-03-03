"""
MANC-inspired CPG for 6DOF Panthora Arm
========================================

Central Pattern Generator based on the MANC (Male Adult Nerve Cord) core CPG
circuit motif from the Drosophila connectome.

Circuit architecture (3 interneurons + descending command):

    DN (Descending Neuron) ──→ E1 (Excitatory)
                                 │          ↑ (weak)
                                 │ (strong) │
                                 ↓          │
                                E2 (Excitatory)
                                 │
                                 ↓
                                I1 (Inhibitory) ──⊣ E1, E2

Oscillation mechanism:
    1. DN provides tonic drive → E1 fires
    2. E1 strongly excites E2 → E2 fires (with phase lag)
    3. Both E1 and E2 excite I1 → I1 builds up slowly (large τ)
    4. I1 inhibits E1 and E2 → activity drops
    5. Meanwhile, spike-frequency adaptation in E1/E2 builds up (slow τ_a)
    6. I1 decays → adaptation decays → E1 recovers → cycle repeats

Motor readout (sparse, like MANC motor neuron projections):
    E1 → Joints 1, 2, 3   (proximal)
    E2 → Joints 3, 4, 5, 6 (distal, overlap at Joint 3)
    I1 → interneuron only   (no motor output)

MANC connectivity matrix (synapse counts for reference):
              pre:  DN    E1    E2    I1
    post DN:  [  0,    0,    0,    0 ]
    post E1:  [187,    0,   19, -531 ]
    post E2:  [  0,  539,    0, -172 ]
    post I1:  [  0,   17,   71,    0 ]

Usage:
    python cpg_arm.py
"""

import torch
import torch.nn as nn
import numpy as np
import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt
from collections import deque
import time
from pathlib import Path


class MANC_CPG(nn.Module):
    """
    MANC-inspired CPG: 3-neuron CTRNN with spike-frequency adaptation.

    Two independent control signals (like real insect locomotion):

        DN (Descending Neuron) → amplitude & on/off
            Gates recurrent connections: dn · (W_rec @ r)
            When dn=0, circuit is silent. When dn=1, full oscillation.

        5-HT (Serotonin) → oscillation frequency
            Modulates ion channel kinetics (time constants):
            τ_x_eff = τ_x / (0.3 + 0.7·sht)   — membrane speed
            τ_a_eff = τ_a / (0.2 + 2.5·sht)    — adaptation clock speed
            sht=0.3 → ~0.6 Hz (slow), sht=1.0 → ~1.4 Hz (fast)

    Neuron dynamics:
        τ_x_eff · dx[i]/dt = -x[i] + dn·(Σ_j W_rec[i,j]·r[j]) + W_in[i]·dn + bias[i] - a[i]
        τ_a_eff · da[i]/dt = -a[i] + g_adapt[i]·r[i]
        r[i] = tanh(x[i])

    Motor readout:
        joint_offsets = W_out @ r
    """

    def __init__(self, n_joints=6, dt=0.01):
        super().__init__()
        self.n_neurons = 3  # E1=0, E2=1, I1=2
        self.n_joints = n_joints
        self.dt = dt

        # --- Membrane time constants ---
        # E1 fast, E2 medium, I1 slow (creates phase cascade)
        self.tau_x = nn.Parameter(
            torch.tensor([0.18, 0.24, 0.35]), requires_grad=False
        )

        # --- Adaptation time constants ---
        # Slow adaptation on E1/E2 ensures oscillation.
        # I1 has no adaptation (pure interneuron).
        self.tau_a = nn.Parameter(
            torch.tensor([0.80, 1.00, 1e6]), requires_grad=False
        )

        # --- Adaptation gain ---
        self.g_adapt = nn.Parameter(
            torch.tensor([1.8, 1.5, 0.0]), requires_grad=False
        )

        # --- Recurrent weights (MANC topology, scaled for ~1.3 Hz oscillation) ---
        # Base connectivity from MANC synapse counts, scaled by 1.8 for
        # sufficient loop gain with larger time constants.
        #
        #              from:  E1      E2      I1
        W_rec = torch.tensor(
            [
                [0.00, 0.54, -6.30],  # → E1: weak E2 feedback, strong I1 inhibition
                [6.30, 0.00, -2.16],  # → E2: strong E1 drive, moderate I1 inhibition
                [0.36, 1.80, 0.00],   # → I1: both excite (E2 dominates)
            ]
        )
        self.W_rec = nn.Parameter(W_rec, requires_grad=False)

        # --- DN input: descending neuron drives E1 only ---
        self.W_in = nn.Parameter(
            torch.tensor([2.25, 0.0, 0.0]), requires_grad=False
        )

        # --- Bias (breaks symmetry, keeps I1 below threshold at rest) ---
        self.bias = nn.Parameter(
            torch.tensor([0.0, -0.2, -0.3]), requires_grad=False
        )

        # --- Motor readout: sparse projection to joints ---
        # Each CPG neuron projects to SOME joints, not all.
        # I1 is a pure interneuron — no motor output.
        # Joint 6 gets an inverted E2 projection (wrist rolls opposite).
        #
        #                        E1     E2     I1
        W_out = torch.tensor(
            [
                [+0.25, 0.00, 0.0],  # Joint 1 ← E1  (base rotation)
                [+0.35, 0.00, 0.0],  # Joint 2 ← E1  (shoulder)
                [+0.25, +0.15, 0.0],  # Joint 3 ← E1 + E2  (elbow, overlap)
                [0.00, +0.35, 0.0],  # Joint 4 ← E2  (wrist pitch)
                [0.00, +0.25, 0.0],  # Joint 5 ← E2  (wrist yaw)
                [0.00, -0.20, 0.0],  # Joint 6 ← -E2 (wrist roll, inverted)
            ]
        )
        self.W_out = nn.Parameter(W_out, requires_grad=False)

        # --- Internal state ---
        self.x = torch.zeros(3)  # membrane potentials
        self.a = torch.zeros(3)  # adaptation currents

    def reset(self, noise=0.01):
        """Reset state with small noise to break symmetry."""
        self.x = torch.randn(3) * noise
        self.a = torch.zeros(3)

    @torch.no_grad()
    def step(self, dn_input: float = 1.0, serotonin: float = 0.5):
        """
        One Euler integration step.

        Args:
            dn_input:  Descending neuron drive in [0, 1].
                       Controls amplitude & on/off (gates recurrent connections).
            serotonin: Serotonin (5-HT) level in [0, 1].
                       Controls frequency (modulates channel kinetics / time constants).
                       0.3 → ~0.6 Hz, 0.5 → ~1.0 Hz, 1.0 → ~1.4 Hz

        Returns:
            joint_offsets: (n_joints,) joint angle offsets in radians
            firing_rates:  (3,) neuron firing rates [E1, E2, I1]
        """
        r = torch.tanh(self.x)

        # Serotonin modulates time constants (ion channel kinetics):
        # Higher 5-HT → faster channels → higher oscillation frequency
        tau_x_eff = self.tau_x / (0.3 + 0.7 * serotonin)   # membrane speed
        tau_a_eff = self.tau_a / (0.2 + 2.5 * serotonin)    # adaptation clock

        # DN gates recurrent connections (amplitude & on/off):
        # When dn=0, synapses are severed → quiescence
        dxdt = (
            -self.x
            + dn_input * (self.W_rec @ r)
            + self.W_in * dn_input
            + self.bias
            - self.a
        ) / tau_x_eff

        # Adaptation dynamics (speed set by serotonin, not DN)
        dadt = (-self.a + self.g_adapt * r) / tau_a_eff

        # Euler integration
        self.x = self.x + self.dt * dxdt
        self.a = self.a + self.dt * dadt

        # Readout
        r_new = torch.tanh(self.x)
        joint_offsets = self.W_out @ r_new

        return joint_offsets.numpy(), r_new.numpy()


def setup_live_plot(window_sec=8.0, dt=0.01):
    """Create matplotlib figure for real-time CPG visualization."""
    plt.ion()
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    fig.suptitle("MANC CPG — Live Neural Activity", fontsize=13, fontweight="bold")

    maxlen = int(window_sec / dt)

    # Buffers
    bufs = {
        "t": deque(maxlen=maxlen),
        "E1": deque(maxlen=maxlen),
        "E2": deque(maxlen=maxlen),
        "I1": deque(maxlen=maxlen),
    }
    for j in range(6):
        bufs[f"J{j+1}"] = deque(maxlen=maxlen)
    bufs["dn"] = deque(maxlen=maxlen)
    bufs["5ht"] = deque(maxlen=maxlen)

    # --- Ax0: Firing rates ---
    ax0 = axes[0]
    ax0.set_ylabel("Firing rate r(t)")
    ax0.set_ylim(-1.15, 1.15)
    ax0.axhline(0, color="gray", lw=0.5, ls="--")
    lines_r = {
        "E1": ax0.plot([], [], color="#d94f3a", lw=2, label="E1 (excitatory)")[0],
        "E2": ax0.plot([], [], color="#e8836a", lw=2, label="E2 (excitatory)")[0],
        "I1": ax0.plot([], [], color="#2b6d8a", lw=2, label="I1 (inhibitory)")[0],
    }
    ax0.legend(loc="upper right", fontsize=9, ncol=3)

    # --- Ax1: Potent-space output (joint offsets) ---
    ax1 = axes[1]
    ax1.set_ylabel("Joint offset (rad)")
    ax1.set_ylim(-0.5, 0.5)
    ax1.axhline(0, color="gray", lw=0.5, ls="--")
    joint_colors = ["#d94f3a", "#e8836a", "#b07040", "#2b8a6d", "#2b6d8a", "#6a5acd"]
    joint_labels = ["J1 base", "J2 shldr", "J3 elbow", "J4 wrist", "J5 wrist", "J6 roll"]
    lines_j = {}
    for j in range(6):
        lines_j[f"J{j+1}"] = ax1.plot(
            [], [], color=joint_colors[j], lw=1.5, label=joint_labels[j]
        )[0]
    ax1.legend(loc="upper right", fontsize=8, ncol=3)

    # --- Ax2: DN command + Serotonin ---
    ax2 = axes[2]
    ax2.set_ylabel("Control signals")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylim(-0.1, 1.15)
    lines_dn = ax2.plot([], [], color="#3a9e6e", lw=2, label="DN (amplitude)")[0]
    lines_5ht = ax2.plot([], [], color="#c46dd4", lw=2, label="5-HT (frequency)")[0]
    ax2.legend(loc="upper right", fontsize=9, ncol=2)

    fig.tight_layout()
    fig.canvas.draw()  # full render once for blit background
    fig.canvas.flush_events()

    # Cache background for blitting (fast partial redraws)
    backgrounds = [fig.canvas.copy_from_bbox(ax.bbox) for ax in fig.axes]

    return fig, axes, bufs, lines_r, lines_j, lines_dn, lines_5ht, backgrounds


def update_live_plot(fig, bufs, lines_r, lines_j, lines_dn, lines_5ht,
                     backgrounds, t, rates, offsets, dn, sht):
    """Push new data and blit-refresh plot (fast)."""
    bufs["t"].append(t)
    bufs["E1"].append(rates[0])
    bufs["E2"].append(rates[1])
    bufs["I1"].append(rates[2])
    bufs["dn"].append(dn)
    bufs["5ht"].append(sht)
    for j in range(6):
        bufs[f"J{j+1}"].append(offsets[j])

    t_arr = np.array(bufs["t"])

    for key, line in lines_r.items():
        line.set_data(t_arr, np.array(bufs[key]))
    for key, line in lines_j.items():
        line.set_data(t_arr, np.array(bufs[key]))
    lines_dn.set_data(t_arr, np.array(bufs["dn"]))
    lines_5ht.set_data(t_arr, np.array(bufs["5ht"]))

    # Scroll x-axis and redraw backgrounds every ~1s, blit lines every frame
    if len(t_arr) > 1:
        xmin, xmax = t_arr[0], t_arr[-1]
        need_full = abs(xmax - (fig.axes[0].get_xlim()[1])) > 1.0  # every ~1s
        for ax in fig.axes:
            ax.set_xlim(xmin, xmax)
        if need_full:
            fig.canvas.draw()
            for i, ax in enumerate(fig.axes):
                backgrounds[i] = fig.canvas.copy_from_bbox(ax.bbox)

    # Blit: restore background then draw only the line artists
    for i, ax in enumerate(fig.axes):
        fig.canvas.restore_region(backgrounds[i])
    for line in lines_r.values():
        line.axes.draw_artist(line)
    for line in lines_j.values():
        line.axes.draw_artist(line)
    lines_dn.axes.draw_artist(lines_dn)
    lines_5ht.axes.draw_artist(lines_5ht)
    for ax in fig.axes:
        fig.canvas.blit(ax.bbox)
    fig.canvas.flush_events()


def main():
    # --- Load MuJoCo model ---
    xml_path = Path(__file__).parent.parent / "xmls" / "panthora_noball.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    # Home pose from keyframe
    home_qpos = np.array([0.0, 0.314, 0.37, 0.0, 0.0, 0.0])
    data.qpos[:6] = home_qpos
    mujoco.mj_forward(model, data)

    # --- Timing ---
    ctrl_dt = 0.01  # 100 Hz CPG update
    sim_dt = model.opt.timestep  # 3 ms
    n_substeps = max(1, int(round(ctrl_dt / sim_dt)))

    # --- Create CPG ---
    cpg = MANC_CPG(n_joints=6, dt=ctrl_dt)
    cpg.reset(noise=0.01)

    # --- DN drive profile (repeating trapezoid) ---
    # ramp_up → hold_on → ramp_down → hold_off → repeat
    ramp_time = 2.0   # seconds to ramp 0→1 or 1→0
    hold_on = 6.0     # seconds at full drive
    hold_off = 4.0    # seconds at zero drive
    cycle_period = 2 * ramp_time + hold_on + hold_off  # total cycle

    def dn_profile(t):
        """Repeating trapezoid: ramp up, hold, ramp down, hold off."""
        phase = t % cycle_period
        if phase < ramp_time:
            return phase / ramp_time                          # ramp up
        elif phase < ramp_time + hold_on:
            return 1.0                                        # hold on
        elif phase < 2 * ramp_time + hold_on:
            return 1.0 - (phase - ramp_time - hold_on) / ramp_time  # ramp down
        else:
            return 0.0                                        # hold off

    # --- Serotonin profile: slow staircase (independent of DN) ---
    # Steps up every cycle so you can see frequency change while DN toggles on/off
    # sht_levels = [0.3, 0.5, 0.7, 1.0]  # slow → fast
    sht_levels = [0.5, 3.0, 4.0]  # slow → fast

    def serotonin_profile(t):
        """Staircase: steps up each DN cycle to show frequency change."""
        cycle_idx = int(t / cycle_period) % len(sht_levels)
        return sht_levels[cycle_idx]

    # --- Live plot ---
    plot_dt = 0.05  # refresh plot at 20 Hz (every 5 ctrl steps)
    fig, _axes, bufs, lines_r, lines_j, lines_dn, lines_5ht, bgs = setup_live_plot(
        window_sec=16.0, dt=ctrl_dt
    )

    print("=" * 60)
    print("  MANC-inspired CPG  →  6DOF Panthora Arm")
    print("=" * 60)
    print()
    print("  Circuit:  DN → E1 → E2 → I1 ⊣ {E1, E2}")
    print("  + spike-frequency adaptation on E1, E2")
    print()
    print("  Control signals (independent):")
    print("    DN  (green)  → amplitude & on/off  (trapezoid)")
    print("    5-HT (purple) → frequency           (staircase)")
    print()
    print("  Motor map (potent vectors):")
    print("    E1 → Joint 1 (base), 2 (shoulder), 3 (elbow)")
    print("    E2 → Joint 3 (elbow), 4 (wrist), 5 (wrist), 6 (roll)")
    print("    I1 → null space (interneuron, no motor output)")
    print()
    print(f"  DN:   ramp {ramp_time}s → hold {hold_on}s → "
          f"down {ramp_time}s → off {hold_off}s → repeat")
    print(f"  5-HT: {sht_levels} (steps up each cycle)")
    print("  Close viewer window to exit.")
    print("=" * 60)

    t = 0.0
    last_plot_t = -plot_dt

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()

            # Two independent control signals
            dn = dn_profile(t)
            sht = serotonin_profile(t)

            # CPG step with both controls
            offsets, rates = cpg.step(dn_input=dn, serotonin=sht)

            # Position command = home pose + CPG offsets
            data.ctrl[:6] = home_qpos + offsets

            # MuJoCo simulation substeps
            for _ in range(n_substeps):
                mujoco.mj_step(model, data)

            t += ctrl_dt

            # Update live plot at plot_dt rate
            if t - last_plot_t >= plot_dt:
                update_live_plot(fig, bufs, lines_r, lines_j, lines_dn, lines_5ht,
                                 bgs, t, rates, offsets, dn, sht)
                last_plot_t = t

            # Status every 1 second
            if int(t / ctrl_dt) % 100 == 0:
                print(
                    f"  t={t:5.1f}s  DN={dn:.2f}  5-HT={sht:.1f}  "
                    f"E1={rates[0]:+.3f}  E2={rates[1]:+.3f}  I1={rates[2]:+.3f}"
                )

            viewer.sync()

            # Real-time pacing (compensated sleep)
            elapsed = time.time() - step_start
            remaining = ctrl_dt - elapsed
            if remaining > 0:
                time.sleep(remaining)

    plt.ioff()
    plt.close(fig)


if __name__ == "__main__":
    main()
