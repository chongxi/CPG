"""
Interactive Velocity-Conditioned CPG Demo
=========================================

Keyboard controls:
    W/S  → vx (forward/backward)
    A/D  → vy (left/right)
    Q/E  → omega (rotate CCW/CW)
    R    → reset CPG state
    0    → zero command (stop)

The arm's cyclic motion changes in real-time as you adjust the velocity command.
With untrained (zero) W_delta, all commands produce the same motion (W_base).
After training, different commands will produce different motor programs.

Usage:
    python play_velocity_cpg.py
    python play_velocity_cpg.py --params trained_params.pt   # load trained decoder
"""

import argparse
import time
from pathlib import Path
from collections import deque

import numpy as np
import torch
import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt

from velocity_cpg import VelocityCPG


def setup_live_plot(window_sec=8.0, dt=0.01):
    """Create 4-panel live plot: rates, offsets, command, EE trajectory."""
    plt.ion()
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=False)
    fig.suptitle("Velocity-Conditioned CPG", fontsize=13, fontweight="bold")

    maxlen = int(window_sec / dt)

    bufs = {
        "t": deque(maxlen=maxlen),
        "E1": deque(maxlen=maxlen), "E2": deque(maxlen=maxlen), "I1": deque(maxlen=maxlen),
        "dn": deque(maxlen=maxlen), "5ht": deque(maxlen=maxlen),
        "vx": deque(maxlen=maxlen), "vy": deque(maxlen=maxlen), "omega": deque(maxlen=maxlen),
    }
    for j in range(6):
        bufs[f"J{j+1}"] = deque(maxlen=maxlen)
    bufs["ee_x"] = deque(maxlen=maxlen)
    bufs["ee_y"] = deque(maxlen=maxlen)
    bufs["ee_z"] = deque(maxlen=maxlen)

    # --- Ax0: Firing rates ---
    ax0 = axes[0]
    ax0.set_ylabel("Firing rate")
    ax0.set_ylim(-1.15, 1.15)
    ax0.axhline(0, color="gray", lw=0.5, ls="--")
    lines_r = {
        "E1": ax0.plot([], [], color="#d94f3a", lw=2, label="E1")[0],
        "E2": ax0.plot([], [], color="#e8836a", lw=2, label="E2")[0],
        "I1": ax0.plot([], [], color="#2b6d8a", lw=2, label="I1")[0],
    }
    ax0.legend(loc="upper right", fontsize=9, ncol=3)

    # --- Ax1: Joint offsets ---
    ax1 = axes[1]
    ax1.set_ylabel("Joint offset (rad)")
    ax1.set_ylim(-0.5, 0.5)
    ax1.axhline(0, color="gray", lw=0.5, ls="--")
    jcolors = ["#d94f3a", "#e8836a", "#b07040", "#2b8a6d", "#2b6d8a", "#6a5acd"]
    jlabels = ["J1", "J2", "J3", "J4", "J5", "J6"]
    lines_j = {}
    for j in range(6):
        lines_j[f"J{j+1}"] = ax1.plot([], [], color=jcolors[j], lw=1.5, label=jlabels[j])[0]
    ax1.legend(loc="upper right", fontsize=8, ncol=6)

    # --- Ax2: Command signals ---
    ax2 = axes[2]
    ax2.set_ylabel("Command / Control")
    ax2.set_ylim(-0.15, 1.15)
    lines_cmd = {
        "vx": ax2.plot([], [], color="#d94f3a", lw=2, label="vx")[0],
        "vy": ax2.plot([], [], color="#2b8a6d", lw=2, label="vy")[0],
        "omega": ax2.plot([], [], color="#6a5acd", lw=2, label="omega")[0],
        "dn": ax2.plot([], [], color="#3a9e6e", lw=1.5, ls="--", label="DN")[0],
        "5ht": ax2.plot([], [], color="#c46dd4", lw=1.5, ls="--", label="5-HT")[0],
    }
    ax2.set_xlabel("Time (s)")
    ax2.legend(loc="upper right", fontsize=8, ncol=5)

    # --- Ax3: EE trajectory (XY top-down) ---
    ax3 = axes[3]
    ax3.set_ylabel("EE Y (m)")
    ax3.set_xlabel("EE X (m)")
    ax3.set_xlim(-0.1, 0.4)
    ax3.set_ylim(-0.3, 0.3)
    ax3.set_aspect("equal")
    ax3.grid(True, alpha=0.3)
    line_ee = ax3.plot([], [], color="#2b6d8a", lw=1.5, label="EE path")[0]
    dot_ee = ax3.plot([], [], "o", color="#d94f3a", ms=6)[0]
    ax3.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.canvas.draw()
    fig.canvas.flush_events()

    return fig, axes, bufs, lines_r, lines_j, lines_cmd, line_ee, dot_ee


def update_live_plot(fig, bufs, lines_r, lines_j, lines_cmd, line_ee, dot_ee,
                     t, rates, offsets, dn, sht, cmd, ee_pos):
    """Push data and redraw."""
    bufs["t"].append(t)
    bufs["E1"].append(rates[0]); bufs["E2"].append(rates[1]); bufs["I1"].append(rates[2])
    bufs["dn"].append(dn); bufs["5ht"].append(sht)
    bufs["vx"].append(cmd[0]); bufs["vy"].append(cmd[1]); bufs["omega"].append(cmd[2])
    for j in range(6):
        bufs[f"J{j+1}"].append(offsets[j])
    bufs["ee_x"].append(ee_pos[0]); bufs["ee_y"].append(ee_pos[1]); bufs["ee_z"].append(ee_pos[2])

    t_arr = np.array(bufs["t"])

    for key, line in lines_r.items():
        line.set_data(t_arr, np.array(bufs[key]))
    for key, line in lines_j.items():
        line.set_data(t_arr, np.array(bufs[key]))
    for key in ["vx", "vy", "omega", "dn", "5ht"]:
        lines_cmd[key].set_data(t_arr, np.array(bufs[key]))

    ee_x = np.array(bufs["ee_x"])
    ee_y = np.array(bufs["ee_y"])
    line_ee.set_data(ee_x, ee_y)
    if len(ee_x) > 0:
        dot_ee.set_data([ee_x[-1]], [ee_y[-1]])

    # Scroll time axes
    if len(t_arr) > 1:
        for ax in fig.axes[:3]:
            ax.set_xlim(t_arr[0], t_arr[-1])

    fig.canvas.draw_idle()
    fig.canvas.flush_events()


def main():
    parser = argparse.ArgumentParser(description="Velocity-Conditioned CPG Demo")
    parser.add_argument("--params", type=str, default=None,
                        help="Path to trained decoder params (.pt)")
    parser.add_argument("--dt", type=float, default=0.01, help="Control dt (s)")
    args = parser.parse_args()

    # --- Load MuJoCo model ---
    xml_path = Path(__file__).parent.parent / "xmls" / "panthora_noball.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    home_qpos = np.array([0.0, 0.314, 0.37, 0.0, 0.0, 0.0])
    data.qpos[:6] = home_qpos
    mujoco.mj_forward(model, data)

    # EE body
    ee_body_id = model.body("Link_6").id

    # Timing
    ctrl_dt = args.dt
    sim_dt = model.opt.timestep
    n_substeps = max(1, int(round(ctrl_dt / sim_dt)))

    # --- Create VelocityCPG ---
    vcpg = VelocityCPG(n_joints=6, dt=ctrl_dt)
    vcpg.reset(noise=0.01)

    if args.params:
        state = torch.load(args.params, weights_only=True)
        vcpg.decoder.load_state_dict(state)
        print(f"  Loaded decoder params from {args.params}")

    # --- Keyboard state ---
    cmd = np.array([0.0, 0.0, 0.0])  # [vx, vy, omega]
    cmd_step = 0.02  # increment per keypress

    key_pressed = {}

    def key_callback(keycode):
        """Track key presses for velocity command."""
        key_pressed[keycode] = True

    # --- Live plot ---
    plot_dt = 0.05
    fig, _axes, bufs, lines_r, lines_j, lines_cmd, line_ee, dot_ee = setup_live_plot(
        window_sec=10.0, dt=ctrl_dt
    )

    print("=" * 60)
    print("  Velocity-Conditioned CPG Demo")
    print("=" * 60)
    print()
    print("  Keyboard (hold keys):")
    print("    W/S  → vx (forward/back)")
    print("    A/D  → vy (left/right)")
    print("    Q/E  → omega (CCW/CW)")
    print("    R    → reset CPG")
    print("    0    → zero command")
    print()
    print(f"  Decoder params: {vcpg.num_learnable_params()}")
    print(f"  W_delta initialized: {'from file' if args.params else 'zeros (untrained)'}")
    print("  Close viewer window to exit.")
    print("=" * 60)

    t = 0.0
    last_plot_t = -plot_dt

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        while viewer.is_running():
            step_start = time.time()

            # --- Process keyboard → velocity command ---
            # Decay toward zero when no key held
            cmd *= 0.95

            # Check pressed keys (mujoco keycodes: W=87, S=83, A=65, D=68, Q=81, E=69, R=82, 0=48)
            if key_pressed.pop(87, False):   # W
                cmd[0] = min(cmd[0] + cmd_step, 0.1)
            if key_pressed.pop(83, False):   # S
                cmd[0] = max(cmd[0] - cmd_step, -0.1)
            if key_pressed.pop(65, False):   # A
                cmd[1] = min(cmd[1] + cmd_step, 0.1)
            if key_pressed.pop(68, False):   # D
                cmd[1] = max(cmd[1] - cmd_step, -0.1)
            if key_pressed.pop(81, False):   # Q
                cmd[2] = min(cmd[2] + cmd_step, 0.1)
            if key_pressed.pop(69, False):   # E
                cmd[2] = max(cmd[2] - cmd_step, -0.1)
            if key_pressed.pop(82, False):   # R
                vcpg.reset(noise=0.01)
                cmd[:] = 0.0
                print("  [RESET]")
            if key_pressed.pop(48, False):   # 0
                cmd[:] = 0.0

            # --- VelocityCPG step ---
            cmd_tensor = torch.tensor(cmd, dtype=torch.float32)
            with torch.no_grad():
                offsets, rates, info = vcpg.step(cmd_tensor)

            offsets_np = offsets.numpy()
            rates_np = rates.numpy()
            dn_val = info["dn"].item()
            sht_val = info["sht"].item()

            # --- MuJoCo control ---
            data.ctrl[:6] = home_qpos + offsets_np

            for _ in range(n_substeps):
                mujoco.mj_step(model, data)

            ee_pos = data.xpos[ee_body_id].copy()
            t += ctrl_dt

            # --- Update plot ---
            if t - last_plot_t >= plot_dt:
                update_live_plot(fig, bufs, lines_r, lines_j, lines_cmd,
                                 line_ee, dot_ee, t, rates_np, offsets_np,
                                 dn_val, sht_val, cmd, ee_pos)
                last_plot_t = t

            # Status
            if int(t / ctrl_dt) % 100 == 0:
                print(
                    f"  t={t:5.1f}s  cmd=[{cmd[0]:+.3f},{cmd[1]:+.3f},{cmd[2]:+.3f}]  "
                    f"DN={dn_val:.2f}  5-HT={sht_val:.2f}  "
                    f"EE=[{ee_pos[0]:.3f},{ee_pos[1]:.3f},{ee_pos[2]:.3f}]"
                )

            viewer.sync()

            # Real-time pacing
            elapsed = time.time() - step_start
            remaining = ctrl_dt - elapsed
            if remaining > 0:
                time.sleep(remaining)

    plt.ioff()
    plt.close(fig)


if __name__ == "__main__":
    main()
