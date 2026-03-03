"""
Go1 CPG Demo — Quadruped gait from 4 coupled MANC CPGs
=======================================================

Unitree Go1 clamped at standing height, gravity disabled.
Auto-cycles through gaits with increasing frequency:

    trot  (slow → fast) → bound (slow → fast) → walk (slow → fast) → repeat

Usage:
    python play_go1_cpg.py
    python play_go1_cpg.py --no-plot   # skip matplotlib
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

from quadruped_cpg import QuadrupedCPG, LEG_NAMES


# Home pose: standing (abduction=0, hip=0.9, knee=-1.8) for all legs
HOME_CTRL = np.array([0, 0.9, -1.8] * 4, dtype=np.float64)

# Trunk freejoint home (pos + quat)
TRUNK_QPOS_HOME = np.array([0, 0, 0.27, 1, 0, 0, 0])

# Auto schedule: (gait, serotonin_level, duration_seconds)
# Each gait runs at 3 increasing frequencies
SCHEDULE = [
    ("trot",  0.3,  4.0),   # trot slow
    ("trot",  1.5,  4.0),   # trot medium
    ("trot",  5.0,  4.0),   # trot fast
    ("bound", 0.3,  4.0),   # bound slow
    ("bound", 1.5,  4.0),   # bound medium
    ("bound", 5.0,  4.0),   # bound fast
    ("walk",  0.3,  4.0),   # walk slow
    ("walk",  1.5,  4.0),   # walk medium
    ("walk",  5.0,  4.0),   # walk fast
]
TOTAL_CYCLE = sum(d for _, _, d in SCHEDULE)


# ---------------------------------------------------------------------------
# Live plot
# ---------------------------------------------------------------------------

def setup_live_plot(window_sec=8.0, dt=0.01):
    plt.ion()
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    fig.suptitle("Go1 Quadruped CPG", fontsize=13, fontweight="bold")

    maxlen = int(window_sec / dt)
    bufs = {"t": deque(maxlen=maxlen)}
    for leg in LEG_NAMES:
        bufs[f"E1_{leg}"] = deque(maxlen=maxlen)
    for j in range(12):
        bufs[f"J{j}"] = deque(maxlen=maxlen)
    bufs["dn"] = deque(maxlen=maxlen)
    bufs["5ht"] = deque(maxlen=maxlen)

    leg_colors = ["#d94f3a", "#2b8a6d", "#2b6d8a", "#6a5acd"]

    ax0 = axes[0]
    ax0.set_ylabel("E1 firing rate")
    ax0.set_ylim(-1.15, 1.15)
    ax0.axhline(0, color="gray", lw=0.5, ls="--")
    lines_e1 = {}
    for i, leg in enumerate(LEG_NAMES):
        lines_e1[leg] = ax0.plot([], [], color=leg_colors[i], lw=2, label=leg)[0]
    ax0.legend(loc="upper right", fontsize=9, ncol=4)

    ax1 = axes[1]
    ax1.set_ylabel("Hip offset (rad)")
    ax1.set_ylim(-0.4, 0.4)
    ax1.axhline(0, color="gray", lw=0.5, ls="--")
    lines_hip = {}
    for i, leg in enumerate(LEG_NAMES):
        lines_hip[leg] = ax1.plot([], [], color=leg_colors[i], lw=2, label=f"{leg} hip")[0]
    ax1.legend(loc="upper right", fontsize=9, ncol=4)

    ax2 = axes[2]
    ax2.set_ylabel("Control")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylim(-0.1, 2.0)
    lines_ctrl = {
        "dn": ax2.plot([], [], color="#3a9e6e", lw=2, label="DN")[0],
        "5ht": ax2.plot([], [], color="#c46dd4", lw=2, label="5-HT")[0],
    }
    ax2.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.canvas.draw()
    fig.canvas.flush_events()

    return fig, axes, bufs, lines_e1, lines_hip, lines_ctrl


def update_live_plot(fig, bufs, lines_e1, lines_hip, lines_ctrl,
                     t, rates, offsets, dn, sht):
    bufs["t"].append(t)
    for i, leg in enumerate(LEG_NAMES):
        bufs[f"E1_{leg}"].append(rates[i, 0])
    for j in range(12):
        bufs[f"J{j}"].append(offsets[j])
    bufs["dn"].append(dn)
    bufs["5ht"].append(sht)

    t_arr = np.array(bufs["t"])
    for leg in LEG_NAMES:
        lines_e1[leg].set_data(t_arr, np.array(bufs[f"E1_{leg}"]))
    for i, leg in enumerate(LEG_NAMES):
        j_idx = i * 3 + 1
        lines_hip[leg].set_data(t_arr, np.array(bufs[f"J{j_idx}"]))
    lines_ctrl["dn"].set_data(t_arr, np.array(bufs["dn"]))
    lines_ctrl["5ht"].set_data(t_arr, np.array(bufs["5ht"]))

    if len(t_arr) > 1:
        for ax in fig.axes:
            ax.set_xlim(t_arr[0], t_arr[-1])

    fig.canvas.draw_idle()
    fig.canvas.flush_events()


# ---------------------------------------------------------------------------
# Auto schedule lookup
# ---------------------------------------------------------------------------

def get_schedule_entry(t):
    """Return (gait_name, serotonin, is_new_segment) for time t."""
    phase = t % TOTAL_CYCLE
    acc = 0.0
    for gait, sht, dur in SCHEDULE:
        if phase < acc + dur:
            is_new = (phase - acc) < 0.011  # within one timestep of segment start
            return gait, sht, is_new
        acc += dur
    return SCHEDULE[-1][0], SCHEDULE[-1][1], False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    # --- Load Go1 ---
    go1_xml = Path("/home/chongxi/Work/Astera/mujoco_playground/mujoco_playground"
                   "/external_deps/mujoco_menagerie/unitree_go1/go1.xml")
    model = mujoco.MjModel.from_xml_path(str(go1_xml))
    data = mujoco.MjData(model)

    model.opt.gravity[:] = 0

    data.qpos[:7] = TRUNK_QPOS_HOME
    data.ctrl[:12] = HOME_CTRL
    mujoco.mj_forward(model, data)

    ctrl_dt = 0.01
    sim_dt = model.opt.timestep
    n_substeps = max(1, int(round(ctrl_dt / sim_dt)))

    # --- CPG ---
    qcpg = QuadrupedCPG(dt=ctrl_dt, coupling_strength=1.5)
    qcpg.reset(stagger=True)
    current_gait = "trot"
    current_sht = 0.3

    # --- Live plot ---
    fig = None
    if not args.no_plot:
        fig, _axes, bufs, lines_e1, lines_hip, lines_ctrl = setup_live_plot(
            window_sec=10.0, dt=ctrl_dt
        )
    plot_dt = 0.05

    print("=" * 60)
    print("  Go1 Quadruped CPG — Auto Demo")
    print("=" * 60)
    print()
    print("  Schedule (repeating):")
    for gait, sht, dur in SCHEDULE:
        freq_label = {0.3: "slow", 1.5: "medium", 5.0: "fast"}[sht]
        print(f"    {gait:5s}  5-HT={sht:.1f} ({freq_label:6s})  {dur:.0f}s")
    print()
    print(f"  Total cycle: {TOTAL_CYCLE:.0f}s | Params: {qcpg.num_learnable_params()}")
    print(f"  Gravity: OFF | Trunk: clamped")
    print("  Close viewer to exit.")
    print("=" * 60)

    t = 0.0
    last_plot_t = -plot_dt

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                step_start = time.time()

                # --- Auto schedule ---
                gait, sht_target, is_new = get_schedule_entry(t)

                if gait != current_gait:
                    current_gait = gait
                    qcpg.set_gait(gait)
                    qcpg.reset(stagger=True)
                    print(f"  [{t:5.1f}s] GAIT → {gait}")

                if abs(sht_target - current_sht) > 0.01 and is_new:
                    current_sht = sht_target
                    freq_label = {0.3: "slow", 1.5: "medium", 5.0: "fast"}.get(sht_target, f"{sht_target:.1f}")
                    print(f"  [{t:5.1f}s]   5-HT → {sht_target:.1f} ({freq_label})")

                # Override decoder's sht with schedule value directly
                with torch.no_grad():
                    # Run decoder for dn and W_eff (cmd=0 → default behavior)
                    cmd_tensor = torch.zeros(3)
                    dn, _sht, W_eff = qcpg.decoder(cmd_tensor)

                    # CPG step with overridden serotonin
                    r = qcpg.cpg.step(dn.item(), current_sht)

                    # Readout
                    offsets_per_leg = torch.einsum("ljn,ln->lj", W_eff, r[:, :2])
                    offsets = offsets_per_leg.reshape(12)

                offsets_np = offsets.numpy()
                rates_np = r.numpy()
                dn_val = dn.item()

                # --- MuJoCo ---
                data.ctrl[:12] = HOME_CTRL + offsets_np
                data.qpos[:7] = TRUNK_QPOS_HOME
                data.qvel[:6] = 0

                for _ in range(n_substeps):
                    mujoco.mj_step(model, data)

                t += ctrl_dt

                # --- Plot ---
                if fig and t - last_plot_t >= plot_dt:
                    update_live_plot(fig, bufs, lines_e1, lines_hip, lines_ctrl,
                                     t, rates_np, offsets_np, dn_val, current_sht)
                    last_plot_t = t

                # Status every 2s
                if int(t / ctrl_dt) % 200 == 0:
                    e1s = " ".join(f"{rates_np[i,0]:+.2f}" for i in range(4))
                    print(f"  t={t:5.1f}s  {current_gait:5s}  5-HT={current_sht:.1f}  "
                          f"DN={dn_val:.2f}  E1=[{e1s}]")

                viewer.sync()

                elapsed = time.time() - step_start
                remaining = ctrl_dt - elapsed
                if remaining > 0:
                    time.sleep(remaining)

    finally:
        if fig:
            plt.ioff()
            plt.close(fig)


if __name__ == "__main__":
    main()
