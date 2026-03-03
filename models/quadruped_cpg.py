"""
Quadruped Velocity-Conditioned CPG
===================================

4 coupled MANC CPGs (one per leg) with inter-leg phase coupling.

Architecture:
                [vx, vy, omega]
                      │
               QuadrupedDecoder (learned, ~104 params)
          ┌───────┬───┴───┬───────┐
          ▼       ▼       ▼       ▼
       CPG_FR  CPG_FL  CPG_RR  CPG_RL     ← 4 × (E1, E2, I1)
          │       │       │       │
          └──── coupling C (4×4) ─┘        ← inter-leg phase lock
          │       │       │       │
      (3,2)   (3,2)   (3,2)   (3,2)       ← per-leg W_eff
          │       │       │       │
          ▼       ▼       ▼       ▼
       abd     abd     abd     abd
       hip     hip     hip     hip          ← 12 joints total
       knee    knee    knee    knee

Coupling matrix for trot gait:
    FR-RL in phase (diagonal pair)
    FL-RR in phase (diagonal pair)
    Adjacent legs anti-phase

Leg order: FR=0, FL=1, RR=2, RL=3
Joint order per leg: abduction, hip (thigh), knee (calf)
"""

import torch
import torch.nn as nn
import numpy as np


# Leg indices
FR, FL, RR, RL = 0, 1, 2, 3
LEG_NAMES = ["FR", "FL", "RR", "RL"]

# Predefined coupling matrices (gait patterns)
# Positive = sync (in-phase), Negative = anti-phase
GAITS = {
    "trot": torch.tensor([
        [ 0., -1., -1.,  1.],   # FR: sync RL, anti FL/RR
        [-1.,  0.,  1., -1.],   # FL: sync RR, anti FR/RL
        [-1.,  1.,  0., -1.],   # RR: sync FL, anti FR/RL
        [ 1., -1., -1.,  0.],   # RL: sync FR, anti FL/RR
    ]),
    "walk": torch.tensor([
        [ 0., -1.,  0., -1.],   # FR
        [-1.,  0., -1.,  0.],   # FL
        [ 0., -1.,  0., -1.],   # RR
        [-1.,  0., -1.,  0.],   # RL
    ]),
    "bound": torch.tensor([
        [ 0.,  1., -1., -1.],   # FR: sync FL (front pair), anti hind
        [ 1.,  0., -1., -1.],   # FL: sync FR, anti hind
        [-1., -1.,  0.,  1.],   # RR: sync RL (hind pair), anti front
        [-1., -1.,  1.,  0.],   # RL: sync RR, anti front
    ]),
}


# ---------------------------------------------------------------------------
# Coupled MANC CPG — 4 leg oscillators with phase coupling
# ---------------------------------------------------------------------------

class CoupledMANC_CPG(nn.Module):
    """
    4 independent MANC CPGs coupled through E1 cross-drive.

    Each leg's CPG is identical to the arm's MANC_CPG_Fixed.
    Inter-leg coupling adds a term to each CPG's E1 input based on
    other legs' E1 firing rates:

        coupling_drive[leg_i] = k * Σ_j C[i,j] * r_E1[leg_j]

    This drives diagonal pairs to synchronize and adjacent pairs to
    alternate, producing stable gait patterns.
    """

    def __init__(self, dt=0.01, coupling_strength=1.5):
        super().__init__()
        self.dt = dt
        self.n_legs = 4
        self.n_neurons = 3  # per leg: E1=0, E2=1, I1=2
        self.coupling_strength = coupling_strength

        # MANC constants (shared across all legs)
        self.register_buffer("tau_x", torch.tensor([0.18, 0.24, 0.35]))
        self.register_buffer("tau_a", torch.tensor([0.80, 1.00, 1e6]))
        self.register_buffer("g_adapt", torch.tensor([1.8, 1.5, 0.0]))

        self.register_buffer("W_rec", torch.tensor([
            [0.00, 0.54, -6.30],
            [6.30, 0.00, -2.16],
            [0.36, 1.80,  0.00],
        ]))

        self.register_buffer("W_in", torch.tensor([2.25, 0.0, 0.0]))
        self.register_buffer("bias", torch.tensor([0.0, -0.2, -0.3]))

        # Default gait: trot
        self.register_buffer("C", GAITS["trot"].clone())

        # State: (4, 3) for x and a — 4 legs × 3 neurons
        self.register_buffer("x", torch.zeros(4, 3))
        self.register_buffer("a", torch.zeros(4, 3))

    def set_gait(self, gait_name):
        """Switch gait pattern."""
        self.C.copy_(GAITS[gait_name])

    def reset(self, noise=0.01, stagger=True):
        """
        Reset with optional phase staggering.

        If stagger=True, run one CPG to find the limit cycle, then
        initialize each leg at a different phase offset for trot.
        """
        self.x.zero_()
        self.a.zero_()

        if stagger:
            self._stagger_init(noise)
        else:
            self.x.normal_(0, noise)

    def _stagger_init(self, noise=0.01):
        """
        Initialize legs at different phases by running a single CPG
        and sampling states along its limit cycle.
        """
        # Run a single CPG to find limit cycle
        x = torch.randn(3) * noise
        a = torch.zeros(3)

        # Warm up to reach limit cycle
        for _ in range(500):
            r = torch.tanh(x)
            tau_x_eff = self.tau_x / (0.3 + 0.7 * 0.5)
            tau_a_eff = self.tau_a / (0.2 + 2.5 * 0.5)
            dxdt = (-x + self.W_rec @ r + self.W_in + self.bias - a) / tau_x_eff
            dadt = (-a + self.g_adapt * r) / tau_a_eff
            x = x + self.dt * dxdt
            a = a + self.dt * dadt

        # Record one full cycle (detect period via E1 zero-crossings)
        states_x = []
        states_a = []
        prev_r_e1 = torch.tanh(x)[0].item()

        for _ in range(300):  # ~3 seconds, enough for multiple cycles
            r = torch.tanh(x)
            tau_x_eff = self.tau_x / (0.3 + 0.7 * 0.5)
            tau_a_eff = self.tau_a / (0.2 + 2.5 * 0.5)
            dxdt = (-x + self.W_rec @ r + self.W_in + self.bias - a) / tau_x_eff
            dadt = (-a + self.g_adapt * r) / tau_a_eff
            x = x + self.dt * dxdt
            a = a + self.dt * dadt
            states_x.append(x.clone())
            states_a.append(a.clone())

        states_x = torch.stack(states_x)  # (300, 3)
        states_a = torch.stack(states_a)

        # Find period via E1 positive zero-crossings
        r_e1 = torch.tanh(states_x[:, 0])
        crossings = []
        for i in range(1, len(r_e1)):
            if r_e1[i-1] < 0 and r_e1[i] >= 0:
                crossings.append(i)

        if len(crossings) >= 2:
            period = crossings[-1] - crossings[-2]
            cycle_start = crossings[-2]
        else:
            period = 100  # fallback
            cycle_start = 0

        # Assign phases: trot = diagonal pairs share phase, half-cycle apart
        # FR=0°, FL=180°, RR=180°, RL=0°
        phase_offsets = [0.0, 0.5, 0.5, 0.0]  # fraction of period

        for leg in range(4):
            idx = cycle_start + int(phase_offsets[leg] * period)
            idx = min(idx, len(states_x) - 1)
            self.x[leg] = states_x[idx]
            self.a[leg] = states_a[idx]

    @torch.no_grad()
    def step(self, dn: float, sht: float):
        """
        One Euler step for all 4 coupled CPGs.

        Args:
            dn:  DN gate [0, 1]
            sht: serotonin level > 0

        Returns:
            r: (4, 3) firing rates per leg, detached
        """
        r = torch.tanh(self.x)  # (4, 3)

        tau_x_eff = self.tau_x / (0.3 + 0.7 * sht)
        tau_a_eff = self.tau_a / (0.2 + 2.5 * sht)

        # Inter-leg coupling: C @ r_E1 → extra drive to each leg's E1
        r_e1 = r[:, 0]  # (4,)
        coupling = self.coupling_strength * (self.C @ r_e1)  # (4,)

        # Compute dynamics for all 4 legs
        # recurrent: (4, 3) = (4, 3) x (3, 3)^T via einsum
        rec_input = dn * torch.einsum("ln,mn->lm", r, self.W_rec.T)

        # External input: DN drives E1 only, plus coupling on E1
        ext_input = self.W_in * dn  # (3,) broadcast to all legs
        coupling_input = torch.zeros(4, 3)
        coupling_input[:, 0] = coupling  # only E1 gets inter-leg drive

        dxdt = (
            -self.x + rec_input + ext_input + self.bias - self.a + coupling_input
        ) / tau_x_eff

        dadt = (-self.a + self.g_adapt * r) / tau_a_eff

        self.x = self.x + self.dt * dxdt
        self.a = self.a + self.dt * dadt

        return torch.tanh(self.x).detach()


# ---------------------------------------------------------------------------
# Quadruped Command Decoder
# ---------------------------------------------------------------------------

class QuadrupedDecoder(nn.Module):
    """
    Maps [vx, vy, omega] → (dn, sht, 4 × W_eff).

    Each leg gets its own (3, 2) readout matrix:
        W_eff[leg] = W_base[leg] + reshape(W_delta[leg] @ cmd, (3, 2))

    Learnable parameters:
        w_dn    (3,)  + b_dn   (1,)  = 4
        w_sht   (3,)  + b_sht  (1,)  = 4
        W_delta (4, 6, 3)             = 72   (4 legs × 3 joints × 2 neurons × 3 cmd)
        W_base  (4, 3, 2) buffer      = 0    (frozen)
        Total learnable: 80
    """

    def __init__(self, cmd_dim=3):
        super().__init__()
        self.cmd_dim = cmd_dim
        self.n_legs = 4
        self.joints_per_leg = 3

        # DN gate
        self.w_dn = nn.Parameter(torch.zeros(cmd_dim))
        self.b_dn = nn.Parameter(torch.tensor(2.0))

        # Serotonin
        self.w_sht = nn.Parameter(torch.zeros(cmd_dim))
        self.b_sht = nn.Parameter(torch.tensor(0.0))

        # Per-leg readout delta: (4, 6, 3) = 4 legs × (3*2 flattened) × 3 cmd dims
        self.W_delta = nn.Parameter(torch.zeros(4, self.joints_per_leg * 2, cmd_dim))

        # Base readout per leg (frozen, initialized in QuadrupedCPG)
        self.register_buffer("W_base", torch.zeros(4, self.joints_per_leg, 2))

    def forward(self, cmd):
        """
        Args:
            cmd: (3,) velocity command

        Returns:
            dn:    scalar
            sht:   scalar
            W_eff: (4, 3, 2) — per-leg readout matrices
        """
        dn = torch.sigmoid(self.w_dn @ cmd + self.b_dn)
        sht = nn.functional.softplus(self.w_sht @ cmd + self.b_sht) + 0.3

        # (4, 6, 3) @ (3,) → (4, 6) → reshape (4, 3, 2)
        dW = torch.einsum("lfc,c->lf", self.W_delta, cmd)
        dW = dW.reshape(4, self.joints_per_leg, 2)
        W_eff = self.W_base + dW

        return dn, sht, W_eff


# ---------------------------------------------------------------------------
# QuadrupedCPG — full pipeline
# ---------------------------------------------------------------------------

class QuadrupedCPG(nn.Module):
    """
    4 coupled MANC CPGs with learned command decoder for quadruped locomotion.

    Pipeline:
        1. QuadrupedDecoder: cmd → (dn, sht, W_eff[4,3,2])
        2. CoupledMANC_CPG:  (dn, sht) → r[4,3]
        3. Per-leg readout:  offsets[leg] = W_eff[leg] @ r[leg, :2]

    Output: 12 joint offsets (4 legs × 3 joints)
    """

    def __init__(self, dt=0.01, cmd_dim=3, coupling_strength=1.5):
        super().__init__()

        self.cpg = CoupledMANC_CPG(dt=dt, coupling_strength=coupling_strength)
        self.decoder = QuadrupedDecoder(cmd_dim=cmd_dim)

        # Initialize W_base: reasonable defaults for Go1 leg motion
        # Each leg: [abduction, hip, knee] driven by [E1, E2]
        # E1 → hip extension, E2 → knee flexion (traveling wave prox→distal)
        W_base = torch.tensor([
            [0.00, 0.00],   # abduction: minimal (keep legs straight)
            [0.20, 0.10],   # hip: E1 drives extension, E2 adds
            [0.05, -0.20],  # knee: E2 drives flexion (inverted)
        ])
        # Same base for all 4 legs
        self.decoder.W_base.copy_(W_base.unsqueeze(0).expand(4, -1, -1))

    def reset(self, noise=0.01, stagger=True):
        self.cpg.reset(noise=noise, stagger=stagger)

    def set_gait(self, gait_name):
        self.cpg.set_gait(gait_name)

    def step(self, cmd):
        """
        Args:
            cmd: (3,) velocity command [vx, vy, omega]

        Returns:
            joint_offsets: (12,) — FR(3) + FL(3) + RR(3) + RL(3)
            firing_rates:  (4, 3) — per-leg [E1, E2, I1]
            info: dict
        """
        dn, sht, W_eff = self.decoder(cmd)

        r = self.cpg.step(dn.item(), sht.item())  # (4, 3)

        # Per-leg readout: W_eff[leg] (3,2) @ r[leg,:2] (2,) → (3,)
        offsets_per_leg = torch.einsum("ljn,ln->lj", W_eff, r[:, :2])  # (4, 3)
        joint_offsets = offsets_per_leg.reshape(12)

        return joint_offsets, r, {"dn": dn, "sht": sht, "W_eff": W_eff}

    def rollout(self, cmd, n_steps=200):
        offsets_list, rates_list = [], []
        for _ in range(n_steps):
            offsets, rates, _ = self.step(cmd)
            offsets_list.append(offsets)
            rates_list.append(rates)
        return torch.stack(offsets_list), torch.stack(rates_list)

    def num_learnable_params(self):
        return sum(p.numel() for p in self.decoder.parameters())


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  QuadrupedCPG — self-test")
    print("=" * 60)

    qcpg = QuadrupedCPG(dt=0.01, coupling_strength=1.5)
    qcpg.reset(stagger=True)
    print(f"\n  Params: {qcpg.num_learnable_params()}")

    cmd = torch.zeros(3)
    offsets, rates, info = qcpg.step(cmd)
    print(f"  offsets shape: {offsets.shape}")
    print(f"  rates shape:   {rates.shape}")

    # Run 300 steps, check that legs are phase-coupled
    qcpg.reset(stagger=True)
    offsets_hist, rates_hist = qcpg.rollout(cmd, n_steps=300)
    print(f"\n  Rollout: offsets {offsets_hist.shape}, rates {rates_hist.shape}")

    # Check trot: FR-RL should be correlated, FR-FL anti-correlated
    e1_rates = rates_hist[100:, :, 0]  # (200, 4) — E1 per leg, skip transient
    corr = torch.corrcoef(e1_rates.T)
    print(f"\n  E1 correlation matrix (trot coupling):")
    print(f"          FR      FL      RR      RL")
    for i, name in enumerate(LEG_NAMES):
        row = "  ".join(f"{corr[i,j]:+.2f}" for j in range(4))
        print(f"    {name}:  {row}")

    # Trot: FR-RL positive, FR-FL negative
    assert corr[FR, RL] > 0.5, f"FR-RL should be correlated: {corr[FR,RL]:.2f}"
    assert corr[FR, FL] < -0.5, f"FR-FL should be anti-correlated: {corr[FR,FL]:.2f}"

    # Gradient test
    qcpg.reset(stagger=True)
    qcpg.zero_grad()
    cmd = torch.tensor([0.5, 0.0, 0.0])
    with torch.no_grad():
        qcpg.decoder.W_delta.normal_(0, 0.1)
    for _ in range(50):
        qcpg.step(cmd)
    offsets, _, _ = qcpg.step(cmd)
    loss = offsets.pow(2).sum()
    loss.backward()
    print(f"\n  Gradient: W_delta.grad norm = {qcpg.decoder.W_delta.grad.norm().item():.4f}")

    print("\n  All tests passed!")
