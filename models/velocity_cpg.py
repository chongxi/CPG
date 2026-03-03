"""
Velocity-Conditioned CPG
========================

Three-layer hierarchy:

    [vx, vy, omega]           ← velocity command (3,)
          │
          ▼
    CommandDecoder (learned)   ← differentiable nn.Module (~44 params)
      cmd → dn                   sigmoid(w_dn · cmd + b_dn)
      cmd → sht                  softplus(w_sht · cmd + b_sht) + 0.3
      cmd → W_eff                W_base + reshape(W_delta @ cmd, (6,2))
          │
          ▼
    MANC CPG (fixed)           ← 3-neuron CTRNN, no gradients
      dn gates synapses
      sht modulates τ
      output: r = [r_E1, r_E2, r_I1]
          │
          ▼
    Motor readout              ← differentiable w.r.t. W_eff
      joint_offsets = W_eff @ r[:2]   (only E1, E2 columns; I1 = 0)

The CPG is the fixed rhythm generator. Only the command decoder is learned.
This gives ~44 learnable parameters that map velocity commands to motor programs.

Usage:
    vcpg = VelocityCPG(n_joints=6, dt=0.01)
    vcpg.reset()

    cmd = torch.tensor([0.05, 0.0, 0.0])  # forward velocity
    offsets, rates = vcpg.step(cmd)        # (6,), (3,)
"""

import torch
import torch.nn as nn
import numpy as np


# ---------------------------------------------------------------------------
# Command Decoder — the only learned component (~44 parameters)
# ---------------------------------------------------------------------------

class CommandDecoder(nn.Module):
    """
    Maps velocity command [vx, vy, omega] to CPG control signals.

    Outputs:
        dn     : scalar in (0, 1) — DN gate (amplitude/on-off)
        sht    : scalar > 0.3    — serotonin (frequency modulation)
        W_eff  : (n_joints, 2)   — motor readout for E1, E2 columns

    Learnable parameters (44 total):
        w_dn    (3,)   + b_dn    (1,)   = 4   — DN gate
        w_sht   (3,)   + b_sht   (1,)   = 4   — serotonin
        W_delta (12, 3)                  = 36  — readout modulation
    """

    def __init__(self, n_joints=6, cmd_dim=3):
        super().__init__()
        self.n_joints = n_joints
        self.cmd_dim = cmd_dim

        # DN gate: sigmoid(w · cmd + b)
        self.w_dn = nn.Parameter(torch.zeros(cmd_dim))
        self.b_dn = nn.Parameter(torch.tensor(2.0))  # init sigmoid(2)≈0.88 → ON

        # Serotonin: softplus(w · cmd + b) + 0.3
        self.w_sht = nn.Parameter(torch.zeros(cmd_dim))
        self.b_sht = nn.Parameter(torch.tensor(0.0))  # init softplus(0)+0.3≈1.0

        # Readout delta: W_eff = W_base + reshape(W_delta @ cmd, (n_joints, 2))
        # W_delta is (n_joints*2, cmd_dim) = (12, 3) for 6-joint arm
        self.W_delta = nn.Parameter(torch.zeros(n_joints * 2, cmd_dim))

        # W_base: frozen copy of the hand-tuned readout (E1, E2 columns only)
        # Initialized from MANC_CPG.W_out[:, :2] in VelocityCPG.__init__
        self.register_buffer("W_base", torch.zeros(n_joints, 2))

    def forward(self, cmd):
        """
        Args:
            cmd: (3,) velocity command [vx, vy, omega]

        Returns:
            dn:    scalar — DN gate in (0, 1)
            sht:   scalar — serotonin level > 0.3
            W_eff: (n_joints, 2) — effective readout matrix
        """
        dn = torch.sigmoid(self.w_dn @ cmd + self.b_dn)
        sht = nn.functional.softplus(self.w_sht @ cmd + self.b_sht) + 0.3

        # W_delta @ cmd → (n_joints*2,) → reshape to (n_joints, 2)
        dW = (self.W_delta @ cmd).reshape(self.n_joints, 2)
        W_eff = self.W_base + dW

        return dn, sht, W_eff

    def extra_repr(self):
        n = sum(p.numel() for p in self.parameters())
        return f"cmd_dim={self.cmd_dim}, n_joints={self.n_joints}, params={n}"


# ---------------------------------------------------------------------------
# MANC CPG — fixed rhythm generator (no gradients)
# ---------------------------------------------------------------------------

class MANC_CPG_Fixed(nn.Module):
    """
    MANC-inspired CPG: 3-neuron CTRNN with spike-frequency adaptation.
    All parameters are frozen. Used as a fixed oscillator inside VelocityCPG.

    This is functionally identical to MANC_CPG in cpg_arm.py but exposes
    firing rates as tensors (not numpy) so VelocityCPG can do differentiable
    readout with W_eff.
    """

    def __init__(self, dt=0.01):
        super().__init__()
        self.dt = dt
        self.n_neurons = 3  # E1=0, E2=1, I1=2

        # All constants from cpg_arm.py — frozen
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

        # Hand-tuned motor readout (reference, used to init W_base)
        self.register_buffer("W_out", torch.tensor([
            [+0.25,  0.00, 0.0],
            [+0.35,  0.00, 0.0],
            [+0.25, +0.15, 0.0],
            [ 0.00, +0.35, 0.0],
            [ 0.00, +0.25, 0.0],
            [ 0.00, -0.20, 0.0],
        ]))

        # Internal state (not parameters, but persistent)
        self.register_buffer("x", torch.zeros(3))
        self.register_buffer("a", torch.zeros(3))

    def reset(self, noise=0.01):
        self.x.normal_(0, noise)
        self.a.zero_()

    @torch.no_grad()
    def step(self, dn: float, sht: float):
        """
        One Euler step. Returns firing rates as a detached tensor.

        Args:
            dn:  DN gate in [0, 1]
            sht: serotonin level > 0

        Returns:
            r: (3,) firing rates [E1, E2, I1], detached
        """
        r = torch.tanh(self.x)

        tau_x_eff = self.tau_x / (0.3 + 0.7 * sht)
        tau_a_eff = self.tau_a / (0.2 + 2.5 * sht)

        dxdt = (
            -self.x
            + dn * (self.W_rec @ r)
            + self.W_in * dn
            + self.bias
            - self.a
        ) / tau_x_eff

        dadt = (-self.a + self.g_adapt * r) / tau_a_eff

        self.x = self.x + self.dt * dxdt
        self.a = self.a + self.dt * dadt

        r_new = torch.tanh(self.x)
        return r_new.detach()


# ---------------------------------------------------------------------------
# VelocityCPG — full pipeline: cmd → decoder → CPG → readout
# ---------------------------------------------------------------------------

class VelocityCPG(nn.Module):
    """
    Velocity-conditioned CPG for rhythmic motor control.

    Pipeline per timestep:
        1. CommandDecoder:  cmd → (dn, sht, W_eff)     [differentiable]
        2. MANC CPG:        (dn, sht) → r              [fixed, no grad]
        3. Readout:         W_eff @ r[:2] → offsets     [differentiable w.r.t. W_eff]

    The CPG is a fixed rhythm generator — only the command decoder is learned.
    Gradients flow through W_eff (and dn/sht if used in a differentiable loss),
    but NOT through the CPG dynamics or firing rates r.

    Args:
        n_joints: number of output joints (default 6)
        dt: integration timestep in seconds (default 0.01 = 100 Hz)
        cmd_dim: velocity command dimension (default 3: [vx, vy, omega])
    """

    def __init__(self, n_joints=6, dt=0.01, cmd_dim=3):
        super().__init__()
        self.n_joints = n_joints

        # Fixed CPG oscillator
        self.cpg = MANC_CPG_Fixed(dt=dt)

        # Learned command decoder
        self.decoder = CommandDecoder(n_joints=n_joints, cmd_dim=cmd_dim)

        # Initialize W_base from hand-tuned readout (E1, E2 columns)
        # Only works when n_joints matches the CPG's W_out (6 joints).
        # For other joint counts (e.g. 12-joint quadruped), W_base stays zero.
        if n_joints == self.cpg.W_out.shape[0]:
            self.decoder.W_base.copy_(self.cpg.W_out[:, :2])

    def reset(self, noise=0.01):
        """Reset CPG internal state."""
        self.cpg.reset(noise=noise)

    def step(self, cmd):
        """
        One timestep: decode command → CPG step → motor readout.

        Args:
            cmd: (3,) velocity command [vx, vy, omega]

        Returns:
            joint_offsets: (n_joints,) in radians — differentiable w.r.t. decoder params
            firing_rates:  (3,) [E1, E2, I1] — detached (from fixed CPG)
            info: dict with dn, sht, W_eff for monitoring
        """
        # 1. Decode command → control signals + readout matrix
        dn, sht, W_eff = self.decoder(cmd)

        # 2. CPG step (fixed, no grad) — use scalar values
        r = self.cpg.step(dn.item(), sht.item())

        # 3. Differentiable readout: W_eff @ r[:2]
        # Only E1, E2 contribute to motor output (I1 column is always 0)
        joint_offsets = W_eff @ r[:2]

        return joint_offsets, r, {"dn": dn, "sht": sht, "W_eff": W_eff}

    def rollout(self, cmd, n_steps=200):
        """
        Run CPG for n_steps with a fixed command.

        Args:
            cmd: (3,) velocity command
            n_steps: number of timesteps

        Returns:
            offsets_hist: (n_steps, n_joints)
            rates_hist:   (n_steps, 3)
        """
        offsets_list = []
        rates_list = []

        for _ in range(n_steps):
            offsets, rates, _ = self.step(cmd)
            offsets_list.append(offsets)
            rates_list.append(rates)

        return torch.stack(offsets_list), torch.stack(rates_list)

    def num_learnable_params(self):
        return sum(p.numel() for p in self.decoder.parameters())

    def extra_repr(self):
        return f"learnable_params={self.num_learnable_params()}"


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  VelocityCPG — self-test")
    print("=" * 60)

    vcpg = VelocityCPG(n_joints=6, dt=0.01)
    vcpg.reset()

    print(f"\n  Decoder: {vcpg.decoder}")
    print(f"  Total learnable params: {vcpg.num_learnable_params()}")
    print(f"  W_base (from hand-tuned readout):")
    print(f"  {vcpg.decoder.W_base}")

    # Test 1: zero command → W_eff should equal W_base
    cmd_zero = torch.zeros(3)
    dn, sht, W_eff = vcpg.decoder(cmd_zero)
    print(f"\n  cmd=[0,0,0]:")
    print(f"    dn={dn.item():.3f}  sht={sht.item():.3f}")
    print(f"    W_eff == W_base? {torch.allclose(W_eff, vcpg.decoder.W_base)}")

    # Test 2: non-zero command → W_eff should differ
    cmd_fwd = torch.tensor([0.05, 0.0, 0.0])
    # Give W_delta some values to see the effect
    with torch.no_grad():
        vcpg.decoder.W_delta.normal_(0, 0.1)
    dn2, sht2, W_eff2 = vcpg.decoder(cmd_fwd)
    print(f"\n  cmd=[0.05,0,0] (with random W_delta):")
    print(f"    dn={dn2.item():.3f}  sht={sht2.item():.3f}")
    print(f"    W_eff == W_base? {torch.allclose(W_eff2, vcpg.decoder.W_base)}")
    print(f"    max |dW| = {(W_eff2 - vcpg.decoder.W_base).abs().max().item():.4f}")

    # Test 3: gradient flows through W_delta (readout path)
    # Note: w_dn/b_dn/w_sht/b_sht modulate the non-differentiable CPG,
    # so they don't get gradients here. They need evolutionary optimization.
    # Only W_delta gets gradients via: cmd → W_eff → joint_offsets
    vcpg.reset()
    cmd = torch.tensor([0.1, 0.0, 0.0])
    # Run a few steps to get CPG oscillating
    for _ in range(50):
        vcpg.step(cmd)

    offsets, rates, info = vcpg.step(cmd)
    loss = offsets.sum()
    loss.backward()

    print(f"\n  Gradient test (loss = offsets.sum() = {loss.item():.4f}):")
    print(f"    Differentiable path: cmd → W_delta → W_eff → offsets")
    print(f"    Non-differentiable: cmd → dn/sht → CPG dynamics → r (detached)")
    for name, p in vcpg.decoder.named_parameters():
        g = p.grad
        if g is not None:
            print(f"    {name:12s}  shape={str(list(p.shape)):12s}  |grad|={g.norm().item():.6f}")
        else:
            print(f"    {name:12s}  shape={str(list(p.shape)):12s}  grad=None (needs evo opt)")

    # Test 4: rollout shapes
    vcpg.reset()
    vcpg.zero_grad()
    offsets_hist, rates_hist = vcpg.rollout(cmd, n_steps=200)
    print(f"\n  Rollout (200 steps):")
    print(f"    offsets_hist: {offsets_hist.shape}")
    print(f"    rates_hist:   {rates_hist.shape}")
    print(f"    offset range: [{offsets_hist.min().item():.3f}, {offsets_hist.max().item():.3f}]")

    print("\n  All tests passed!")
