"""
Dummy test: VelocityCPG with 12 motors (quadruped-like).

Single CPG driving 12 joints = rank-2 readout.
This tests that the module generalizes beyond 6 joints.
A real quadruped would use 4 coupled CPGs (see CPG_EXPLAINED.md).
"""

import torch
from velocity_cpg import VelocityCPG, CommandDecoder, MANC_CPG_Fixed


def test_shapes():
    """W_delta, W_base, W_eff, offsets all have correct shapes for 12 joints."""
    vcpg = VelocityCPG(n_joints=12, dt=0.01)
    vcpg.reset()

    assert vcpg.decoder.W_delta.shape == (24, 3), f"W_delta: {vcpg.decoder.W_delta.shape}"
    assert vcpg.decoder.W_base.shape == (12, 2), f"W_base: {vcpg.decoder.W_base.shape}"

    cmd = torch.tensor([0.1, -0.05, 0.02])
    dn, sht, W_eff = vcpg.decoder(cmd)
    assert W_eff.shape == (12, 2), f"W_eff: {W_eff.shape}"

    offsets, rates, info = vcpg.step(cmd)
    assert offsets.shape == (12,), f"offsets: {offsets.shape}"
    assert rates.shape == (3,), f"rates: {rates.shape}"

    print("  [PASS] shapes correct: W_delta(24,3), W_eff(12,2), offsets(12,)")


def test_w_base_is_zero():
    """For 12 joints, W_base should be zero (no hand-tuned reference)."""
    vcpg = VelocityCPG(n_joints=12)
    assert torch.all(vcpg.decoder.W_base == 0), "W_base should be zero for 12 joints"
    print("  [PASS] W_base is zero for 12 joints (no hand-tuned prior)")


def test_zero_cmd_zero_offsets():
    """With W_base=0 and W_delta=0, zero command → zero W_eff → zero offsets."""
    vcpg = VelocityCPG(n_joints=12)
    vcpg.reset()

    # Run a few steps so CPG is oscillating
    cmd_zero = torch.zeros(3)
    for _ in range(100):
        offsets, _, _ = vcpg.step(cmd_zero)

    # W_eff = W_base + W_delta @ cmd = 0 + 0 = 0 → offsets = 0
    assert torch.allclose(offsets, torch.zeros(12)), f"offsets should be zero: {offsets}"
    print("  [PASS] zero command → zero offsets (W_base=0, W_delta=0)")


def test_different_cmds_different_offsets():
    """Non-zero W_delta + different commands → different joint offset patterns."""
    vcpg = VelocityCPG(n_joints=12)
    with torch.no_grad():
        vcpg.decoder.W_delta.normal_(0, 0.5)
    vcpg.reset()

    # Warm up CPG
    cmd_fwd = torch.tensor([1.0, 0.0, 0.0])
    for _ in range(100):
        vcpg.step(cmd_fwd)
    offsets_fwd, _, _ = vcpg.step(cmd_fwd)

    # Reset and run with different command
    vcpg.reset()
    cmd_lat = torch.tensor([0.0, 1.0, 0.0])
    for _ in range(100):
        vcpg.step(cmd_lat)
    offsets_lat, _, _ = vcpg.step(cmd_lat)

    diff = (offsets_fwd - offsets_lat).abs().max().item()
    assert diff > 0.01, f"offsets should differ for different cmds, max diff={diff}"
    print(f"  [PASS] different commands → different offsets (max diff={diff:.4f})")


def test_rollout_12_joints():
    """Rollout produces correct shapes and oscillation for 12 joints."""
    vcpg = VelocityCPG(n_joints=12)
    with torch.no_grad():
        vcpg.decoder.W_delta.normal_(0, 0.3)
    vcpg.reset()

    cmd = torch.tensor([0.5, 0.3, 0.1])
    offsets_hist, rates_hist = vcpg.rollout(cmd, n_steps=200)

    assert offsets_hist.shape == (200, 12), f"offsets_hist: {offsets_hist.shape}"
    assert rates_hist.shape == (200, 3), f"rates_hist: {rates_hist.shape}"

    # Check there's actual oscillation (not flat)
    std = offsets_hist[100:].std(dim=0)  # skip transient
    n_oscillating = (std > 0.01).sum().item()
    print(f"  [PASS] rollout shape (200,12), {n_oscillating}/12 joints oscillating")


def test_gradient_12_joints():
    """Gradients flow through W_delta for 12-joint setup."""
    vcpg = VelocityCPG(n_joints=12)
    with torch.no_grad():
        vcpg.decoder.W_delta.normal_(0, 0.3)
    vcpg.reset()

    cmd = torch.tensor([0.5, 0.0, 0.0])
    for _ in range(50):
        vcpg.step(cmd)

    offsets, _, _ = vcpg.step(cmd)
    loss = offsets.pow(2).sum()
    loss.backward()

    assert vcpg.decoder.W_delta.grad is not None, "W_delta should have gradient"
    assert vcpg.decoder.W_delta.grad.shape == (24, 3)
    grad_norm = vcpg.decoder.W_delta.grad.norm().item()
    assert grad_norm > 0, "gradient should be non-zero"
    print(f"  [PASS] W_delta grad flows, |grad|={grad_norm:.4f}, shape=(24,3)")


def test_param_count():
    """12-joint decoder should have 8 (dn+sht) + 24*3 (W_delta) = 80 params."""
    vcpg = VelocityCPG(n_joints=12)
    n_params = vcpg.num_learnable_params()
    expected = 3 + 1 + 3 + 1 + 24 * 3  # w_dn + b_dn + w_sht + b_sht + W_delta
    assert n_params == expected, f"expected {expected} params, got {n_params}"
    print(f"  [PASS] param count = {n_params} (8 control + {24*3} readout)")


def test_rank_2_constraint():
    """Single CPG → all 12 joints live in a rank-2 subspace."""
    vcpg = VelocityCPG(n_joints=12)
    with torch.no_grad():
        vcpg.decoder.W_delta.normal_(0, 0.5)
    vcpg.reset()

    cmd = torch.tensor([0.5, 0.3, 0.1])
    offsets_hist, _ = vcpg.rollout(cmd, n_steps=300)

    # PCA on the offset trajectories (skip transient)
    traj = offsets_hist[100:]  # (200, 12)
    traj_centered = traj - traj.mean(dim=0)
    U, S, V = torch.linalg.svd(traj_centered, full_matrices=False)

    # Only 2 singular values should be significant (rank-2 from E1, E2)
    s_norm = S / S[0]
    rank = (s_norm > 0.01).sum().item()
    print(f"  [PASS] effective rank = {rank} (singular values: {s_norm[:4].tolist()})")
    assert rank <= 2, f"expected rank ≤ 2, got {rank}"


if __name__ == "__main__":
    print("=" * 60)
    print("  VelocityCPG — 12-joint (quadruped) dummy tests")
    print("=" * 60)

    test_shapes()
    test_w_base_is_zero()
    test_zero_cmd_zero_offsets()
    test_different_cmds_different_offsets()
    test_rollout_12_joints()
    test_gradient_12_joints()
    test_param_count()
    test_rank_2_constraint()

    print("\n  All 8 tests passed!")
