# MANC-inspired CPG for Robotic Arm Control

## Overview

This project implements a **Central Pattern Generator (CPG)** based on the core circuit motif discovered in the **MANC** (Male Adult Nerve Cord) connectome of *Drosophila melanogaster*. A small recurrent neural network (3 neurons) generates rhythmic oscillations that drive cyclic movement of a 6DOF robot arm.

Two independent control inputs modulate the CPG — just like in real insect locomotion:
- **DN (Descending Neuron)** → amplitude & on/off
- **5-HT (Serotonin)** → oscillation frequency

---

## The Circuit

```
                       ┌──────────────────────────────┐
                       │          CPG (RNN)            │
                       │                               │
   DN ──────┬────────► E1 ◄──── weak ──── E2          │
  (amplitude│on/off)    │                  ▲           │
            │           │    strong        │           │
            │           └──────►───────────┘           │
            │           │                  │           │
            │  gates    │     E1,E2        │           │
            │  synapses │       │  excite  │           │
            │           │       ▼          │           │
            │           │      I1 ────⊣────┘           │
            │           │  (inhibitory)                │
            └──────────►│      I1 ────⊣── E1           │
              dn·(W@r)  └──────────────────────────────┘
                                  │
  5-HT ─────────────────► modulates τ_x, τ_a
  (frequency)               (ion channel kinetics)
                                  │
                            Potent vectors
                             (W_out rows)
                                  │
                       ┌──────────▼──────────┐
                       │  Joint 1  (base)    │ ← E1
                       │  Joint 2  (shoulder)│ ← E1
                       │  Joint 3  (elbow)   │ ← E1 + E2
                       │  Joint 4  (wrist)   │ ← E2
                       │  Joint 5  (wrist)   │ ← E2
                       │  Joint 6  (roll)    │ ← -E2
                       └─────────────────────┘
```

### Connectivity matrix (from MANC synapse counts)

|          | ← DN  | ← E1  | ← E2  | ← I1   |
|----------|-------|-------|-------|--------|
| **→ DN** |   0   |   0   |   0   |    0   |
| **→ E1** | 187   |   0   |  19   | **-531** |
| **→ E2** |   0   | **539** |   0   | -172   |
| **→ I1** |   0   |  17   |  71   |    0   |

Red = excitatory, Blue = inhibitory. The strongest connections are E1→E2 (539) and I1→E1 (-531).

---

## Two Control Inputs

### DN (Descending Neuron) → Amplitude & On/Off

DN **multiplicatively gates** the recurrent connections:

```
dxdt = (-x + dn · (W_rec @ r) + W_in · dn + bias - a) / τ_x_eff
                ^^^                   ^^^
          gates synapses        gates drive
```

| DN level | Effect |
|----------|--------|
| DN = 0   | Recurrent connections severed → network decays to rest (quiescent) |
| DN = 0.5 | Weak oscillation, small amplitude |
| DN = 1.0 | Full recurrent gain → large amplitude oscillation |

This is **neuromodulatory gating** — DN doesn't just add current to E1, it controls the *efficacy* of all synapses within the CPG. This is why removing DN actually stops the oscillation rather than just hiding the output (see "Why not gate the output?" below).

### 5-HT (Serotonin) → Frequency

Serotonin modulates the **time constants** of the neurons — the speed of ion channel kinetics:

```
τ_x_eff = τ_x / (0.3 + 0.7 · sht)    ← membrane speed
τ_a_eff = τ_a / (0.2 + 2.5 · sht)    ← adaptation clock speed
```

| 5-HT level | τ_a effective | Frequency | Analogy |
|-------------|--------------|-----------|---------|
| 5-HT = 0.3 | ~0.73s       | ~0.7 Hz   | Slow walk |
| 5-HT = 0.5 | ~0.55s       | ~0.9 Hz   | Walk |
| 5-HT = 0.7 | ~0.43s       | ~1.1 Hz   | Fast walk |
| 5-HT = 1.0 | ~0.30s       | ~1.4 Hz   | Run |

The key insight: **frequency is set by the adaptation time constant**, not the recurrent weights. Faster adaptation → neurons fatigue sooner → shorter cycle → higher frequency.

### Why separate them?

In real insect locomotion, these are distinct neural pathways:
- **Descending neurons** (like DNg100 in *Drosophila*) are command neurons from the brain that initiate and gate walking
- **Serotonergic neurons** are modulatory interneurons that bathe the CPG in serotonin, changing intrinsic neuronal properties (channel kinetics, membrane excitability)

They operate on different timescales — DN can switch on/off in milliseconds (start/stop walking), while serotonin levels change over seconds (gradually speed up from walk to run).

### Why not just gate the output?

Gating the output (`joint_offsets = dn · W_out @ r`) would:
- Keep the RNN oscillating silently when DN=0
- Resume instantly at whatever hidden phase when DN turns back on
- Not model any real biology

Gating the recurrent connections (`dn · (W_rec @ r)`) instead:
- Actually stops the RNN dynamics — neurons decay to rest
- Oscillation must rebuild from scratch when DN returns (startup transient)
- Frequency and amplitude evolve naturally during the ramp
- Models the real mechanism: neuromodulators control synaptic efficacy

Note that `dn · (W_rec @ r) = W_rec @ (dn · r)` — multiplicative gating of synapses is mathematically equivalent to gating all firing rates. Both are biologically real mechanisms (presynaptic vs postsynaptic modulation). They only differ when gating is selective (per-neuron or per-synapse).

---

## How the RNN Works

### Continuous-Time RNN (CTRNN)

Each neuron `i` has two state variables:

**Membrane potential** `x[i]` — the "voltage" of the neuron:
```
τ_x_eff · dx[i]/dt = -x[i] + dn·(Σ_j W_rec[i,j] · r[j]) + W_in[i] · dn + bias[i] - a[i]
```

**Firing rate** `r[i]` — the output, bounded to [-1, 1]:
```
r[i] = tanh(x[i])
```

**Adaptation current** `a[i]` — slow self-inhibition (E1 and E2 only):
```
τ_a_eff · da[i]/dt = -a[i] + g_adapt[i] · r[i]
```

### What each term does

| Term | Role |
|------|------|
| `-x[i]` | Leak: membrane decays to 0 without input |
| `dn · (W_rec @ r)` | Gated recurrent input: DN-modulated synaptic drive |
| `W_in · dn` | External command: descending neuron drive to E1 |
| `bias[i]` | Resting potential offset |
| `-a[i]` | Adaptation: slow negative feedback (the oscillation clock) |
| `tanh(x)` | Saturating nonlinearity: bounds output, enables limit cycles |
| `τ_x / f(5-HT)` | Serotonin-modulated membrane speed |
| `τ_a / f(5-HT)` | Serotonin-modulated adaptation speed (sets frequency) |

### Time constants create the phase cascade

Base time constants (before 5-HT modulation):

| Neuron | τ_x (membrane) | τ_a (adaptation) | Role |
|--------|----------------|-------------------|------|
| E1     | 0.18s (fast)   | 0.80s (slow)      | First to respond, first to fatigue |
| E2     | 0.24s (medium) | 1.00s (slow)      | Follows E1 with phase lag |
| I1     | 0.35s (slow)   | ∞ (none)          | Builds up slowly, then shuts everything down |

### The oscillation cycle

```
Time →
      ┌──────┐      ┌──────┐      ┌──────┐
E1:   │██████│      │██████│      │██████│
      ┘      └──────┘      └──────┘      └───

         ┌──────┐      ┌──────┐      ┌──────┐
E2:      │██████│      │██████│      │██████│
         ┘      └──────┘      └──────┘      └─

            ┌───┐         ┌───┐         ┌───┐
I1:         │███│         │███│         │███│
            ┘   └─────────┘   └─────────┘   └─
```

1. **DN activates E1** — E1 membrane rises, E1 fires
2. **E1 drives E2** — strong excitation (W=6.3), E2 fires with a lag
3. **E1+E2 excite I1** — I1 slowly builds up (large τ_x=0.35s)
4. **I1 inhibits E1 and E2** — strong inhibition (W=-6.3 to E1, -2.16 to E2)
5. **Adaptation compounds** — E1/E2's own adaptation current adds to shutdown
6. **Everything decays** — I1 loses drive, adaptation decays (τ_a ~ 1s)
7. **E1 recovers first** (fastest τ_x) → cycle repeats

The cycle period is primarily set by **how fast adaptation builds up and decays** (τ_a), which is why serotonin controls frequency by modulating τ_a.

### Why adaptation is essential

Without adaptation, the network converges to a **stable fixed point** — all neurons settle at a constant firing rate where excitation exactly balances inhibition. We verified this empirically: E1→0.42, E2→0.44, I1→0.52, no oscillation.

Adaptation breaks this equilibrium: whenever a neuron fires steadily, its adaptation current `a[i]` slowly builds up and reduces its own activity. This creates a **slow negative feedback loop** that destabilizes any fixed point, forcing the system into a **limit cycle** (sustained oscillation).

This is biologically accurate — real excitatory neurons exhibit **spike-frequency adaptation** through calcium-activated potassium channels (K_Ca). Serotonin modulates these channels, which is exactly how it controls CPG frequency in real animals.

### Real fly vs our model

| Parameter | Real *Drosophila* | Our model | Why different |
|-----------|------------------|-----------|---------------|
| Membrane τ | 4–10 ms | 180–350 ms | Insect neurons are tiny → small RC |
| Adaptation τ | ~50–100 ms | 800–1000 ms | Scaled for robot arm motion |
| Stepping freq | 7–15 Hz | 0.7–1.4 Hz | We want smooth, visible motion |

The circuit topology (DN→E1→E2→I1) is identical — only the time constants differ. The wiring comes from the connectome; the speed comes from biophysics.

---

## Potent Vectors

In neuroscience, the **output-potent space** refers to dimensions of neural population activity that actually drive behavior, as opposed to **output-null** dimensions that have no effect on motor output (Kaufman et al., 2014).

### The readout matrix W_out defines the potent space

```
joint_offsets = W_out @ r

         ┌                    ┐   ┌      ┐
         │ +0.25   0.00  0.00 │   │ r_E1 │
         │ +0.35   0.00  0.00 │   │      │
         │ +0.25  +0.15  0.00 │ × │ r_E2 │
         │  0.00  +0.35  0.00 │   │      │
         │  0.00  +0.25  0.00 │   │ r_I1 │
         │  0.00  -0.20  0.00 │   └      ┘
         └                    ┘
              W_out (6×3)         r (3×1)
```

### Potent vs null dimensions

Each **column** of W_out is a **potent vector** — it defines how one neuron's activity maps onto all joints:

| Neuron | Potent vector | Interpretation |
|--------|--------------|----------------|
| **E1** | `[+0.25, +0.35, +0.25, 0, 0, 0]` | Moves proximal joints (base, shoulder, elbow) in phase |
| **E2** | `[0, 0, +0.15, +0.35, +0.25, -0.20]` | Moves distal joints (elbow, wrist) with roll inverted |
| **I1** | `[0, 0, 0, 0, 0, 0]` | **Output-null** — no motor effect |

I1 is a pure interneuron: its activity is entirely in the **null space** of W_out. It shapes the oscillation dynamics but never directly moves any joint. This is exactly the separation neuroscientists observe in motor cortex — preparatory and modulatory activity lives in null dimensions, while movement commands live in potent dimensions.

### Phase-dependent motor output

Because E1 and E2 fire at **different phases**, the potent vectors activate sequentially:

```
Phase 0°:   E1 peaks → proximal joints move (shoulder, elbow flex)
Phase ~90°: E2 peaks → distal joints move (wrist pitch, yaw, roll)
Phase ~180°: Both low → return toward home
Phase ~270°: I1 peaks → no motor output, but shapes next cycle
```

This creates a **traveling wave** of activation from proximal to distal joints, similar to locomotion patterns in real animals.

### The potent manifold

The 3-neuron RNN state lives in ℝ³, but the motor output lives in ℝ⁶ (6 joints). The image of the potent vectors spans a 2D subspace of joint space (since only E1 and E2 contribute). All cyclic arm movements produced by this CPG lie on a **2D manifold** embedded in the 6D joint space — a neural low-dimensional structure analogous to what is observed in primate motor cortex during reaching (Churchland et al., 2012).

---

## Parameters

### Network weights (MANC-derived)

The raw MANC synapse counts are normalized by a factor of 1.8/200 to produce weights suitable for a 3-neuron rate model:

```python
W_rec = [[ 0.00,  0.54, -6.30],   # E1 row
         [ 6.30,  0.00, -2.16],   # E2 row
         [ 0.36,  1.80,  0.00]]   # I1 row

W_in = [2.25, 0.0, 0.0]           # DN → E1 only
```

### MuJoCo integration

- CPG runs at **100 Hz** (dt = 0.01s)
- MuJoCo physics at **333 Hz** (3ms timestep, ~3 substeps per CPG step)
- Position actuators: kp=30, kv=3.0, ±10 Nm
- Joint commands = home pose + CPG offsets (±0.35 rad ≈ ±20°)

### Demo control profiles

```
DN (green):   ┌──────┐         ┌──────┐
              │ hold │  ramp   │ hold │  ramp
  0 ──ramp──►│  on  │──down──►│ off  │──up──► ...
      2s      │  6s  │  2s     │  4s  │
              └──────┘         └──────┘

5-HT (purple): steps up each DN cycle
  [0.3, 0.5, 0.7, 1.0] → slow, medium, fast, faster
```

---

## Velocity-Conditioned CPG

The base CPG produces a single fixed cyclic pattern. The **velocity-conditioned** extension learns to map a velocity command `[vx, vy, omega]` to different motor programs — different commands produce different cyclic joint patterns.

The key insight from both neuroscience and robotics: **keep the CPG rhythm generator fixed, learn only the command-to-readout mapping**. This gives ~40-80 learnable parameters instead of ~200K for a full RL policy, while guaranteeing smooth rhythmic output.

### Architecture: three-layer hierarchy

```
  [vx, vy, omega]                 ← velocity command (3,)
        │
        ▼
┌─────────────────────────────┐
│  COMMAND DECODER (learned)  │   ~44 params (arm) / ~80 (quadruped)
│                             │
│  cmd → dn    (on/off)       │   dn  = sigmoid(w_dn · cmd + b_dn)
│  cmd → sht   (frequency)   │   sht = softplus(w_sht · cmd + b_sht) + 0.3
│  cmd → W_eff (readout)      │   W_eff = W_base + reshape(W_delta @ cmd, (6,2))
└─────────┬───────────────────┘
          │  dn, sht, W_eff
          ▼
┌─────────────────────────────┐
│  MANC CPG (fixed, 3 neurons)│   E1 → E2 → I1 ⊣ {E1,E2}
│  DN gates synapses          │   + adaptation
│  5-HT modulates τ           │   Output: r = [r_E1, r_E2, r_I1]
└─────────┬───────────────────┘
          │  r (firing rates)
          ▼
┌─────────────────────────────┐
│  MOTOR READOUT              │   joint_offsets = W_eff @ r[:2]
│  ctrl = home + offsets      │   (I1 column always zero)
└─────────────────────────────┘
```

### What each trainable parameter does

The velocity command `[vx, vy, omega]` is the true control signal. It controls the CPG through three learned linear projections (inner product + nonlinearity):

| Parameter | Shape | Formula | Output range | What it controls |
|-----------|-------|---------|-------------|-----------------|
| `w_dn`, `b_dn` | (3,), (1,) | `sigmoid(w_dn · cmd + b_dn)` | (0, 1) | **DN gate** — on/off & amplitude of the oscillator |
| `w_sht`, `b_sht` | (3,), (1,) | `softplus(w_sht · cmd + b_sht) + 0.3` | (0.3, ∞) | **Serotonin** — how fast the legs cycle |
| `W_delta` | (n_joints×2, 3) | `W_base + reshape(W_delta @ cmd, (n,2))` | unbounded | **Motor readout** — which joints, how much, what direction |

**Why sigmoid for DN?** Because DN multiplicatively gates the synapses: `dn * (W_rec @ r)`. If `dn > 1` it amplifies recurrent weights beyond tuned values and breaks the oscillator. If `dn < 0` it flips excitation to inhibition. Sigmoid keeps it in (0, 1).

**Why softplus + 0.3 for serotonin?** Serotonin divides the time constants: `τ_eff = τ / (0.3 + 0.7·sht)`. Negative sht would flip the dynamics. The +0.3 floor prevents zero frequency.

**DN vs W_eff for amplitude**: DN controls the amplitude of the *firing rates inside the CPG*. But `W_eff` controls the amplitude of the *motor output*. In practice, amplitude is better controlled through `W_eff` since it can scale each joint independently. DN could be hardcoded to 1.0 (always on) and the system still works — the real expressiveness is in `W_eff`.

### How the command flows through the system

```
[vx, vy, omega]
       │
       ├──→ w_dn · cmd + b_dn ──→ sigmoid ──→ dn ──→ gates CPG synapses
       │                                              (how big the oscillation)
       │
       ├──→ w_sht · cmd + b_sht ─→ softplus+0.3 → sht → scales CPG time constants
       │                                               (how fast the oscillation)
       │
       └──→ W_delta @ cmd ──→ reshape ──→ dW ──→ W_eff = W_base + dW
                                                    │
                                                    └──→ W_eff @ r[:2] → joint offsets
                                                         (which joints move, how much)
```

After training, for example:
- `w_sht ≈ [10, 10, 0]` → faster velocity = higher serotonin = faster leg cycling
- `w_dn ≈ [5, 5, 0]` → speed turns CPG on, zero velocity quiets it
- `W_delta[:,0]` (vx column) → forward gait readout pattern
- `W_delta[:,1]` (vy column) → lateral gait readout pattern
- `W_delta[:,2]` (omega column) → turning gait readout pattern

All initialized to zero — training discovers the mapping.

### How W_eff works

The readout matrix blends linearly with the command:

```
W_eff = W_base + vx · W_vx + vy · W_vy + omega · W_omega
```

Each velocity dimension has its own **potent vector matrix** stored as columns of `W_delta`:

| Component | Shape | What it does |
|-----------|-------|--------------|
| `W_base` | (n_joints, 2) | Hand-tuned readout (from MANC CPG), frozen |
| `W_vx` | (n_joints, 2) | How forward velocity reshapes the potent vectors |
| `W_vy` | (n_joints, 2) | How lateral velocity reshapes the potent vectors |
| `W_omega` | (n_joints, 2) | How rotation reshapes the potent vectors |

When `cmd = [0, 0, 0]`, the readout is exactly `W_base` — the original hand-tuned behavior.

### Rank constraint

Since only E1 and E2 drive motor output, `W_eff` is (n_joints, 2) — **rank 2**. All joint trajectories are linear combinations of two time-varying signals: `offsets(t) = w_E1 · r_E1(t) + w_E2 · r_E2(t)`. SVD analysis confirms this:

```
singular values: [1.0, 0.61, 7e-8, 4e-8]
                   ↑    ↑     ↑
                  E1   E2   noise
```

For a single arm (6 joints), rank 2 is sufficient. For a quadruped (12 joints), each leg has its own rank-2 readout, giving rank 8 overall — enough to independently control all four legs.

### Differentiability

The CPG dynamics are non-differentiable (fixed oscillator, no gradients through `r`). But the readout path is fully differentiable:

```
cmd → W_delta → W_eff → joint_offsets = W_eff @ r[:2]
       ^^^                                       ^^^
    has grad                                  detached
```

- `W_delta` (36 params for arm, 72 for quad): gets gradients directly through the readout
- `w_dn`, `b_dn`, `w_sht`, `b_sht` (8 params): modulate CPG internals, need evolutionary optimization or RL

### Files

| File | Purpose |
|------|---------|
| `velocity_cpg.py` | `CommandDecoder` + `MANC_CPG_Fixed` + `VelocityCPG` (arm) |
| `quadruped_cpg.py` | `QuadrupedDecoder` + `CoupledMANC_CPG` + `QuadrupedCPG` |
| `play_go1_cpg.py` | Go1 demo: auto-cycles gaits with increasing frequency |
| `play_velocity_cpg.py` | Arm demo with keyboard control |
| `test_velocity_cpg_quadruped.py` | 12-joint shape/gradient/rank tests |
| `cpg_arm.py` | Original standalone CPG demo (unchanged) |

---

## Quadruped Extension

For a robot dog (4 legs × 3 joints = 12 joints), a single CPG with 2 motor neurons would force all 12 joints into a rank-2 subspace — you can't independently phase the legs. The solution: **one CPG per leg**, coupled by phase interactions.

### Architecture: 4 coupled CPGs

```
              [vx, vy, omega]
                    │
            QuadrupedDecoder (~80 params)
        ┌───────┬───┴───┬───────┐
        ▼       ▼       ▼       ▼
     CPG_FR  CPG_FL  CPG_RR  CPG_RL      ← 4 × (E1, E2, I1)
        │       │       │       │
        └──── coupling C (4×4) ─┘         ← inter-leg phase lock
        │       │       │       │
    (3,2)   (3,2)   (3,2)   (3,2)        ← per-leg W_eff
        │       │       │       │
        ▼       ▼       ▼       ▼
      abd     abd     abd     abd
      hip     hip     hip     hip          ← 12 joints total
      knee    knee    knee    knee

FR = front-right, FL = front-left, RR = rear-right, RL = rear-left
```

### What changes vs the arm

| | Arm (1 CPG) | Quadruped (4 CPGs) |
|---|---|---|
| CPG instances | 1 | 4 (one per leg) |
| Motor neurons | 2 (E1, E2) | 8 (2 per leg) |
| Readout per CPG | W_eff (6×2) | W_eff (3×2) per leg |
| Motor rank | 2 | 8 |
| Command | [vx, vy, omega] | [vx, vy, omega] (same!) |
| New component | — | Phase coupling C (4×4) |

### Phase coupling defines gait

Inter-leg coupling adds a drive to each CPG's E1 based on other legs' E1 firing rates:

```
coupling_drive[leg_i] = k · Σ_j  C[i,j] · r_E1[leg_j]
```

Positive C = synchronize (in-phase), Negative C = alternate (anti-phase). This nudges each leg's oscillator based on where the other legs are in their cycle, locking them into a stable phase relationship.

Predefined coupling matrices for different gaits:

| Gait | FR-RL | FR-FL | FR-RR | Pattern | Verified correlation |
|------|-------|-------|-------|---------|---------------------|
| **Trot** | +1 (sync) | -1 (anti) | -1 (anti) | Diagonal pairs in sync | FR-RL: +1.00, FR-FL: -0.88 |
| **Bound** | -1 (anti) | +1 (sync) | -1 (anti) | Front pair vs hind pair | |
| **Walk** | -1 (anti) | 0 | -1 (anti) | Sequential activation | |

### Phase staggering initialization

To start legs at different phases, we run a single CPG to find its limit cycle, detect the period via E1 zero-crossings, then initialize each leg's state (x, a) at the appropriate phase offset:

- **Trot**: FR and RL at 0°, FL and RR at 180° (half period offset)
- The coupling then maintains these phase relationships during ongoing oscillation

### Learnable parameters for quadruped

| Component | Shape | Params | What it does |
|-----------|-------|--------|-------------|
| DN gate | (3,) + (1,) | 4 | cmd → on/off |
| Serotonin | (3,) + (1,) | 4 | cmd → frequency |
| W_delta per leg | (4, 6, 3) | 72 | cmd → 4 × (3 joints × 2 neurons) readout |
| **Total** | | **80** | |

Phase coupling C is currently fixed per gait (not learned). Could be made learnable (+12 params) for gait discovery.

### Go1 demo

Tested on Unitree Go1 (mujoco_menagerie model), clamped at standing height with gravity disabled. Auto-cycles through 3 gaits × 3 serotonin levels (0.3=slow, 1.5=medium, 5.0=fast):

```
trot slow → trot medium → trot fast → bound slow → ... → walk fast → repeat
```

The demo confirms visible gait differences: trot shows diagonal leg pairs alternating, bound shows front/hind pairs, and frequency clearly increases with serotonin.

---

## CPG + RL: Sensory Reflex for Real Locomotion

The CPG provides a **structured rhythmic prior** — a baseline gait. For real-world deployment, it is combined with a standard RL policy that learns sensory reflexes:

```
                    [vx, vy, omega]
                          │
                ┌─────────┴─────────┐
                ▼                     ▼
        CPG (~80 params)          RL policy (~200K params)
        fixed rhythm +             sensory reflex:
        learned readout            terrain, contacts, IMU,
        → baseline gait            stumble recovery
                │                     │
                └─────────┬───────────┘
                          ▼
                  joint_cmd = home + cpg_offsets + rl_corrections
```

### Why this helps

- **Without CPG**: RL starts from random noise, must discover that legs should move rhythmically at all — takes millions of steps
- **With CPG**: RL starts from a working gait, only learns corrections — converges much faster and output stays smooth

The CPG guarantees:
- **Rhythmicity** — joints always move in smooth cycles, RL can't break it
- **Gait structure** — phase coupling between legs is built in, not learned from scratch
- **Low-dimensional command** — RL only needs to output `[vx, vy, omega]` (3D) instead of 12 joint targets

The RL handles what the CPG can't:
- **Terrain adaptation** — adjust foot placement for slopes, stairs, obstacles
- **Balance recovery** — correct for pushes, slips, unexpected contacts
- **Contact timing** — fine-tune swing/stance transitions based on foot sensors
- **Asymmetric corrections** — compensate for payload, damage, uneven ground

This is the standard approach in sim-to-real locomotion (used in Isaac Lab and similar frameworks). The CPG is the "spinal cord" producing the basic rhythm; the RL policy is the "brain" adding task-specific corrections.

---

## References

- Azevedo, Lesser, Markowitz et al. (2024). *Connectomic reconstruction of a female Drosophila ventral nerve cord.* Nature.
- Pugliese et al. (2025). *Connectome simulations identify a core CPG circuit.* Faculty of Washington / Tuthill Lab.
- Kaufman, Churchland, Ryu & Shenoy (2014). *Cortical activity in the null space: permitting preparation without movement.* Nature Neuroscience.
- Churchland, Cunningham et al. (2012). *Neural population dynamics during reaching.* Nature.
- Matsuoka (1985). *Sustained oscillations generated by mutually inhibiting neurons with adaptation.* Biological Cybernetics.
- Büschges, Scholz & El Manira (2011). *New moves in motor control.* Current Biology.
