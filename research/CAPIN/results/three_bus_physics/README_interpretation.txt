CAPIN Stage 2 — Notes and interpretation

Solved resistive circuit:
  R12=2 ohm, R23=2 ohm, R13=4 ohm
  Bus potentials: [10, 6, 2] V
  Branch currents (orientation 1->2, 2->3, 1->3): [2, 2, 2] A
  External injections (positive into network): [4, 0, -4] A
  Branch losses = 8 + 8 + 16 = 32 W
  Source power = 10*4 + 6*0 + 2*(-4) = 32 W

Deliberate violation: measured I12=3 A but all bus potentials,
other branch currents, and injections remain unchanged.
  True max KCL mismatch = 1 A
  True max branch Ohm mismatch = 2 V
  True absolute power mismatch = 10 W

The CAPIN outputs have different mathematical meanings:
  CAPIN's 'kirchhoff_current' is magnitude current sum / sum magnitudes,
  computed WITHIN each relay, with no incidence matrix or injection vector.
  CAPIN's 'power_balance' is dispersion of relay VI products, NOT a
  physical conservation-of-energy residual.
  CAPIN's Ohm formula uses |V|-|I||Z|; it can be physically appropriate
  for a verified voltage-drop/current/impedance channel relationship.

Critical: The two sensor interpretations in this test are HYPOTHETICAL.
  'branch_drop': synthetic R#-PM1:V is |Vfrom - Vto| for each branch.
  'bus_voltage': synthetic R#-PM1:V is the sending-end voltage magnitude.
  The original dataset's PM and PA measurements may have different
  semantics. This does NOT validate the source dataset channel mappings,
  and it is NOT a simulation of an actual three-phase AC power grid.

This is not a trained intrusion-detection accuracy experiment. It checks
whether particular engineered feature values correspond to the physical
laws under explicit controlled assumptions.

Observations:
REFERENCE PASS: baseline and +5 V common shift satisfy all three physical laws.
REFERENCE PASS: I12=3 A creates 1 A KCL, 2 V Ohm, and 10 W power errors.
CAPIN: current-sum KCL proxy remains ~1.0000 for valid AND corrupted readings.
CAPIN: branch-drop interpretation gives zero Ohm proxy on the valid network.
CAPIN: a valid network still has a nonzero 'power balance' dispersion proxy.
CAPIN: in this example, power dispersion DECREASES when I12 is corrupted.
CAPIN: using bus voltage instead of branch drop gives nonzero Ohm residual even when valid.
CAPIN: under bus-voltage encoding the Ohm proxy DECREASES when I12 is corrupted.
