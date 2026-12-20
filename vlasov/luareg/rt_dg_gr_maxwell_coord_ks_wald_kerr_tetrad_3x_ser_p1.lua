-- Wald's stationary magnetosphere of a Kerr black hole with the general-relativistic Maxwell solver
-- (3x). Cartesian Kerr-Schild geometry of a spacetime object with M = 1 and a = 0.95 M; the field A
-- = (B_0/2) (psi + 2 a eta) of the axial and time Killing vectors psi and eta, uniform with B_0 = 1
-- along z at infinity, is an exact stationary vacuum solution, the Wald state of gkyl_gr_stationary
-- (GKYL_GR_STATIONARY_WALD; Wald 1974). The box lies off the axis of the hole, outside the ring
-- singularity, with its inner part inside the horizon, and fixed-function conditions hold the
-- solution on all faces. Advanced for five time units, the field must remain stationary. Upwind
-- flux of the Riemann problem in the locally flat frame of each face; variant of
-- rt_dg_gr_maxwell_coord_ks_wald_kerr_3x with the other Riemann solver. Over five time units the
-- field changes by 2.3e-3 in the relative L2 norm and the field energy by 5.6e-4.
local Vlasov = G0.Vlasov

epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.95 -- Black-hole spin parameter a/M.
B_0 = 1.0 -- Asymptotic magnetic field strength.

Nx = 16 -- Cell count (x-direction).
Ny = 16 -- Cell count (y-direction).
Nz = 16 -- Cell count (z-direction).
x_lo = 1.5 * mass_bh -- Lower edge (x-direction).
x_up = 5.5 * mass_bh -- Upper edge (x-direction).
y_lo = -2.0 * mass_bh -- Lower edge (y-direction).
y_up = 2.0 * mass_bh -- Upper edge (y-direction).
z_lo = -2.0 * mass_bh -- Lower edge (z-direction).
z_up = 2.0 * mass_bh -- Upper edge (z-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 5.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Geometry: Kerr in Cartesian Kerr-Schild coordinates.
spacetime = Vlasov.Spacetime.new { metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh } }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { x_lo, y_lo, z_lo },
  upper = { x_up, y_up, z_up },
  cells = { Nx, Ny, Nz },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  spacetime = spacetime,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- z-direction.
    },
  },

  -- Field (GR Maxwell, D and B).
  field = Vlasov.Field.new {
    fieldID = G0.FieldModel.GR,
    rpType = G0.MaxwellRP.Roe,
    upwindTau = 1.0,
    epsilon0 = epsilon0, mu0 = mu0,
    elcErrorSpeedFactor = 1.0, -- chi = c*elcErrorSpeedFactor = 1.
    mgnErrorSpeedFactor = 1.0, -- gamma = c*mgnErrorSpeedFactor = 1.
    K_phi = 1.0, -- Damping constant (electric field).
    K_psi = 1.0, -- Damping constant (magnetic field).

    -- Initial conditions: a stationary state.
    stationary = { state = G0.Stationary.Wald, fieldInf = B_0 },

    bcx = { lower = { type = G0.FieldBc.bcFixedFunc }, upper = { type = G0.FieldBc.bcFixedFunc } },
    bcy = { lower = { type = G0.FieldBc.bcFixedFunc }, upper = { type = G0.FieldBc.bcFixedFunc } },
    bcz = { lower = { type = G0.FieldBc.bcFixedFunc }, upper = { type = G0.FieldBc.bcFixedFunc } },
  }
}

vlasovApp:run()
