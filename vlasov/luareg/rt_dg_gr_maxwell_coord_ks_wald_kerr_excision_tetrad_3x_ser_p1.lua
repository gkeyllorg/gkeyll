-- Wald's stationary magnetosphere of a Kerr black hole of mass M = 1 and spin a = 0.9, in three
-- dimensions, for the general relativistic Maxwell equations, with the DG solver (3x, serendipity
-- p1, 32^3 cells, geometric source terms of the correction potentials) and the upwind flux of the
-- Riemann problem in the locally flat frame of each face. The field A = (B_0/2) (psi + 2 a eta) of
-- the axial and time Killing vectors psi and eta, uniform with B_0 = 1 along z at infinity, is an
-- exact stationary vacuum solution (R. M. Wald (1974), "Black hole in a uniform magnetic field",
-- Physical Review D 10 (6): 1680): the Wald state of gkyl_gr_stationary (GKYL_GR_STATIONARY_WALD).
-- The hole is at the centre of the box [-5, 5]^3 in Cartesian Kerr-Schild coordinates; the cells
-- whose centre lies inside of its outer horizon are excised (spacetime.use_excision): their
-- surface, the faces between a live cell and an excised one, is a fixed-function boundary
-- (bc_excision): the excised cells across those faces hold the exact field, and the others stay
-- empty. The edges of the box hold the exact field (fixed function); to t = 10. The state is
-- sqrt(gamma) (D, B, phi, psi). Variant of rt_dg_gr_maxwell_coord_ks_wald_kerr_excision_3x with the
-- other Riemann solver; DG twin of moments/creg/rt_gr_maxwell_coord_ks_wald_kerr_tetrad_3x.c.
-- Figures of merit (320 steps): of the 544 excised cells, the 248 across the faces of the surface
-- hold the exact field at the end, to round-off, and the others are zero; at t = 10 the L1
-- difference between the cell averages and those of the start, the exact state, over the L1 norm of
-- the latter, is 7.7e-4, 3.0e-4 (the three components of sqrt(gamma) D and those of sqrt(gamma) B).

local Vlasov = G0.Vlasov

-- Physical constants (using normalized code units, c = 1).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.9 -- Black-hole spin parameter a = J / M.
B_0 = 1.0 -- Magnetic field far from the hole.
x_up = 5.0 -- Half width of the box.

-- Simulation parameters.
Nx = 32 -- Cell count (x-direction).
Ny = 32 -- Cell count (y-direction).
Nz = 32 -- Cell count (z-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
t_end = 10.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

vlasovApp = Vlasov.App.new {
  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -x_up, -x_up, -x_up },
  upper = { x_up, x_up, x_up },
  cells = { Nx, Ny, Nz },
  cflFrac = cfl_frac,
  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- z-direction.
    },
  },

  -- Spacetime: a black hole in Cartesian Kerr-Schild coordinates.
  spacetime = Vlasov.Spacetime.new {
    metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh },
    excision = true, -- Excise the cells in the excision region of the spacetime.
  },

  -- Field (GR Maxwell, D and B).
  field = Vlasov.Field.new {
    fieldID = G0.FieldModel.GR,
    epsilon0 = epsilon0, mu0 = mu0,
    elcErrorSpeedFactor = 1.0, -- chi = c*elcErrorSpeedFactor = 1.
    mgnErrorSpeedFactor = 1.0, -- gamma = c*mgnErrorSpeedFactor = 1.
    rpType = G0.MaxwellRP.Roe,
    upwindTau = 1.0,
    -- Initial conditions: a stationary state.
    stationary = { state = G0.Stationary.Wald, fieldInf = B_0 },
    bcx = { lower = { type = G0.FieldBc.bcFixedFunc }, upper = { type = G0.FieldBc.bcFixedFunc } }, -- The edges hold the exact state (x-direction).
    bcy = { lower = { type = G0.FieldBc.bcFixedFunc }, upper = { type = G0.FieldBc.bcFixedFunc } }, -- The edges hold the exact state (y-direction).
    bcz = { lower = { type = G0.FieldBc.bcFixedFunc }, upper = { type = G0.FieldBc.bcFixedFunc } }, -- The edges hold the exact state (z-direction).
    bcExcision = G0.FieldBc.bcFixedFunc, -- Boundary condition of the surface of the excised cells.
  },
}

-- Run application.
vlasovApp:run()
