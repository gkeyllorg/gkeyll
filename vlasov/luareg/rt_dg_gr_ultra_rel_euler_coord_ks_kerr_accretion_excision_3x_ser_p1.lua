-- Stationary accretion of a stiff gas, p = e (gas_gamma = 2, sound speed 1), onto a Kerr black hole
-- of mass M = 1 and spin a = 0.9 at rest in the gas, in three dimensions, for the general
-- relativistic Euler equations of an ultra-relativistic gas, p = (gas_gamma - 1) e, with the DG
-- solver (3x, serendipity p1, 32^3 cells, positivity limiter, geometric source inside each stage)
-- and the Lax flux with the largest speed in the curved coordinates. Irrotational flow of this gas
-- has a velocity potential that obeys the wave equation, and the stationary solution regular at the
-- horizon is exact (C. Petrich, S. Shapiro and S. Teukolsky (1988), "Accretion onto a moving black
-- hole: an exact solution", Physical Review Letters 60 (18): 1781-1784, for a hole at rest), with
-- energy density e_inf = 1 far from the hole: the state of gkyl_gr_stationary for this flow
-- (GKYL_GR_STATIONARY_PETRICH_SHAPIRO_TEUKOLSKY). The hole is at the centre of the box [-5, 5]^3 in
-- Cartesian Kerr-Schild coordinates; the cells whose centre lies inside of its outer horizon are
-- excised (spacetime.use_excision): they stay empty, and their surface, the faces between a live
-- cell and an excised one, is a copy boundary (bc_excision), so that the gas leaves through it. The
-- edges of the box hold the exact state (fixed function); to t = 10. The state is sqrt(gamma) [E,
-- S_x, S_y, S_z], momentum index down. Variant of
-- rt_dg_gr_ultra_rel_euler_coord_ks_kerr_accretion_excision_tetrad_3x with the other Riemann
-- solver; DG twin of moments/creg/rt_gr_ultra_rel_coord_ks_kerr_accretion_3x.c. Figures of merit
-- (315 steps): the 544 excised cells are zero at the end; at t = 10 the L1 difference between the
-- cell averages and those of the start, the exact state, over the L1 norm of the latter, is 2.8e-2,
-- 4.9e-2 (sqrt(gamma) E and the three components of sqrt(gamma) S).

local Vlasov = G0.Vlasov
local GRUltraRelEuler = G0.Vlasov.Eq.GRUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 2.0 -- Adiabatic index (stiff gas, p = e).
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.9 -- Black-hole spin parameter a = J / M.
e_inf = 1.0 -- Rest-frame energy density far from the hole.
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

-- Fluid equations.
eqn = GRUltraRelEuler.new { gasGamma = gas_gamma, rpType = "lax" }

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

  -- Fluid.
  gr_ultra_rel_euler = Vlasov.FluidSpecies.new {
    equation = eqn,
    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.PetrichShapiroTeukolsky,
      energyInf = e_inf,
    },
    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (y-direction).
    bcz = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (z-direction).
    bcExcision = G0.SpeciesBc.bcCopy, -- Boundary condition of the surface of the excised cells.
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
