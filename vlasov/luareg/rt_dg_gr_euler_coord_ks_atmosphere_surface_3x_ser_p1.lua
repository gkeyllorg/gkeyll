-- Static atmosphere held up by a reflecting surface around a Schwarzschild black hole of mass M =
-- 1, in three dimensions, for the general relativistic Euler equations of an ideal gas, gas_gamma =
-- 5/3, with the DG solver (3x, serendipity p1, 32^3 cells, positivity limiter, geometric source
-- inside each stage) and the Lax flux with the largest speed in the curved coordinates. The gas is
-- at rest with respect to the static observers with uniform specific entropy: h sqrt(-g_tt) is
-- uniform, h the specific enthalpy, with rho = 1 and p = 0.1 at r = 6 on the x axis, the
-- hydrostatic state of gkyl_gr_stationary (GKYL_GR_STATIONARY_HYDROSTATIC). The faces of the
-- surface move at up to 2 M / r = 0.67 of the speed of light with respect to the Eulerian observers
-- (the shift), and the gas at rest with the surface moves with them. The hole is at the centre of
-- the box [-6, 6]^3 in Cartesian Kerr-Schild coordinates; the cells whose centre lies within the
-- Kerr-Schild radius r = 3, the surface, are excised (spacetime.use_excision): they stay empty, and
-- their surface, the faces between a live cell and an excised one, is a reflecting wall at rest in
-- the coordinates (bc_excision). The edges of the box hold the exact state (fixed function); to t =
-- 10. The state is sqrt(gamma) [D, S_x, S_y, S_z, tau], momentum index down. Variant of
-- rt_dg_gr_euler_coord_ks_atmosphere_surface_tetrad_3x with the other Riemann solver; DG twin of
-- moments/creg/rt_gr_euler_coord_ks_atmosphere_surface_3x.c. Figures of merit (93 steps): the 2176
-- excised cells are zero at the end; at t = 10 the L1 difference between the cell averages and
-- those of the start, the exact state, over the L1 norm of the latter, is 2.8e-3, 4.9e-3, 3.0e-3
-- (sqrt(gamma) D, the three components of sqrt(gamma) S over the norm of sqrt(gamma) D, and
-- sqrt(gamma) tau).

local Vlasov = G0.Vlasov
local GREuler = G0.Vlasov.Eq.GREuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.0 -- Black-hole spin parameter a = J / M.
r_surf = 3.0 -- Kerr-Schild radius of the reflecting surface.
x_up = 6.0 -- Half width of the box.
rho_up = 1.0 -- Rest-mass density at (x_up, 0, 0).
p_up = 0.1 -- Pressure at (x_up, 0, 0).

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
eqn = GREuler.new { gasGamma = gas_gamma, rpType = "lax" }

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

  -- Spacetime: a black hole in Cartesian Kerr-Schild coordinates, excised within the surface.
  spacetime = Vlasov.Spacetime.new {
    metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh, excisionRadius = r_surf },
    excision = true, -- Excise the cells in the excision region of the spacetime.
  },

  -- Fluid.
  gr_euler = Vlasov.FluidSpecies.new {
    equation = eqn,
    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.Hydrostatic,
      refPoint = { x_up, 0.0, 0.0 },
      refDensity = rho_up,
      refPressure = p_up,
    },
    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (y-direction).
    bcz = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (z-direction).
    bcExcision = G0.SpeciesBc.bcReflect, -- Boundary condition of the surface of the excised cells.
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
