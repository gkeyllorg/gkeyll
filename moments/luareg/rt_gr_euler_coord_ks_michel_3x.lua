-- Michel's transonic accretion onto a Schwarzschild black hole of mass M = 1, in three dimensions,
-- for the general relativistic Euler equations of an ideal gas, gas_gamma = 5/3, with the
-- finite-volume solver (3x, 64^3 cells) and the Lax flux with the largest speed in the curved
-- coordinates. Stationary spherical flow conserves r^2 rho u^r and h u_t, with p = K rho^gas_gamma;
-- the sonic point is at r = 20 with rest-mass density 1, outside of the box, so that the flow is
-- supersonic in it: the Michel state of gkyl_gr_stationary (GKYL_GR_STATIONARY_MICHEL). The hole is
-- at the centre of the box [-5, 5]^3 in Cartesian Kerr-Schild coordinates; the cells whose centre
-- lies inside of its outer horizon are excised (spacetime.use_excision): they stay empty, and their
-- surface, the faces between a live cell and an excised one, is a copy boundary (excision_bc of the
-- equation object), so that the gas leaves through it. The edges of the box hold the exact state
-- (fixed function); to t = 10. The state is sqrt(gamma) [D, S_x, S_y, S_z, tau], momentum index
-- down. Variant of rt_gr_euler_coord_ks_michel_tetrad_3x with the other Riemann solver;
-- finite-volume twin of vlasov/creg/rt_dg_gr_euler_coord_ks_michel_excision_3x.c. Figures of merit
-- (27 steps): the 8744 excised cells are zero at the end; at t = 10 the L1 difference between the
-- cell averages and those of the start, the exact state, over the L1 norm of the latter, is 7.9e-3,
-- 4.2e-2, 2.2e-2 (sqrt(gamma) D, the three components of sqrt(gamma) S and sqrt(gamma) tau).

local Moments = G0.Moments
local GREuler = G0.Moments.Eq.GREuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.0 -- Black-hole spin parameter a = J / M.
r_sonic = 20.0 -- Sonic radius.
rho_sonic = 1.0 -- Rest-mass density at the sonic radius.
x_up = 5.0 -- Half width of the box.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Ny = 64 -- Cell count (y-direction).
Nz = 64 -- Cell count (z-direction).
cfl_frac = 0.9 -- CFL coefficient.
t_end = 10.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
eqn = GREuler.new {
  gasGamma = gas_gamma,
  rpType = "lax",
  bcExcision = G0.SpeciesBc.bcCopy, -- Boundary condition of the surface of the excised cells.
}

momentApp = Moments.App.new {
  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -x_up, -x_up, -x_up },
  upper = { x_up, x_up, x_up },
  cells = { Nx, Ny, Nz },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- z-direction.
    },
  },

  -- Spacetime: a black hole in Cartesian Kerr-Schild coordinates.
  spacetime = Moments.Spacetime.new {
    metric = Moments.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh },
    excision = true, -- Excise the cells in the excision region of the spacetime.
  },

  -- Fluid.
  gr_euler = Moments.Species.new {
    equation = eqn,
    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.Michel,
      sonicRadius = r_sonic,
      refDensity = rho_sonic,
    },
    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (y-direction).
    bcz = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (z-direction).
  },
}

-- Run application.
momentApp:run()
