-- Static atmosphere between two walls outside the horizon for the general relativistic Euler
-- equations of an ideal gas, p = K rho^gas_gamma along the flow, gas_gamma = 5/3, with the
-- finite-volume solver (1x, geometric source in two half steps around the hyperbolic update) and
-- HLLC in the locally flat frame of each face, on the slab through the x axis of a Schwarzschild
-- hole of mass M = 1 in isotropic coordinates (the metric of the axis, independent of y and z: with
-- psi = 1 + M/(2x), alpha = (1 - M/(2x))/psi, no shift, gamma_ij = psi^4 delta_ij; the areal radius
-- is r = x psi^2). The gas is at rest with respect to the static observers (u^i = 0, v^x = 0) with
-- h sqrt(1 - 2M/r) uniform and p = K rho^gas_gamma; rho = 1, p = 0.1 at r = 10. It is the
-- hydrostatic state of gkyl_gr_stationary (GKYL_GR_STATIONARY_HYDROSTATIC). Domain from r = 3 to r
-- = 10 (x from 1.866 to 8.972), 64 cells, both edges reflecting: walls at rest in the coordinates
-- and with the Eulerian observers, to t = 20. The state is sqrt(gamma) [D, S_x, S_y, S_z, tau],
-- momentum index down. Variant of rt_gr_euler_isotropic_atmosphere_tetrad with walls in place of
-- the held edges; finite-volume twin, with HLLC, of
-- vlasov/creg/rt_dg_gr_euler_isotropic_atmosphere_wall_1x.c. Twin of
-- rt_gr_euler_kerr_schild_atmosphere_wall_tetrad (Kerr-Schild coordinates). Figures of merit (64
-- cells, to t = 20): the L1 differences of the cell averages from the exact ones, over the L1 norm
-- of the exact D, are 8.57e-3 for D, 6.80e-3 for S_x (zero in the exact state) and 5.51e-3 for tau.
-- The sum of the cell averages of D changes by less than 1e-14 of itself.

local Moments = G0.Moments
local GREuler = G0.Moments.Eq.GREuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
r_lo = 3.0 -- Areal radius of the lower edge.
r_up = 10.0 -- Areal radius of the upper edge.
-- Edges: the isotropic radius of the areal radius r, (r - M + sqrt(r (r - 2 M))) / 2.
x_lo = 0.5 * (r_lo - mass_bh + math.sqrt(r_lo * (r_lo - 2.0 * mass_bh))) -- Lower edge.
x_up = 0.5 * (r_up - mass_bh + math.sqrt(r_up * (r_up - 2.0 * mass_bh))) -- Upper edge.
rho_up = 1.0 -- Rest-mass density at the upper edge.
p_up = 0.1 -- Pressure at the upper edge.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
cfl_frac = 0.9 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
-- Geometry: Schwarzschild in isotropic coordinates.
gr_euler = GREuler.new {
  gasGamma = gas_gamma,
  rpType = "hllc"
}

momentApp = Moments.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { x_lo },
  upper = { x_up },
  cells = { Nx },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Spacetime.
  spacetime = Moments.Spacetime.new {
    metric = Moments.Spacetime.BlackHole.new { mass = mass_bh, spin = 0.0, posX = 0.0, posY = 0.0, posZ = 0.0, coordinates = "isotropic" },
  },

  -- Fluid.
  gr_euler = Moments.Species.new {
    equation = gr_euler,

    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.Hydrostatic,
      refPoint = { x_up },
      refDensity = rho_up,
      refPressure = p_up,
    },

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } }, -- Lower and upper boundary conditions (x-direction).
  },
}

-- Run application.
momentApp:run()
