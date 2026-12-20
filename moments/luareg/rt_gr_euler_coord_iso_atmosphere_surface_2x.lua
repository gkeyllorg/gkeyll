-- Static atmosphere held up by a reflecting surface around a Schwarzschild black hole of mass M =
-- 1, for the general relativistic Euler equations of an ideal gas, gas_gamma = 5/3, with the
-- finite-volume solver (2x, the plane z = 0, geometric source in two half steps around the
-- hyperbolic update) and HLLC in the locally flat frame of each face, in isotropic coordinates (the
-- areal radius is r = rho (1 + M / (2 rho))^2, rho the coordinate radius). The cells whose centre
-- lies within the areal radius r = 3 are excised, and the faces between an excised and a live cell
-- are reflecting walls at rest in the coordinates (excision_is_wall: the excised side is the image
-- of the live side in the wall): the surface is at rest with the Eulerian observers (no shift). The
-- gas is at rest with respect to the static observers with uniform specific entropy, the
-- hydrostatic state of gkyl_gr_stationary (GKYL_GR_STATIONARY_HYDROSTATIC), rho = 1 and p = 0.1 at
-- r = 10 on the x axis; the outer edges hold it (fixed function), to t = 20. The state is
-- sqrt(gamma) [D, S_x, S_y, S_z, tau], momentum index down. Figures of merit (64 x 64 cells, 24
-- steps, over the live cells): at t = 20 the L1 differences of the cell averages from those of the
-- initial state, over the L1 norm of the initial D, are 1.51e-2 for D, 4.23e-2 for S_x and S_y
-- together and 8.45e-3 for tau; the sum of the cell averages of D changes by 3.2e-3 of itself.

local Moments = G0.Moments
local GREuler = G0.Moments.Eq.GREuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
-- Coordinate radii of the areal radii 3 (the surface) and 10 (the edges on the axes): the
-- isotropic radius of r is (r - M + sqrt(r (r - 2 M))) / 2.
x_surf = 0.5 * (3.0 - mass_bh + math.sqrt(3.0 * (3.0 - 2.0 * mass_bh)))
x_up = 0.5 * (10.0 - mass_bh + math.sqrt(10.0 * (10.0 - 2.0 * mass_bh)))
rho_up = 1.0 -- Rest-mass density at (x_up, 0).
p_up = 0.1 -- Pressure at (x_up, 0).

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Ny = 64 -- Cell count (y-direction).
cfl_frac = 0.9 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations: the excision surface is a reflecting wall.
gr_euler = GREuler.new {
  gasGamma = gas_gamma,
  rpType = "hllc",
  excisionWall = true,
}

momentApp = Moments.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -x_up, -x_up },
  upper = { x_up, x_up },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).

  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Spacetime: Schwarzschild in isotropic coordinates, excised within the surface.
  spacetime = Moments.Spacetime.new {
    metric = Moments.Spacetime.BlackHole.new {
      mass = mass_bh, spin = 0.0, coordinates = "isotropic", excisionRadius = x_surf,
    },
    excision = true, -- Excise the cells in the excision region of the spacetime.
  },

  -- Fluid.
  gr_euler = Moments.Species.new {
    equation = gr_euler,

    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.Hydrostatic,
      refPoint = { x_up, 0.0 },
      refDensity = rho_up,
      refPressure = p_up,
    },

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (y-direction).
  },
}

-- Run application.
momentApp:run()
