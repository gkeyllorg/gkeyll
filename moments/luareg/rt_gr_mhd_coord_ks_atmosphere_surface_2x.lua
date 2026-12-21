-- Static atmosphere held up by a perfectly conducting reflecting surface around a Schwarzschild
-- black hole of mass M = 1, for general relativistic ideal MHD of an ideal gas, gas_gamma = 5/3,
-- with the finite-volume solver (2x, the plane z = 0, geometric source in two half steps around the
-- hyperbolic update), HLLD in the locally flat frame of each face and GLM cleaning (c_h set each
-- step, no damping) (cfl_frac 0.7, see gkyl_wv_mhd.h), in Cartesian Kerr-Schild coordinates. The
-- cells whose centre lies within the areal radius r = 3 are excised, and the faces between an
-- excised and a live cell are walls at rest in the coordinates (reflecting excision: the excised side
-- is the image of the live side in the wall): the faces of the surface move at up to 2 M / r = 0.67
-- of the speed of light with respect to the Eulerian observers (the shift), and the gas at rest
-- with the surface moves with them. The gas is at rest with respect to the static observers with
-- uniform specific entropy, without field, the hydrostatic state of gkyl_gr_stationary
-- (GKYL_GR_STATIONARY_HYDROSTATIC), rho = 1 and p = 0.1 at r = 10 on the x axis; the outer edges
-- hold it (fixed function), to t = 20. The state is sqrt(gamma) [D, S_x, S_y, S_z, tau, B^x, B^y,
-- B^z, psi], momentum index down, field index up. GR MHD twin of
-- rt_gr_euler_coord_ks_atmosphere_surface_2x. Figures of merit (64 x 64 cells, 87 steps, over the
-- live cells): at t = 20 the L1 differences of the cell averages from those of the initial state,
-- over the L1 norm of the initial D, are 2.29e-2 for D, 7.52e-2 for S_x and S_y together and
-- 2.90e-2 for tau; the sum of the cell averages of D changes by -7.6e-3 of itself, and the field
-- and psi stay 0 (rt_gr_euler_coord_ks_atmosphere_surface_2x: 3.39e-2, 1.25e-1, 4.63e-2 and -4.9e-3
-- in 31 steps; the change of the mass at the walls grows with the number of steps, as in the 1D
-- wall tests). Lua twin of creg/rt_gr_mhd_coord_ks_atmosphere_surface_2x.c.

local Moments = G0.Moments
local GRMHD = G0.Moments.Eq.GRMHD

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
x_surf = 3.0 -- Coordinate radius of the reflecting surface.
x_up = 10.0 -- Half width of the domain.
rho_up = 1.0 -- Rest-mass density at (x_up, 0).
p_up = 0.1 -- Pressure at (x_up, 0).

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Ny = 64 -- Cell count (y-direction).
cfl_frac = 0.7 -- CFL coefficient (at most 0.7 with GLM in 2D, see gkyl_wv_mhd.h).

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations: GLM cleaning (c_h set each step, no damping); the excision surface is a
-- perfectly conducting reflecting wall.
gr_mhd = GRMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = "hlld",
  divergenceConstraint = G0.DivB.GLM,
  glmAlpha = 0.0,
  bcExcision = G0.SpeciesBc.bcReflect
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

  -- Spacetime: Schwarzschild in Cartesian Kerr-Schild coordinates, excised within the surface.
  spacetime = Moments.Spacetime.new {
    metric = Moments.Spacetime.BlackHole.new {
      mass = mass_bh, spin = 0.0, coordinates = "kerr-schild", excisionRadius = x_surf,
    },
    excision = true, -- Excise the cells in the excision region of the spacetime.
  },

  -- Fluid.
  gr_mhd = Moments.Species.new {
    equation = gr_mhd,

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
