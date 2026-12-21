-- Stationary supersonic inflow of a charged electron-positron plasma through the horizon, with
-- two general relativistic Euler fluids coupled to the general relativistic Maxwell equations
-- (1x, c = 1), on the slab through the x axis of a Schwarzschild hole of mass M = 1 in Cartesian
-- Kerr-Schild coordinates: the flow of rt_gr_euler_coord_ks_inflow.c (gkyl_gr_stationary,
-- GKYL_GR_STATIONARY_SLAB_INFLOW) for each species, with the field sqrt(gamma) B^x = 1 along it.
-- The species fall together, so there is neither charge nor current, and the solution stays that
-- of a neutral fluid whatever the charge: here +/- 100 per unit mass, a plasma frequency far
-- beyond the time step (omega_p dt above 10). The forces and the currents are taken in the
-- orthonormal frame of the Eulerian observer (gkyl_gr_fluid_em_source); with the current of the
-- charge density that moves with the flow in that solve, round-off of the electric field would
-- grow by many orders on the way in, so that part is taken as the convection of the field
-- (gkyl_bulk_convect_field). The step is the symmetric sequence of the finite-volume solver with
-- one implicit fluid-Maxwell source step in the middle of the transport (sourceSplit =
-- G0.SourceSplit.Middle).
--
-- Figures of merit (64 cells, 80 steps, to t = 20): |sqrt(gamma) D^i| stays below 3e-16, the
-- change of B^x below 5e-16, and the difference of the species below 7e-16. The cell averages of
-- D, S_x and tau of each species differ from the initial, exact ones by 2.7e-3, 2.7e-3 and 2.0e-3
-- in L1, relative to the L1 norm of the exact ones.

local Moments = G0.Moments
local GREuler = G0.Moments.Eq.GREuler
local GRMaxwell = G0.Moments.Eq.GRMaxwell

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
x_lo = 1.0 -- Lower edge (inside the horizon).
x_up = 10.0 -- Upper edge (inflow).
rho_up = 1.0 -- Rest-mass density at the upper edge.
p_up = 0.05 -- Pressure at the upper edge.
ux_up = -0.4 -- Four-velocity u^x at the upper edge.
charge = 100.0 -- Charge of the positrons (of unit mass).
B0 = 1.0 -- Field sqrt(gamma) B^x.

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
-- Geometry: Schwarzschild in Cartesian Kerr-Schild coordinates.
gr_euler = GREuler.new {
  gasGamma = gas_gamma,
  rpType = "lax"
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
  sourceSplit = G0.SourceSplit.Middle, -- One source step in the middle of the transport.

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
    metric = Moments.Spacetime.BlackHole.new { mass = mass_bh, spin = 0.0, posX = 0.0, posY = 0.0, posZ = 0.0 },
  },

  -- Electrons.
  elc = Moments.Species.new {
    charge = -charge, mass = 1.0,
    equation = gr_euler,

    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.SlabInflow,
      refPoint = { x_up },
      refDensity = rho_up,
      refPressure = p_up,
      refVelocity = ux_up,
    },

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (x-direction).
  },

  -- Positrons.
  pos = Moments.Species.new {
    charge = charge, mass = 1.0,
    equation = gr_euler,

    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.SlabInflow,
      refPoint = { x_up },
      refDensity = rho_up,
      refPressure = p_up,
      refVelocity = ux_up,
    },

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (x-direction).
  },

  -- Field: sqrt(gamma) [D^i, B^i, phi, psi].
  field = Moments.Species.new {
    equation = GRMaxwell.new { mgnErrorSpeedFactor = 1.0, rpType = "roe" },

    -- Initial conditions function.
    init = function (t, xn)
      return 0.0, 0.0, 0.0, B0, 0.0, 0.0, 0.0, 0.0
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Lower and upper boundary conditions (x-direction).
  },
}

-- Run application.
momentApp:run()
