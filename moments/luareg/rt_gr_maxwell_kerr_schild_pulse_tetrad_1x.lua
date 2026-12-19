-- Ingoing electromagnetic pulse on the x axis of a Schwarzschild black hole in Cartesian
-- Kerr-Schild coordinates, with the finite-volume general-relativistic Maxwell equations solved
-- in the frame of each face (1x). On the axis gamma_xx = 1 + 2 M/x, beta^x = 2 M/(x + 2 M) and
-- alpha = (1 + 2 M/x)^(-1/2), so the ingoing characteristic sqrt(gamma) (D^y - B^z) moves at
-- exactly -1: a pulse with sqrt(gamma) D^y = -sqrt(gamma) B^z = F(x)/2 is F(x + t)/2 at time t.
-- The pulse starts at x = 7 M and is centred on the horizon x = 2 M at the end. The state is
-- sqrt(gamma) (D, B, phi, psi). Upwind flux of the Riemann problem in the frame of each face.
-- Finite-volume twin of rt_dg_gr_maxwell_kerr_schild_pulse_tetrad_1x. At t = 5 the relative L2 error of the
-- cell averages of sqrt(gamma) D^y (and of sqrt(gamma) B^z) against those of F(x + t)/2 is 1.4e-4,
-- and the outgoing characteristic sqrt(gamma) (D^y + B^z) stays zero.

local Moments = G0.Moments
local GRMaxwell = G0.Moments.Eq.GRMaxwell

-- Physical constants (using normalized code units).
mass_bh = 1.0 -- Black-hole mass.
x_pulse = 7.0 * mass_bh -- Initial centre of the pulse.
width = 0.4 * mass_bh -- Width of the pulse.
e_fact = 1.0 -- Speed of the electric correction potential.
b_fact = 1.0 -- Speed of the magnetic correction potential.

-- Simulation parameters.
Nx = 1024 -- Cell count.
x_lo = 0.25 * mass_bh -- Lower edge (inside the horizon).
x_up = 10.0 * mass_bh -- Upper edge.
cfl_frac = 0.95 -- CFL coefficient.

t_end = 5.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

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
    metric = Moments.Spacetime.BlackHole.new {
      mass = mass_bh,
      spin = 0.0,
      posX = 0.0,
      posY = 0.0,
      posZ = 0.0
    },
  },

  -- Field.
  field = Moments.Species.new {
    equation = GRMaxwell.new {
      elcErrorSpeedFactor = e_fact,
      mgnErrorSpeedFactor = b_fact,
      rpType = "roe"
    },

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- sqrt(gamma) D^y = -sqrt(gamma) B^z = F/2.
      local arg = (x - x_pulse) / width
      local pulse = math.exp(-0.5 * arg * arg)

      return 0.0, 0.5 * pulse, 0.0, 0.0, 0.0, -0.5 * pulse, 0.0, 0.0
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (x-direction).
  }
}

-- Run application.
momentApp:run()
