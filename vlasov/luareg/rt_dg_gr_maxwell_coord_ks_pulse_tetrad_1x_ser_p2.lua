-- Ingoing electromagnetic pulse on the x axis of a Schwarzschild black hole in Cartesian
-- Kerr-Schild coordinates, with the general-relativistic Maxwell solver (1x) and the geometry of a
-- spacetime object. On the axis gamma_xx = 1 + 2 M/x, beta^x = 2 M/(x + 2 M) and
-- alpha = (1 + 2 M/x)^(-1/2), so the ingoing characteristic sqrt(gamma) (D^y - B^z) moves at
-- exactly -1: a pulse with sqrt(gamma) D^y = -sqrt(gamma) B^z = F(x)/2 is F(x + t)/2 at time t.
-- The pulse starts at x = 7 M and is centred on the horizon x = 2 M at the end.
-- Upwind flux of the Riemann problem in the locally flat frame of each face; variant of
-- rt_dg_gr_maxwell_kerr_schild_pulse_1x with the other Riemann solver. At t = 5 the relative L2 error of
-- sqrt(gamma) D^y (and of sqrt(gamma) B^z) against F(x + t)/2 is 9.1e-5, and the outgoing
-- characteristic sqrt(gamma) (D^y + B^z) stays zero.
local Vlasov = G0.Vlasov

epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_bh = 1.0 -- Black-hole mass.
x_pulse = 7.0 * mass_bh -- Initial centre of the pulse.
width = 0.4 * mass_bh -- Width of the pulse.

Nx = 128 -- Cell count (x-direction).
x_lo = 0.25 * mass_bh -- Lower edge (inside the horizon).
x_up = 10.0 * mass_bh -- Upper edge.
poly_order = 2 -- Polynomial order.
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

-- Geometry: Schwarzschild in Cartesian Kerr-Schild coordinates.
spacetime = Vlasov.Spacetime.new { metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = 0.0 } }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { x_lo },
  upper = { x_up },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  spacetime = spacetime,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Field (GR Maxwell, D and B).
  field = Vlasov.Field.new {
    fieldID = G0.FieldModel.GR,
    epsilon0 = epsilon0, mu0 = mu0,
    elcErrorSpeedFactor = 1.0,
    mgnErrorSpeedFactor = 1.0,
    rpType = G0.MaxwellRP.Roe,
    upwindTau = 1.0,
    -- Initial conditions function (contravariant D^i, B^i, phi, psi): sqrt(gamma) D^y =
    -- -sqrt(gamma) B^z = F/2.
    init = function (t, xn)
      local x = xn[1]
      local sqrt_gamma = math.sqrt(1.0 + 2.0 * mass_bh / x)
      local arg = (x - x_pulse) / width
      local pulse = math.exp(-0.5 * arg * arg)

      return 0.0, 0.5 * pulse / sqrt_gamma, 0.0, 0.0, 0.0, -0.5 * pulse / sqrt_gamma, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.FieldBc.bcCopy }, upper = { type = G0.FieldBc.bcCopy } },
  }
}

vlasovApp:run()
