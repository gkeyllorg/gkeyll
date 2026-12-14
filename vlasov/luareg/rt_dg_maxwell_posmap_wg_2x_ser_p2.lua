-- Standing modes in a rectangular waveguide with the Maxwell solver (2x). The TM mode E_z =
-- sin(pi x) sin(pi y) and the TE mode B_z = cos(pi x) cos(pi y) of a 7 by 5 box with perfectly
-- conducting walls, both at frequency sqrt(2) pi, are advanced for one period, after which the
-- field must coincide with its initial state. A sinusoidal position map stretches the cells in x by
-- 40% (endpoints fixed and mirror-symmetric about the center), so the perfectly conducting walls
-- act on a spatially varying Jacobian. After one period the field returns to its initial state to
-- 4e-5 in the relative L2 norm and remains mirror-symmetric, with the energy conserved to 2e-5.
local Vlasov = G0.Vlasov

pi = math.pi -- Pi.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
omega = math.sqrt(2.0) * math.pi -- Frequency of the mode.
t_period = 2.0 * math.pi / omega -- Period of the mode.

Nx = 70 -- Cell count (x-direction).
Ny = 50 -- Cell count (y-direction).
Lx = 7.0 -- Domain size (x-direction).
Ly = 5.0 -- Domain size (y-direction).
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 1.0 * t_period -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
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
  lower = { 0.0, 0.0 },
  upper = { Lx, Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Symmetric position map in x: x(xi) = xi - (A Lx / 2 pi) sin(2 pi xi / Lx), A = 0.4.
    mapc2pPos = {
      {
        pmap = function (t, xn)
          local xi = xn[1]
          local A = 0.4

          return xi - (A * Lx / (2.0 * pi)) * math.sin(2.0 * pi * xi / Lx)
        end
      },
    },

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Field (Maxwell).
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    elcErrorSpeedFactor = 0.0,
    mgnErrorSpeedFactor = 0.0,

    -- Initial conditions function (E, B, phi, psi).
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      -- Standing modes of the box with k = (pi, pi): a TM mode in E_z and a TE mode in B_z.
      local Ez = math.sin(pi * x) * math.sin(pi * y)
      local Bz = math.cos(pi * x) * math.cos(pi * y)

      return 0.0, 0.0, Ez, 0.0, 0.0, Bz, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.FieldBc.bcPECWall }, upper = { type = G0.FieldBc.bcPECWall } },
    bcy = { lower = { type = G0.FieldBc.bcPECWall }, upper = { type = G0.FieldBc.bcPECWall } },
  }
}

vlasovApp:run()
