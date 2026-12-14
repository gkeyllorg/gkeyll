-- Magnetic reconnection in a force-free current sheet of an electron-positron plasma with two DG
-- special relativistic Euler fluids and the Maxwell field of the Vlasov app (2x). The sheet B = B0
-- (-tanh(y/w0), 0, sqrt(guide^2 + sech^2(y/w0))) has the uniform strength B0 sqrt(1 + guide^2), so
-- the plasma is uniform: rest-frame density n0 and temperature 0.01 m c^2 for both species (RC
-- equation of state), magnetization sigma = B0^2 / (mu0 n0 m c^2) = 1, w0 = 2.5 skin depths c /
-- omega_p of one species, guide = 0.01. Each species carries half of the current curl B / mu0 with
-- its four-velocity (0.2 c out of the plane at the center of the sheet, 0.1 c in the plane at its
-- flanks), and a flux perturbation of 0.1 B0 w0 of the form of the GEM challenge starts the
-- reconnection. Periodic in x (8 pi w0), with reflecting walls for the fluids and perfectly
-- conducting walls for the field in y (4 pi w0). The fluid-field coupling is explicit
-- (use_explicit_sources): the Lorentz force is in the right-hand side of the fluids and their
-- currents on that of Ampere's law in every SSP-RK3 stage, and the step resolves omega_p +
-- |Omega_c| of each fluid. The variant of rt_dg_sr_5m_ff_gem_2x with the explicit coupling. The
-- fluids use the HLLC flux and the vertex positivity limiter, the field the central flux
-- (upwind_tau = 0, no slope limiter) and divergence cleaning of the magnetic field
-- (mgnErrorSpeedFactor = 1).
--
-- Figures of merit at t = 87 w0/c (64 x 32 cells, serendipity p1, 1330 steps): the reconnected flux
-- int |B_y(x, y = 0)| dx / 2 grows from 0.200 to 1.395 B0 w0 (1.365 with the implicit source step).
-- The field energy falls from 987.4 to 953.8 and the fluid energy (the sum of tau of the two
-- species) rises from 73.37 to 106.9; their sum falls by 8.1e-6 of its value, and the totals of D
-- are kept to round-off (below 2e-13). The final state keeps the symmetry of the problem under
-- the half-turn about the z axis ((x, y) -> (-x, -y), which reverses the x and y components of E, B
-- and the momenta): E and its image differ by less than 5e-9 of the L2 norm of E. The C input gives
-- the same figures.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units, c = 1).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass = 1.0 -- Mass of the electrons and of the positrons.
charge_elc = -1.0 -- Electron charge.
charge_pos = 1.0 -- Positron charge.

n0 = 1.0 -- Rest-frame number density of each species.
T0 = 0.01 -- Temperature (units of the rest-mass energy).
sigma = 1.0 -- Magnetization B0^2 / (mu0 n0 m c^2).
guide = 0.01 -- Guide-field fraction far from the sheet.
w0 = 2.5 -- Half-width of the current sheet.

-- Derived physical quantities (using normalized code units).
B0 = math.sqrt(sigma * mu0 * n0 * mass) -- Reference magnetic field strength.
psi0 = 0.1 * B0 * w0 -- Flux perturbation.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Ny = 32 -- Cell count (y-direction).
Lx = 8.0 * pi * w0 -- Domain size (x-direction).
Ly = 4.0 * pi * w0 -- Domain size (y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 87.0 * w0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = 100 -- Number of times to calculate field energy.
integrated_mom_calcs = 100 -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electron/positron equations (RC equation of state, HLLC fluxes).
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.RC, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }

-- Conserved state [D, S_x, S_y, S_z, tau] of a species of the force-free sheet: uniform rest-frame
-- density and temperature, and the spatial four-velocity that carries half of the current
-- J = curl B / mu0 of the sheet and of the flux perturbation.
local function species_init(charge, xn)
  local x, y = xn[1], xn[2]

  local sech_sq = (1.0 / math.cosh(y / w0)) * (1.0 / math.cosh(y / w0)) -- Hyperbolic secant squared.

  -- Total current density (x- and z-directions).
  local Jx = -(B0 / w0) * math.tanh(y / w0) * sech_sq / math.sqrt(sech_sq + guide * guide) / mu0
  local Jz = ((B0 / w0) * sech_sq - psi0 * math.cos(2.0 * pi * x / Lx) * math.cos(pi * y / Ly) *
    ((2.0 * pi / Lx) * (2.0 * pi / Lx) + (pi / Ly) * (pi / Ly))) / mu0

  local rho = n0 * mass -- Rest-frame mass density.

  return SrEuler.consVars(sr_euler, rho, T0 / mass, 0.5 * Jx / (charge * n0), 0.0, 0.5 * Jz / (charge * n0))
end

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -0.5 * Lx, -0.5 * Ly },
  upper = { 0.5 * Lx, 0.5 * Ly },
  cells = { Nx, Ny },
  useExplicitSources = true,
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Electrons.
  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass,
    equation = sr_euler,

    init = function (t, xn)
      return species_init(charge_elc, xn)
    end,

    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  -- Positrons.
  pos = Vlasov.FluidSpecies.new {
    charge = charge_pos, mass = mass,
    equation = sr_euler,

    init = function (t, xn)
      return species_init(charge_pos, xn)
    end,

    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  -- Field.
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    mgnErrorSpeedFactor = 1.0,

    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local sech_sq = (1.0 / math.cosh(y / w0)) * (1.0 / math.cosh(y / w0)) -- Hyperbolic secant squared.

      -- Magnetic field (force-free sheet of uniform strength plus the flux perturbation).
      local Bx = -B0 * math.tanh(y / w0) + psi0 * (pi / Ly) * math.cos(2.0 * pi * x / Lx) * math.sin(pi * y / Ly)
      local By = -psi0 * (2.0 * pi / Lx) * math.sin(2.0 * pi * x / Lx) * math.cos(pi * y / Ly)
      local Bz = B0 * math.sqrt(guide * guide + sech_sq)

      return 0.0, 0.0, 0.0, Bx, By, Bz, 0.0, 0.0
    end,

    bcy = { lower = { type = G0.FieldBc.bcPECWall }, upper = { type = G0.FieldBc.bcPECWall } },
  },
}

vlasovApp:run()
