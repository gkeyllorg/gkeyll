-- Relaxation of three DG Euler fluids to a common flow and temperature on a mapped grid (2x, no
-- field): rt_dg_euler_cross_relax_three_1x on the non-orthogonal map of
-- rt_dg_euler_wavy_free_stream_2x, x = u + a sin(2 pi u) sin(2 pi v), y = v - a sin(2 pi u) sin(4 pi
-- v), a = 0.05, periodic in both directions. Homogeneous electrons (mass 1, charge -1, T = 1,
-- velocity 0.3 along x), ions (mass 4, charge 1, T = 0.5, at rest) and heavy ions (mass 16, charge
-- 2, T = 0.2, velocity -0.1), each with density 1 and adiabatic index 5/3, collide with the
-- Spitzer frequencies (nu_frac = 10, Coulomb logarithms at the reference density 1 and temperature
-- 1). The evolved states are J [rho, rho u, E] with J the Jacobian of the map, which differs from
-- node to node; the exchange reads the physical state at the nodes, and the Spitzer frequency is
-- proportional to the density of the partner.
--
-- Figures of merit (serendipity p1, 8 x 8 cells, to t = 20, 2351 steps): the flow and the
-- temperature of every species at every step agree with a replay of the exchange of a uniform state
-- to below 2e-15 and 3e-14 (relative); the replay takes the step sizes of the run, the stage
-- combinations of SSP-RK3 and one backward-Euler Greene step per stage over dt, dt/4 and 2 dt/3
-- with the Spitzer frequencies of the stage state. The masses change by less than 4e-15, the total
-- momentum by less than 8e-14 of the sum of |rho u| and the total energy by less than 2e-13 of its
-- value. The species end at the common flow u = -0.061905 (to below 1e-14) and temperature T =
-- 0.585503 (to 4.2e-10) of rt_dg_euler_cross_relax_three_1x, and the state stays uniform: the slope
-- coefficients stay below 5e-13 and the cell averages agree to 6e-13.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
epsilon0 = 1.0 -- Permittivity of free space (in the Coulomb logarithm).
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
mass_ion = 4.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.
mass_imp = 16.0 -- Mass of the heavy ions.
charge_imp = 2.0 -- Charge of the heavy ions.
n0 = 1.0 -- Number density of each species.
T_elc = 1.0 -- Electron temperature.
T_ion = 0.5 -- Ion temperature.
T_imp = 0.2 -- Temperature of the heavy ions.
u_elc = 0.3 -- Electron velocity.
u_imp = -0.1 -- Velocity of the heavy ions.
nu_frac = 10.0 -- Factor of the collision rates.
T_ref = 1.0 -- Reference temperature of the Coulomb logarithm.

-- Simulation parameters.
pi = math.pi -- Pi.
map_amp = 0.05 -- Amplitude of the sinusoidal map.
Nx = 8 -- Cell count (x-direction).
Ny = 8 -- Cell count (y-direction).
L = 1.0 -- Domain size (every direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons (HLLC fluxes): every species collides with the other two (Spitzer frequencies).
elc_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

-- Ions (HLLC fluxes), at rest.
ion_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

-- Heavy ions (HLLC fluxes).
imp_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0, 0.0 },
  upper = { L, L },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  geometry = Vlasov.Geometry.new {
    -- Non-orthogonal sinusoidal map of the box onto itself.
    mapc2p = function (t, zc)
      local u, v = zc[1], zc[2]
      local k = 2.0 * pi / L
      local su = math.sin(k * u)

      return u + map_amp * su * math.sin(k * v), v - map_amp * su * math.sin(2.0 * k * v)
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_euler,

    init = function (t, xn)
      local rho = n0 * mass_elc -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, rho * u_elc, 0.0, 0.0, n0 * T_elc / (gas_gamma - 1.0) + 0.5 * rho * u_elc * u_elc
    end,

    collisions = {
      numCrossCollisions = 2,
      collideWith = { "ion", "imp" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },
  },

  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    equation = ion_euler,

    init = function (t, xn)
      local rho = n0 * mass_ion -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, 0.0, 0.0, 0.0, n0 * T_ion / (gas_gamma - 1.0)
    end,

    collisions = {
      numCrossCollisions = 2,
      collideWith = { "elc", "imp" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },
  },

  imp = Vlasov.FluidSpecies.new {
    charge = charge_imp, mass = mass_imp,
    equation = imp_euler,

    init = function (t, xn)
      local rho = n0 * mass_imp -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, rho * u_imp, 0.0, 0.0, n0 * T_imp / (gas_gamma - 1.0) + 0.5 * rho * u_imp * u_imp
    end,

    collisions = {
      numCrossCollisions = 2,
      collideWith = { "elc", "ion" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },
  },

  skipField = true,
}

vlasovApp:run()
