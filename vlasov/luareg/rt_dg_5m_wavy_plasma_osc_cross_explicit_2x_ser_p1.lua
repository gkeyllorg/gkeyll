-- Collisional plasma oscillation of an electron-ion plasma with two DG 5-moment (Euler) fluids and
-- the Maxwell field of the Vlasov app on a mapped grid (2x), with explicit sources: the fluids, the
-- map and the collisions of rt_dg_5m_wavy_plasma_osc_cross_2x_ser_p1.lua,
-- x = u + a sin(k u) sin(k v), y = v - a sin(k u) sin(2 k v), k = 2 pi / L, a = 0.05 L, L = 1.8,
-- periodic in both directions. The fluid-field coupling is explicit (use_explicit_sources): the
-- Lorentz force of the fluids takes the physical field of the fluxes of the Maxwell solve, and the
-- field takes the physical currents of the fluids (the quotient of their states by their Jacobian
-- at the nodes) weighted by the projection of the Jacobian of the map by its own quadrature, so a
-- uniform physical state stays the uniform state of both solvers. The collisions are one
-- backward-Euler friction step after each SSP-RK3 stage, over dt, dt / 4 and 2 dt / 3 (see
-- rt_dg_5m_wavy_plasma_osc_cross_2x_ser_p1.lua for the implicit source step).
--
-- Figures of merit at t = 50 (serendipity p1, 4 x 4 cells, 1531 steps): the maxima of the E_x field
-- energy decay at the rate 0.0877074 with the frequency 1.018252, against 0.0877074 and 1.018251
-- from the eigenvalues of the step of the uniform state (SSP-RK3 of E_x, u_e and u_i with the
-- friction steps at the Spitzer frequency of the initial temperature). The sum of the field energy
-- and of the fluid energies decreases by 3.1e-13 (3.2e-12 of its value), and a replay of the
-- uniform state that carries the fluid energies gives -3.00e-13: the difference, below 2e-14, is
-- round-off (the largest field energy is 1.5e-8). The densities change by less than 2e-15. The
-- state stays uniform: the field energies of E_y and B_z stay below 5e-31, and at t = 50 the cell
-- averages of the densities differ by less than 2e-14 of their values.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
mass_ion = 25.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.
n0 = 1.0 -- Number density.
T0 = 0.01 -- Temperature of both species.
eps_amp = 1.0e-4 -- Electron velocity.
nu_frac = 0.002 -- Factor of the collision rates.
T_ref = 1.0 -- Reference temperature of the Coulomb logarithm.

-- Simulation parameters.
pi = math.pi -- Pi.
Nx = 4 -- Cell count (x-direction).
Ny = 4 -- Cell count (y-direction).
L = 1.8 -- Domain size (every direction).
map_amp = 0.05 * L -- Amplitude of the sinusoidal map.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 50.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons (HLLC fluxes): they collide with the ions (Spitzer frequencies).
elc_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

-- Ions (HLLC fluxes), with the opposite momentum.
ion_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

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

  -- Fluid-field coupling in the SSP-RK3 stages instead of the implicit operator split.
  useExplicitSources = true,

  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_euler,

    init = function (t, xn)
      local rho = n0 * mass_elc -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, rho * eps_amp, 0.0, 0.0, n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * eps_amp * eps_amp
    end,

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "ion" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },
  },

  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    equation = ion_euler,

    init = function (t, xn)
      local rho = n0 * mass_ion -- Mass density.
      local ux = -(mass_elc / mass_ion) * eps_amp -- Velocity.
      -- Set mass density, momentum density and total energy density.
      return rho, rho * ux, 0.0, 0.0, n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * ux * ux
    end,

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "elc" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end,
  },
}

vlasovApp:run()
