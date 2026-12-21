-- Geospace Environment Modeling (GEM) magnetic reconnection challenge with two DG ten-moment fluids
-- and the Maxwell field of the Vlasov app (2x), the counterpart of moments/creg/rt_10m_gem.c. The
-- initial conditions follow J. Birn et al. (2001), "Geospace Environmental Modeling (GEM) Magnetic
-- Reconnection Challenge", Journal of Geophysical Research: Space Physics 106 (A3): 3715-3719: a
-- Harris sheet of half-width 0.5 d_i with background density 0.2, T_i / T_e = 5, m_i / m_e = 25,
-- c = 10 v_A, isotropic pressure tensors, and a flux perturbation of 0.1 B_0 d_i; periodic in x,
-- with reflecting walls for the fluids and perfectly conducting walls for the field in y. The
-- fluid-field coupling is the staggered operator split with the implicit fluid-Maxwell source
-- step, followed at the nodes by the rotation of the pressure tensors in the magnetic field and
-- their relaxation to isotropy at the rate k0 sqrt(p / rho) with k0 = 5 / d_i (exponential
-- integrating factor); with divergence cleaning the transport step advances B and the correction
-- potential together through its stages. The fluids use the Roe flux of the Riemann solver
-- (rp_type) with the characteristic slope limiter (limit_fluid) and the vertex positivity limiter,
-- and the field the central flux (upwind_tau = 0, no slope limiter) with divergence cleaning of the
-- magnetic field (mgnErrorSpeedFactor = 1).
--
-- Figures of merit at t = 25 / Omega_ci (64 x 32 cells, serendipity p1, 4167 steps): the
-- reconnected flux int |B_y(x, y = 0)| dx / 2 grows from 0.0200 to 0.0936 and the field energy
-- falls from 1.511 to 1.380, while the total energy (field plus fluid energy tr(P) / 2) changes by
-- 5e-6 of its value; the Lua input gives the same figures. At this resolution the current sheet
-- (2.5 cells across its half-width) dissipates early: the field energy falls by 0.046 by t = 10 /
-- Omega_ci, against 0.013 when resolved. At 256 x 128 cells (-x 256 -y 128) the history of the
-- field energy matches that of the finite-volume counterpart at 512 x 256 cells (as many values) to
-- three digits through t = 20 / Omega_ci (falls of 0.0130 and 0.0129 at t = 10 / Omega_ci, 0.0467
-- and 0.0470 at t = 20 / Omega_ci); in the explosive phase after it the timing differs, and the
-- flux at t = 25 / Omega_ci is 0.132 there and 0.144 in the finite volumes. The flux at
-- t = 25 / Omega_ci is 0.094, 0.162 and 0.132 at 64 x 32, 128 x 64 and 256 x 128 cells here (0.108
-- at 64 x 32 cells with the Lax flux), and 0.120, 0.125, 0.139 and 0.144 at 64 x 64, 128 x 64, 256
-- x 128 and 512 x 256 cells in the finite volumes.

local Vlasov = G0.Vlasov
local TenMoment = G0.Vlasov.Eq.TenMoment

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_ion = 1.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.
mass_elc = 1.0 / 25.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.

di = 1.0 -- Ion skin depth.
n0 = 1.0 -- Reference in-plane number density.
nb_over_n0 = 0.2 -- Background number density / reference number density.
B0 = 0.1 -- Reference magnetic field strength.
Ti_over_Te = 5.0 -- Ion temperature / electron temperature.
beta = 1.0 -- Total plasma beta.

lambda = 0.5 * di -- Current sheet width.
psi0 = 0.1 * B0 * di -- Reference magnetic scalar potential.
k0 = 5.0 / di -- Closure parameter (relaxation to isotropy at the rate k0 sqrt(p / rho)).

-- Derived physical quantities (using normalized code units).
Ti_frac = Ti_over_Te / (1.0 + Ti_over_Te) -- Fraction of total temperature from ions.
Te_frac = 1.0 / (1.0 + Ti_over_Te) -- Fraction of total temperature from electrons.
T_tot = beta * (B0 * B0) / 2.0 / n0 -- Total temperature.
omega_ci = math.abs(charge_ion * B0 / mass_ion) -- Ion cyclotron frequency.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Ny = 32 -- Cell count (y-direction).
Lx = 25.6 * di -- Domain size (x-direction).
Ly = 12.8 * di -- Domain size (y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 25.0 / omega_ci -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = 100 -- Number of times to calculate field energy.
integrated_mom_calcs = 100 -- Number of times to calculate integrated moments.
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
  lower = { -0.5 * Lx, -0.5 * Ly },
  upper = { 0.5 * Lx, 0.5 * Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    limitFluid = true, -- Characteristic slope limiter (before the positivity limiter).
    equation = TenMoment.new { k0 = k0, rpType = G0.TenMomentRP.Roe },

    init = function (t, xn)
      local y = xn[2]

      local sech_sq = (1.0 / math.cosh(y / lambda)) * (1.0 / math.cosh(y / lambda)) -- Hyperbolic secant squared.

      local n = n0 * (sech_sq + nb_over_n0) -- Total number density.
      local Jz = -(B0 / lambda) * sech_sq -- Total current density (z-direction).

      local rho = n * mass_elc -- Mass density.
      local mom_z = (mass_elc / charge_elc) * Jz * Te_frac -- Momentum density (z-direction).

      local p = n * T_tot * Te_frac -- Pressure (isotropic).

      -- Second moment P = p I + rho u u.
      return rho, 0.0, 0.0, mom_z, p, 0.0, 0.0, p, 0.0, p + mom_z * mom_z / rho
    end,

    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    limitFluid = true, -- Characteristic slope limiter (before the positivity limiter).
    equation = TenMoment.new { k0 = k0, rpType = G0.TenMomentRP.Roe },

    init = function (t, xn)
      local y = xn[2]

      local sech_sq = (1.0 / math.cosh(y / lambda)) * (1.0 / math.cosh(y / lambda)) -- Hyperbolic secant squared.

      local n = n0 * (sech_sq + nb_over_n0) -- Total number density.
      local Jz = -(B0 / lambda) * sech_sq -- Total current density (z-direction).

      local rho = n * mass_ion -- Mass density.
      local mom_z = (mass_ion / charge_ion) * Jz * Ti_frac -- Momentum density (z-direction).

      local p = n * T_tot * Ti_frac -- Pressure (isotropic).

      -- Second moment P = p I + rho u u.
      return rho, 0.0, 0.0, mom_z, p, 0.0, 0.0, p, 0.0, p + mom_z * mom_z / rho
    end,

    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    mgnErrorSpeedFactor = 1.0,

    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local Bxb = B0 * math.tanh(y / lambda) -- Magnetic field of the current sheet.

      -- Current sheet plus the perturbation.
      local Bx = Bxb - psi0 * (pi / Ly) * math.cos(2.0 * pi * x / Lx) * math.sin(pi * y / Ly)
      local By = psi0 * (2.0 * pi / Lx) * math.sin(2.0 * pi * x / Lx) * math.cos(pi * y / Ly)

      return 0.0, 0.0, 0.0, Bx, By, 0.0, 0.0, 0.0
    end,

    bcy = { lower = { type = G0.FieldBc.bcPECWall }, upper = { type = G0.FieldBc.bcPECWall } },
  },
}

vlasovApp:run()
