-- Magnetic reconnection in a force-free current sheet of a collisional electron-positron plasma
-- with two DG special relativistic Euler fluids and the Maxwell field of the Vlasov app (2x): the
-- setup of rt_dg_sr_5m_ff_gem_2x with Coulomb collisions between the species
-- (gkyl_fluid_coll_cross, one backward-Euler step in each SSP-RK3 stage), whose friction is the
-- resistivity of the plasma, and with the resistive electric field at t = 0. The sheet B = B0
-- (-tanh(y/w0), 0, sqrt(guide^2 + sech^2(y/w0))) has the uniform strength B0 sqrt(1 + guide^2), so
-- the plasma is uniform: rest-frame density n0 and temperature 0.01 m c^2 for both species (RC
-- equation of state), magnetization sigma = B0^2 / (mu0 n0 m c^2) = 1, w0 = 2.5 skin depths c /
-- omega_p of one species, guide = 0.01. Each species carries half of the current curl B / mu0 with
-- its four-velocity (0.2 c out of the plane at the center of the sheet), and a flux perturbation of
-- 0.1 B0 w0 of the form of the GEM challenge starts the reconnection. Periodic in x (8 pi w0), with
-- reflecting walls for the fluids and perfectly conducting walls for the field in y (4 pi w0). The
-- fluid-field coupling is the staggered operator split with the implicit fluid-Maxwell source step.
--
-- Collisions: kappa = nu_frac q^4 ln(Lambda)/(8 pi epsilon_0^2) = 4.196e-4 (nu_frac = 0.006;
-- ln(Lambda) = 1.7576 at the reference density n0 and temperature m c^2). The difference of the
-- momenta of the species decays at 739 kappa = 0.31 omega_p in the cold plasma at rest and at 125
-- kappa = 0.052 omega_p at the drift of the center of the sheet (the friction falls where the drift
-- exceeds the thermal speed); it falls further as the sheet heats (16 kappa at Theta = 0.1).
--
-- Initial electric field: E = (kappa n0 / (q m)) f(|u|) u, with u the four-velocity of the species
-- of charge q, the field whose force on each species balances the friction (resistive_coef: f from
-- a table of the pair matrix at Theta = 0.01). It is parallel to the current, 0.011 B0 c at the
-- center of the sheet and up to 0.018 B0 c on its flanks, where the drift is near the thermal
-- speed. The momenta of the species are then in balance at t = 0; B is not stationary (curl E is
-- not zero: the sheet diffuses). Without this field (E = 0 at t = 0) the friction first slows the
-- current and E_z at the center rings at the plasma frequency (period 4.5/omega_p) between -0.009
-- and 0.024 B0 c over the first 20/omega_p; with it E_z stays between 0.005 and 0.012 (128 x 64).
--
-- Figures of merit at t = 87 w0/c (64 x 32 cells, serendipity p1, 1330 steps): the reconnected flux
-- int |B_y(x, y = 0)| dx / 2 grows from 0.200 to 0.673 B0 w0 (1.36 without collisions). The field
-- energy falls from 987.4 to 842.5 and the fluid energy (the sum of tau of the two species) rises
-- from 73.37 to 219.7 (from 987.3 to 944 and to 117 without collisions: the collisions dissipate
-- 3.4 times as much field energy); their sum changes by at most 1.4e-3 of its value, and the totals
-- of D are kept to round-off (below 1e-13). The run amplifies round-off: the reconnected flux of
-- the C and Lua inputs on the CPU and on the GPU lies between 0.66 and 0.71, the energies agree to
-- 0.7.
--
-- Momentum balance of the positrons at the X-point (128 x 64, 240 frames, cell averages), E_z + (v
-- x B)_z = [dS_z/dt + div(S_z v) - R_z]/D with R_z the friction: over 1 <= t < 20 the mean of the
-- left side is 8.61e-3 B0 c and the friction term is 8.12e-3 (94%; the sum of the right side is
-- 8.70e-3), so E_z is the resistive field; the friction carries 60% of it over 45 <= t < 70 and 31%
-- to 35% after t = 95, as the layer heats to Theta = 0.06 to 0.1 and the rate falls to 0.003 to
-- 0.018 omega_p, and the inertia of the fluids carries the rest.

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
nu_frac = 0.006 -- Factor of the collision rates.
T_ref = 1.0 -- Reference temperature of the Coulomb logarithm.
-- Coefficient of the collisions, nu_frac q^4 ln(Lambda)/(8 pi epsilon_0^2): ln(Lambda)/(8 pi) =
-- 0.069930747 at n0 and T_ref (the value the app forms from the reference parameters of the
-- species).
kappa = nu_frac * 0.069930747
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
-- Four-velocity (x- and z-components) of a species of the given charge: each species carries half
-- of the current curl B / mu0 of the sheet and of the flux perturbation.
local function species_four_vel(charge, xn)
  local x, y = xn[1], xn[2]

  local sech_sq = (1.0 / math.cosh(y / w0)) * (1.0 / math.cosh(y / w0)) -- Hyperbolic secant squared.

  -- Total current density (x- and z-directions).
  local Jx = -(B0 / w0) * math.tanh(y / w0) * sech_sq / math.sqrt(sech_sq + guide * guide) / mu0
  local Jz = ((B0 / w0) * sech_sq - psi0 * math.cos(2.0 * pi * x / Lx) * math.cos(pi * y / Ly) *
    ((2.0 * pi / Lx) * (2.0 * pi / Lx) + (pi / Ly) * (pi / Ly))) / mu0

  return 0.5 * Jx / (charge * n0), 0.5 * Jz / (charge * n0)
end

-- Coefficient f of the resistive field of the pair, E = (kappa n0 / (q m)) f(|u|) u, with u the
-- four-velocity of the species of charge q: the field whose force on each species balances the
-- friction of the collisions between two species of equal temperature Theta = 0.01 and opposite
-- four-velocities -/+ u (f = l^{zz} 2/(Theta W) for u along z, with l the Coulomb pair matrix of
-- gkyl_fluid_coll_cross per unit kappa n^2). ln(f) at |u| = 0, 0.025, ..., 0.25 from the pair
-- matrix, interpolated with cubic Lagrange polynomials (error below 3e-4). f falls from 757.7 at
-- rest (the Spitzer value) to 127.8 at |u| = 0.2: the friction force f |u| is largest near
-- |u| = 0.1, the thermal speed.
local ln_f = { 6.630228, 6.592979, 6.483059, 6.306005, 6.071171, 5.791662,
  5.483577, 5.164381, 4.850291, 4.553393, 4.280294 }
local function resistive_coef(u_mag)
  local s = math.min(u_mag, 0.25) / 0.025
  local i0 = math.max(0, math.min(7, math.floor(s) - 1))
  local t = s - i0
  local t1, t2, t3 = t - 1.0, t - 2.0, t - 3.0
  return math.exp(-t1 * t2 * t3 / 6.0 * ln_f[i0 + 1] + 0.5 * t * t2 * t3 * ln_f[i0 + 2] -
    0.5 * t * t1 * t3 * ln_f[i0 + 3] + t * t1 * t2 / 6.0 * ln_f[i0 + 4])
end

local function species_init(charge, xn)
  local rho = n0 * mass -- Rest-frame mass density.
  local ux, uz = species_four_vel(charge, xn)

  return SrEuler.consVars(sr_euler, rho, T0 / mass, ux, 0.0, uz)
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
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  periodicDirs = { 1 }, -- Periodic directions.

  -- Electrons.
  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass,
    equation = sr_euler,

    init = function (t, xn)
      return species_init(charge_elc, xn)
    end,

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "pos" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },

    bcy = { G0.SpeciesBc.bcReflect, G0.SpeciesBc.bcReflect },
  },

  -- Positrons.
  pos = Vlasov.FluidSpecies.new {
    charge = charge_pos, mass = mass,
    equation = sr_euler,

    init = function (t, xn)
      return species_init(charge_pos, xn)
    end,

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "elc" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },

    bcy = { G0.SpeciesBc.bcReflect, G0.SpeciesBc.bcReflect },
  },

  -- Field.
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    mgnErrorSpeedFactor = 1.0,
    limitField = true,

    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local sech_sq = (1.0 / math.cosh(y / w0)) * (1.0 / math.cosh(y / w0)) -- Hyperbolic secant squared.

      -- Magnetic field (force-free sheet of uniform strength plus the flux perturbation).
      local Bx = -B0 * math.tanh(y / w0) + psi0 * (pi / Ly) * math.cos(2.0 * pi * x / Lx) * math.sin(pi * y / Ly)
      local By = -psi0 * (2.0 * pi / Lx) * math.sin(2.0 * pi * x / Lx) * math.cos(pi * y / Ly)
      local Bz = B0 * math.sqrt(guide * guide + sech_sq)

      -- Electric field: the resistive field, whose force on each species balances the friction of
      -- the collisions (parallel to the current), so that the momenta of the species are in
      -- balance at t = 0.
      local ux, uz = species_four_vel(charge_pos, xn)
      local resist = kappa * n0 * resistive_coef(math.sqrt(ux * ux + uz * uz)) / (charge_pos * mass)

      return resist * ux, 0.0, resist * uz, Bx, By, Bz, 0.0, 0.0
    end,

    bcy = { G0.FieldBc.bcPECWall, G0.FieldBc.bcPECWall },
  },
}

vlasovApp:run()
