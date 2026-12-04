-- Magnetic reconnection in a force-free current sheet of a collisional electron-positron plasma
-- with open boundaries, with two DG special relativistic Euler fluids and the Maxwell field of the
-- Vlasov app (2x): an input to measure the reconnection rate against the magnetization sigma = B0^2
-- / (mu0 n0 m c^2) and the resistivity (nu_frac), not a regression test (14400 steps of 160 x 160
-- cells: 13 minutes on an RTX A6000, several hours on one core).
--
-- The sheet B = B0 (-tanh(y/w0), 0, sqrt(guide^2 + sech^2(y/w0))) has the uniform strength B0
-- sqrt(1 + guide^2), so the plasma is uniform: rest-frame density n0 and temperature 0.01 m c^2 for
-- both species (RC equation of state), guide = 0.01. Each species carries half of the current with
-- its four-velocity, u_drift = 0.2 c at the center of the sheet for every sigma: the half-width is
-- w0 = sqrt(sigma) / (2 u_drift) skin depths c / omega_p of one species, and the box (40 x 40 w0),
-- the cells (w0/4) and the run time (600 w0/c) scale with it, so the cost does not depend on sigma
-- (omega_p dt grows as sqrt(sigma); the fluid-field coupling is the implicit source step). A flux
-- perturbation 0.1 B0 w0 exp(-r^2 / (2 (2 w0)^2)) puts an X-point at the origin. The species
-- collide (gkyl_sr_fluid_coll_cross; kappa = 0.0699 nu_frac, see rt_dg_sr_5m_ff_gem_cross_2x), and
-- the electric field starts as the resistive field that balances the friction.
--
-- Boundaries. Field, all four sides: GKYL_FIELD_OPEN (gkyl_bc_maxwell_open), the characteristic
-- condition whose incoming waves are those of the initial field: waves and plasmoids leave, and the
-- upstream B is held softly (it differs from B0 by the electric field over c in a steady state).
-- Fluids, all four sides: GKYL_SPECIES_OPEN, which treats each boundary cell by the direction of
-- its mean momentum along the normal: a cell that flows in gets the density and temperature of the
-- initial condition with its own velocity (GKYL_SPECIES_INFLOW, so that plasma enters at the E x B
-- speed), and any other cell is copied. Other choices fail: fluids held at rest in y carry no flux
-- in and the upstream drains; a zero-gradient field in y does not anchor B (it falls to 0.6 B0); a
-- zero-gradient field in x traps the plasmoids at the outflow boundary, where they pile up (9 n0)
-- and disrupt the run at t = 250 to 400 w0/c; a fluid condition that holds the pressure of the
-- initial condition where the plasma leaves, or the velocity along B at rest where it enters,
-- empties the boundary cells next to the exhaust (the run fails at t = 100 to 150 w0/c).
--
-- What the runs give (GPU; fluids with GKYL_SPECIES_INFLOW in y and copy in x unless noted; rate =
-- E_z at the X-point over B_up v_A, with the field, density and temperature at a quarter of the box
-- height and the hot Alfven speed there; mean and standard deviation over 200 <= t <= 600 w0/c, 81
-- frames). The layer is unstable to plasmoids at nu_frac = 0.006: there is no laminar steady state,
-- and the rate is that of a statistical one (sigma = 1 to t = 800 w0/c: 0.060, 0.059 and 0.058 in
-- three consecutive windows of 200 w0/c). The runs repeat bit for bit; the scatter between plasmoid
-- histories, from the flux perturbation changed by 10% either way, is 0.02 (sigma = 1: 0.093, 0.059
-- and 0.090 for 0.09, 0.10 and 0.11 B0 w0). sigma = 0.25: 0.083 +- 0.011 (outflow up to 0.55 c); 1:
-- 0.059 +- 0.043 (0.64 c); 4: 0.089 +- 0.056 (0.84 c); 16: 0.122 +- 0.067 (0.96 c); 64: 0.134 +-
-- 0.085 (0.97 c). The field at the y boundaries stays within 0.91 to 0.98 B0; the density at a
-- quarter of the box height falls to 0.8 to 0.9 n0 for sigma <= 4 and to 0.4 to 0.5 n0 for sigma >=
-- 16. Resolution (sigma = 1, 40 x 40 w0): 0.101 with 80 x 80 cells, 0.059 to 0.093 with 160 x 160
-- (the three perturbations), 0.093 with 320 x 320. Box (sigma = 1, cells of w0/4, upstream at 10
-- w0): 0.087 for 80 x 40 w0 and 0.065 for 80 x 80 w0. No dependence on the resolution or on the box
-- is seen above the scatter of 0.02. With GKYL_SPECIES_OPEN on all four sides (one run each,
-- against a run of the same code with inflow in y and copy in x): sigma = 1: 0.077 +- 0.037 against
-- 0.055 +- 0.032; sigma = 16: 0.120 +- 0.069 against 0.096 +- 0.074, differences of one scatter.
-- The density at a quarter of the box height is 0.93 against 0.87 n0 and 0.50 against 0.40 n0
-- (sigma = 16 over 400 <= t <= 600 w0/c: 0.51 against 0.15 n0), the mean E_z is more uniform (sigma
-- = 1: 0.041, 0.041 and 0.035 B0 c at the X-point, over the midplane and over the y boundaries,
-- against 0.031, 0.030 and 0.020), and the densest plasmoid at sigma = 16 has 18 n0 against 63 n0.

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
u_drift = 0.2 -- Four-velocity of each species at the center of the sheet (units of c).

-- Derived physical quantities (using normalized code units).
B0 = math.sqrt(sigma * mu0 * n0 * mass) -- Reference magnetic field strength.
-- Half-width of the current sheet: each species carries half of the current B0 / (mu0 w0) of its
-- center with the four-velocity u_drift, so w0 = sqrt(sigma) / (2 u_drift) skin depths.
w0 = B0 / (2.0 * mu0 * n0 * charge_pos * u_drift)
psi0 = 0.1 * B0 * w0 -- Flux perturbation.
pert_width = 2.0 * w0 -- Width of the flux perturbation.

-- Simulation parameters.
Nx = 160 -- Cell count (x-direction).
Ny = 160 -- Cell count (y-direction).
Lx = 40.0 * w0 -- Domain size (x-direction).
Ly = 40.0 * w0 -- Domain size (y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 600.0 * w0 -- Final simulation time.
num_frames = 120 -- Number of output frames.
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

  local a_sq = pert_width * pert_width
  local r_sq = x * x + y * y
  local pert = psi0 * math.exp(-0.5 * r_sq / a_sq) -- Flux perturbation (minus the flux function).

  -- Total current density (x- and z-directions): the sheet, and minus the Laplacian of the flux
  -- function of the perturbation.
  local Jx = -(B0 / w0) * math.tanh(y / w0) * sech_sq / math.sqrt(sech_sq + guide * guide) / mu0
  local Jz = ((B0 / w0) * sech_sq + pert * (r_sq / a_sq - 2.0) / a_sq) / mu0

  return 0.5 * Jx / (charge * n0), 0.5 * Jz / (charge * n0)
end

-- Coefficient f of the resistive field of the pair, E = (kappa n0 / (q m)) f(|u|) u, with u the
-- four-velocity of the species of charge q: the field whose force on each species balances the
-- friction of the collisions between two species of equal temperature Theta = 0.01 and opposite
-- four-velocities -/+ u (f = l^{zz} 2/(Theta W) for u along z, with l the pair matrix of
-- gkyl_sr_fluid_coll_cross per unit kappa n^2). ln(f) at |u| = 0, 0.025, ..., 0.25 from the pair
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

  periodicDirs = { }, -- Periodic directions.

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

    bcx = { G0.SpeciesBc.bcOpen, G0.SpeciesBc.bcOpen },
    bcy = { G0.SpeciesBc.bcOpen, G0.SpeciesBc.bcOpen },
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

    bcx = { G0.SpeciesBc.bcOpen, G0.SpeciesBc.bcOpen },
    bcy = { G0.SpeciesBc.bcOpen, G0.SpeciesBc.bcOpen },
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
      local a_sq = pert_width * pert_width
      local pert = psi0 * math.exp(-0.5 * (x * x + y * y) / a_sq) -- Flux perturbation.
      local Bx = -B0 * math.tanh(y / w0) + pert * y / a_sq
      local By = -pert * x / a_sq
      local Bz = B0 * math.sqrt(guide * guide + sech_sq)

      -- Electric field: the resistive field, whose force on each species balances the friction of
      -- the collisions (parallel to the current), so that the momenta of the species are in
      -- balance at t = 0.
      local ux, uz = species_four_vel(charge_pos, xn)
      local resist = kappa * n0 * resistive_coef(math.sqrt(ux * ux + uz * uz)) / (charge_pos * mass)

      return resist * ux, 0.0, resist * uz, Bx, By, Bz, 0.0, 0.0
    end,

    bcx = { G0.FieldBc.bcOpen, G0.FieldBc.bcOpen },
    bcy = { G0.FieldBc.bcOpen, G0.FieldBc.bcOpen },
  },
}

vlasovApp:run()
