-- Magnetic reconnection in a force-free current sheet of a collisional electron-positron plasma
-- with open boundaries: two DG special relativistic Euler fluids and the Maxwell field of the
-- Vlasov app (2x).
--
-- The sheet B = B0 (-tanh(y/w0), 0, sqrt(guide^2 + sech^2(y/w0))) has a uniform strength, so the
-- plasma is uniform (rest-frame density n0, temperature 0.01 m c^2, RC equation of state). Each
-- species carries half of the current with the four-velocity u_drift at the center of the sheet, so
-- the half-width is w0 = sqrt(sigma) / (2 u_drift) skin depths, with the magnetization sigma = B0^2
-- / (mu0 n0 m c^2); the box, the cells and the run time are set in units of w0. The species collide
-- (Coulomb collisions, kappa = 0.0699 nu_frac, see rt_dg_sr_5m_ff_gem_cross_2x), and the electric
-- field starts as the resistive field that balances the friction. A flux perturbation puts an
-- X-point at x = x_pert, off center: the initial condition is otherwise unchanged by the rotation
-- by pi about z, and the plasmoid that forms at the center of a symmetric run cannot leave.
--
-- Boundaries. Inflow (y) sides: GKYL_FIELD_OPEN for the field (waves and the correction potential
-- of div(B) leave, and the incoming waves are those of the initial field) and GKYL_SPECIES_OPEN for
-- the fluids (the initial density and temperature where a boundary cell flows in, a copy where it
-- flows out). Outflow (x) sides: GKYL_FIELD_OPEN_RELAX for the field (the incoming waves are those
-- of a held field that relaxes to the boundary cells over t_relax) and GKYL_SPECIES_COPY for the
-- fluids. An outflow side that held the initial field would answer the heating of the sheet, whose
-- B_z then falls below the held one, with E_y = c (B_z - B_z^held): an E x B inflow along the sheet
-- that brakes the exhaust and, in larger boxes and on finer grids, has disrupted the layer. The
-- cleaning of div(B) is damped (mgnErrorDampFactor). The field has no slope limiter, which would
-- create a divergence of B that moves the current layer.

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
-- Position of the flux perturbation (x-direction): off center, because the initial condition is
-- otherwise unchanged by the rotation by pi about the z-axis and the run keeps that symmetry to
-- round-off, so that the plasmoid that forms at the center cannot leave.
x_pert = 0.5 * w0
-- Relaxation time of the held field of the outflow (x) boundaries: long against the transit of a
-- wave across a cell, short against the evolution of the sheet.
t_relax = 5.0 * w0

-- Simulation parameters.
Nx = 80 -- Cell count (x-direction).
Ny = 80 -- Cell count (y-direction).
Lx = 40.0 * w0 -- Domain size (x-direction).
Ly = 40.0 * w0 -- Domain size (y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 50.0 * w0 -- Final simulation time.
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
  -- x from the center of the flux perturbation.
  local x, y = xn[1] - x_pert, xn[2]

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

  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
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

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "pos" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcOpen }, upper = { type = G0.SpeciesBc.bcOpen } },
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

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcOpen }, upper = { type = G0.SpeciesBc.bcOpen } },
  },

  -- Field.
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    mgnErrorSpeedFactor = 1.0,
    mgnErrorDampFactor = 0.2,

    init = function (t, xn)
      -- x from the center of the flux perturbation.
      local x, y = xn[1] - x_pert, xn[2]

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

    bcx = { lower = { type = G0.FieldBc.bcOpenRelax }, upper = { type = G0.FieldBc.bcOpenRelax } },
    bcy = { lower = { type = G0.FieldBc.bcOpen }, upper = { type = G0.FieldBc.bcOpen } },
    bcOpenRelaxTime = t_relax,
  },
}

vlasovApp:run()
