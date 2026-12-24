-- Collisional plasma oscillation of a relativistically hot electron-positron plasma with two DG
-- special relativistic Euler fluids and the Maxwell field of the Vlasov app (1x, uniform). Both
-- species are a Synge gas with three velocity dimensions, rest-frame density 1 and temperature
-- Theta = 1 (units of the rest-mass energy), and the uniform velocities -/+ 10^-4 c along x; there
-- is no field at t = 0. The current of the counter-streaming species drives an oscillation of E_x
-- at omega_0^2 = 2 omega_p^2/h (omega_p = 1 of one species, h = K_3(1)/K_2(1) = 4.3704), which the
-- Coulomb collisions between the species damp through the friction. The source step takes the
-- collisions with the field (fluid_em_coupling_sr_coll_node_solve): the friction and the exchange
-- of heat are time centred with the Lorentz force and Ampere's law where the step resolves them.
-- The difference of the momenta decays at
--   nu = 2 kappa n a0 / (h T) = 0.05755,
--   kappa = nu_frac q^4 ln(Lambda)/(8 pi epsilon_0^2) = 0.13986
-- (nu_frac = 2; ln(Lambda) = 1.7576 at the reference parameters), with a0 = 0.89911 the friction
-- coefficient of a pair at Theta = 1 and zero drift (the closed form in
-- rt_dg_sr_euler_cross_friction_1x.c), so that the field energy decays at nu and the frequency is
-- omega_d = sqrt(omega_0^2 - nu^2/4) = 0.67586. The fluid-field coupling is the staggered operator
-- split with the implicit fluid-Maxwell source step.
--
-- Figures of merit at t = 50 (4 cells, 240 steps, nu dt = 0.0120): the maxima of the E_x field
-- energy decay at the rate 0.057263 with the frequency 0.67476 from the times of the maxima,
-- against 0.057262 and 0.67476 of the time-centred step, the trapezoidal rule on the damped
-- oscillation (it maps the eigenvalues lambda = -nu/2 +- i omega_d to (1 + lambda dt/2)/(1 - lambda
-- dt/2)). With use_explicit_sources (the collisions, one backward-Euler step of
-- gkyl_fluid_coll_cross in each SSP-RK3 stage, and the Lorentz force and the currents of Ampere's
-- law in the stages too) the rate is 0.057372 and the frequency 0.67419: the stage steps of the
-- collisions give nu (1 - 5 nu dt/12) = 0.057258, first order in the step, and SSP-RK3 damps the
-- oscillation at fourth order (0.057411 and 0.057474 at 1/2 and 1/4 of the step, against 0.057402
-- and 0.057474). The energy of the staggered state, the field energy and the fluid energies tau
-- (x-op_split_energy.gkyl, column 0), changes by less than 6e-14 of its value (round-off; the step
-- does not change); the written field and fluid energies, those of the time-centred state, are
-- lower by the oscillation energy of column 1, at most 4.6e-11 of the total (the largest field
-- energy is 9.6e-8). The densities do not change. The species write the fields of the exchange
-- (write_coll_exchange: x-elc_coll_exchange_N and x-pos_coll_exchange_N, [R (3), R^0, Q], the
-- closure at the written state): R_x of the electrons is -(nu/2) (S_x^elc - S_x^pos) with nu =
-- 0.057546 in both frames, the gains of the pair are opposite, and Q, the heat of the friction, is
-- the same positive value for both species.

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
T0 = 1.0 -- Temperature (units of the rest-mass energy).
eps_amp = 1.0e-4 -- Amplitude of the velocity perturbation (units of c).
nu_frac = 2.0 -- Factor of the collision rates.

-- Simulation parameters.
Nx = 4 -- Cell count (x-direction).
Lx = 2.5 -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 50.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electron/positron equations (Synge gas, HLLC fluxes).
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, vdim = 3, rpType = G0.SrEulerRP.HLLC }

-- Conserved state [D, S_x, S_y, S_z, tau] of a species: uniform rest-frame density and temperature,
-- and the uniform velocity sign eps_amp c along x.
local function species_init(sign, xn)
  local vx = sign * eps_amp
  local W = 1.0 / math.sqrt(1.0 - vx * vx) -- Lorentz factor.

  return SrEuler.consVars(sr_euler, n0 * mass, T0 / mass, W * vx, 0.0, 0.0)
end

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },

  -- Electrons. The species collide with each other (Coulomb collisions).
  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass,
    equation = sr_euler,

    init = function (t, xn)
      return species_init(-1.0, xn)
    end,

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "pos" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T0, hbar = 1.0, epsilon0 = epsilon0,
      writeExchange = true,
    },
  },

  -- Positrons.
  pos = Vlasov.FluidSpecies.new {
    charge = charge_pos, mass = mass,
    equation = sr_euler,

    init = function (t, xn)
      return species_init(1.0, xn)
    end,

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "elc" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T0, hbar = 1.0, epsilon0 = epsilon0,
      writeExchange = true,
    },
  },

  -- Field.
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end
  },
}

vlasovApp:run()
