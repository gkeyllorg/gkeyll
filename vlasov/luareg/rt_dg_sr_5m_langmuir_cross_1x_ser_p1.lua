-- Collisional Langmuir oscillation of a relativistically hot electron-positron plasma with two DG
-- special relativistic Euler fluids and the Maxwell field of the Vlasov app (1x): the test
-- rt_dg_sr_5m_langmuir_1x.c with Coulomb collisions between the species, taken by the source step
-- with the field (fluid_em_coupling_sr_coll_node_solve, time centred where the step resolves them).
-- Both species are a Synge gas with three velocity dimensions, rest-frame density 1 and temperature
-- Theta = 1, and are at rest but for the velocities -/+ 10^-4 c cos(k x), k = 2 pi / 20; there is
-- no field at t = 0. Without collisions the standing wave has omega_0^2 = 2 omega_p^2/h + c_s^2
-- k^2, omega_0 = 0.69886. The friction between the counter-streaming species damps the difference
-- of their momenta at nu = 0.05755 (nu_frac = 2; see rt_dg_sr_5m_plasma_osc_cross_1x.c, the same
-- plasma with uniform velocities), and here the densities and temperatures of the two species are
-- perturbed with opposite signs, so the species also exchange heat.
--
-- Figures of merit at t = 50 (32 cells, serendipity p1, 240 steps, nu dt = 0.0120): the maxima of
-- the E_x field energy decay at the rate 0.05841 (0.057263 in the uniform test, where only the
-- friction acts; 1.9e-5 without collisions in rt_dg_sr_5m_langmuir_1x.c), and the frequency from
-- the times of the maxima is 0.69713 (omega_d = sqrt(omega_0^2 - nu^2/4) = 0.69827 is that of the
-- friction alone). Both converge at second order in the step, to 0.058688 and 0.69824 (steps of
-- 1/2, 1/4 and 1/8 of this one: rates 0.058618, 0.058671, 0.058684); use_explicit_sources (the
-- collisions, the Lorentz force and the currents of Ampere's law in the SSP-RK3 stages) gives
-- 0.05852 and 0.69648 here, converging at first order in the step (rates 0.05855 and 0.05861 at 1/2
-- and 1/4 of it). The energy of the staggered state, the field energy and the fluid energies tau
-- (x-op_split_energy.gkyl, column 0), less the work of the kicks (column 3, which the isentropic
-- kicks take to 2.6e-13 of the total; the step does not change), changes by less than 6e-14 of its
-- value (round-off); the written field and fluid energies, those of the time-centred state, are
-- lower by the oscillation energy of column 1, at most 2.3e-11 of the total (the largest field
-- energy is 3.6e-7). The totals of D change by less than 5e-14.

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
Nx = 32 -- Cell count (x-direction).
Lx = 20.0 -- Domain size (x-direction).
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
-- and the velocity sign eps_amp cos(2 pi x / Lx) c along x.
local function species_init(sign, xn)
  local x = xn[1]

  local vx = sign * eps_amp * math.cos(2.0 * pi * x / Lx)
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
