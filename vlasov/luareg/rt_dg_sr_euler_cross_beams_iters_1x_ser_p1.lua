-- Friction between cold electron-positron beams with two DG special relativistic Euler fluids (1x,
-- no field) and two iterations of the exchange between the species (coll_exchange_iters = 2): the
-- input of rt_dg_sr_euler_cross_beams_1x.c otherwise.
-- Homogeneous Synge gases (three velocity dimensions) with rest-frame density 1 and temperature
-- Theta = 0.01 (units of the rest-mass energy); the electrons and the positrons have the
-- four-velocities -/+ 0.5 c along x (relative Lorentz factor 1.5). The species exchange
-- four-momentum as the Beliaev-Budker (relativistic Landau) collision operator does between
-- drifting Maxwell-Juttner distributions (gkyl_fluid_coll_cross), with
-- kappa = nu_frac q^4 ln(Lambda)/(8 pi epsilon_0^2) = 0.04895 (nu_frac = 0.7; ln(Lambda) = 1.7576
-- at the reference parameters, n = 1 and T = 1). The friction heats the beams, which changes the
-- collision rates within a step.
-- The exchange is one backward-Euler step in each SSP-RK3 stage, with the collision rates of the
-- state before it; the second iteration repeats that step from the same state with the rates of
-- the state the first one gave.
--
-- Figures of merit (2 cells, to t = 4, 11 steps): the four-velocities end at -/+ 0.003877 c and the
-- temperatures at Theta = 0.083473; a pair at rest with the energy of the initial state has
-- Theta = 0.083478 (h(Theta) - 1 - Theta = tau/D). The same input gives -/+ 0.005749 c and 0.083466
-- with one iteration (rt_dg_sr_euler_cross_beams_1x.c), and -/+ 0.001388 c and 0.083478 with one
-- iteration and steps 100 times smaller (932 steps,
-- luareg/rt_dg_sr_euler_cross_beams_fine_1x_ser_p1.lua).
-- The total momentum stays zero, the densities do not change, and the total energy changes by less
-- than 2e-15 of its value (round-off).

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units, c = 1).
epsilon0 = 1.0 -- Permittivity of free space (in the Coulomb logarithm).
mass = 1.0 -- Mass of the electrons and of the positrons.
charge_elc = -1.0 -- Electron charge.
charge_pos = 1.0 -- Positron charge.

n0 = 1.0 -- Rest-frame number density of each species.
T0 = 0.01 -- Temperature (units of the rest-mass energy).
u0 = 0.5 -- Four-velocity of the positrons along x; the electrons have the opposite.
nu_frac = 0.7 -- Factor of the collision rates.
T_ref = 1.0 -- Reference temperature of the Coulomb logarithm.

-- Simulation parameters.
Nx = 2 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 4.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electron/positron equations (Synge gas with three velocity dimensions, HLLC fluxes).
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }

-- Conserved state [D, S_x, S_y, S_z, tau] of a species: uniform rest-frame density and temperature,
-- and the four-velocity sign u0 along x.
local function species_init(sign, xn)
  return SrEuler.consVars(sr_euler, n0 * mass, T0 / mass, sign * u0, 0.0, 0.0)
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

  collExchangeIters = 2, -- Iterations of the exchange between the species.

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
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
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
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },
  },

  skipField = true,
}

vlasovApp:run()
