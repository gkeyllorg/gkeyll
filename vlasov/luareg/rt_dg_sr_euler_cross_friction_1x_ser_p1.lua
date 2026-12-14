-- Friction between two DG special relativistic Euler fluids (1x, no field): Coulomb collisions of
-- an electron-positron pair. Homogeneous Synge gases (three velocity dimensions) with rest-frame
-- density n = 1 and temperature Theta = 0.5 (units of the rest-mass energy); the electrons and the
-- positrons have the four-velocities -/+ 0.01 c along x. The species exchange four-momentum as the
-- Beliaev-Budker (relativistic Landau) collision operator does between drifting Maxwell-Juttner
-- distributions (gkyl_fluid_coll_cross), in one backward-Euler step in each SSP-RK3 stage. For a
-- drift far below the thermal speed the difference of the momenta decays at the rate
--   nu = 2 kappa n a0 / (h T) = 1.8421,  kappa = nu_frac q^4 ln(Lambda)/(8 pi epsilon_0^2) = 1.3216
-- (nu_frac = 30; ln(Lambda) = 1.1071 at the reference parameters), with the specific enthalpy
-- h = K_3(2)/K_2(2) = 2.5512 and the friction coefficient of a pair at equal temperatures and zero
-- drift, a0 = 0.88903 from
--   a0 = 2 [(p^2 + 2 p + 2 s^2) K_0(s) + (p^2 + 2 p s^2 + 6 s^2) K_1(s)/s] / (3 p^2 K_2(zeta)^2),
--   zeta = 1/Theta, s = 2 zeta, p = zeta^2 (K_n the modified Bessel functions),
-- which tends to (2/3) sqrt(1/(pi Theta)) for Theta << 1 (the Spitzer frequency).
--
-- Figures of merit (2 cells, to t = 4, 13 steps, nu dt between 0.48 and 0.59): each step multiplies
-- the difference of the momenta by R(nu dt) to 2e-4, with
-- R(z) = [1/3 + (2/3) (3/4 + (1/4)/(1 + z))/(1 + z/4)]/(1 + 2 z/3), the factor of the three
-- backward-Euler stage steps of a step with z = nu dt; the difference ends at 2.35e-3 of its
-- initial value and the temperatures at 0.500062 (the frictional heating). The total momentum stays
-- zero, the densities do not change, and the total energy changes by less than 2e-15 of its value
-- (round-off).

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
T0 = 0.5 -- Temperature (units of the rest-mass energy).
u0 = 0.01 -- Four-velocity of the positrons along x; the electrons have the opposite.
nu_frac = 30.0 -- Factor of the collision rates.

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

  skipField = true,
}

vlasovApp:run()
