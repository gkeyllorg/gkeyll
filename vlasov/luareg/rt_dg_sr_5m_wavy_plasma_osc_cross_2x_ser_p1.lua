-- Collisional plasma oscillation of a relativistically hot electron-positron plasma with two DG
-- special relativistic Euler fluids and the Maxwell field of the Vlasov app on a mapped grid (2x):
-- rt_dg_sr_5m_plasma_osc_cross_1x.c on the non-orthogonal map of
-- rt_dg_5m_wavy_plasma_osc_cross_2x.c, x = u + a sin(k u) sin(k v), y = v - a sin(k u) sin(2 k v),
-- k = 2 pi / L, a = 0.05 L, L = 2.5, periodic in both directions. Both species are a Synge gas with
-- three velocity dimensions, rest-frame density 1 and temperature Theta = 1 (units of the rest-mass
-- energy), and the uniform velocities -/+ 10^-4 c along x; there is no field at t = 0. The Coulomb
-- collisions, which the source step takes with the field (fluid_em_coupling_sr_coll_node_solve),
-- damp the oscillation of E_x: its energy decays at nu = 0.05755 with the frequency omega_d =
-- 0.67586 (rt_dg_sr_5m_plasma_osc_cross_1x.c). The fluids evolve J [D, S_x, S_y, S_z, tau] and the
-- field J [E, B], each with the projection of the Jacobian J of the map by its own quadrature (p +
-- 1 and p + 2 Gauss-Legendre nodes per direction). The implicit fluid-Maxwell source step divides
-- each state by its Jacobian at the nodes and multiplies it back, so a uniform physical state stays
-- the uniform state of both solvers.
--
-- Figures of merit at t = 50 (serendipity p1, 4 x 4 cells, 1102 steps, nu dt = 0.0026): the maxima
-- of the E_x field energy decay at the rate 0.0575327 with the frequency 0.675811 from the times of
-- the maxima, against 0.0575319 and 0.675811 of the time-centred step (the trapezoidal rule on the
-- damped oscillation, rt_dg_sr_5m_plasma_osc_cross_1x.c; use_explicit_sources,
-- rt_dg_sr_5m_wavy_plasma_osc_cross_explicit_2x.c, gives the rate 0.0574831 of the stage steps of
-- the collisions, nu (1 - 5 nu dt/12) = 0.0574829). The energy of the staggered state, the field
-- energy and the fluid energies tau (x-op_split_energy.gkyl, column 0) less the change at the step
-- changes (column 3), changes by less than 1e-14 of its value (round-off); the written field and
-- fluid energies, those of the time-centred state, are lower by the oscillation energy of column 1,
-- at most 2.2e-12 of the total (the largest field energy is 2.4e-7). The densities change by less
-- than 1e-14. The state stays uniform: the field energies of E_y and B_z stay below 5e-30, and at t
-- = 50 the cell averages of the densities differ by less than 4e-14 of their values.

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
Ny = 4 -- Cell count (y-direction).
L = 2.5 -- Domain size (every direction).
map_amp = 0.05 * L -- Amplitude of the sinusoidal map.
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
