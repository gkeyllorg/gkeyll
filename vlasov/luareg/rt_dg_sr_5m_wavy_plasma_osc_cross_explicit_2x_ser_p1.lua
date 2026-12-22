-- Collisional plasma oscillation of a relativistically hot electron-positron plasma with two DG
-- special relativistic Euler fluids and the Maxwell field of the Vlasov app on a mapped grid (2x),
-- with explicit sources: the fluids, the map and the collisions of
-- rt_dg_sr_5m_wavy_plasma_osc_cross_2x.c, x = u + a sin(k u) sin(k v),
-- y = v - a sin(k u) sin(2 k v), k = 2 pi / L, a = 0.05 L, L = 2.5, periodic in both directions.
-- The fluid-field coupling is explicit (use_explicit_sources): the Lorentz force of the fluids
-- takes the physical field of the fluxes of the Maxwell solve, and the field takes the physical
-- currents of the fluids (the mass flux D v of the state divided by the Jacobian of the fluid at
-- the nodes) weighted by the projection of the Jacobian of the map by its own quadrature, so a
-- uniform physical state stays the uniform state of both solvers. The collisions are one
-- backward-Euler friction step after each SSP-RK3 stage, over dt, dt / 4 and 2 dt / 3 (see
-- rt_dg_sr_5m_wavy_plasma_osc_cross_2x.c for the implicit source step).
--
-- Figures of merit at t = 50 (serendipity p1, 4 x 4 cells, 1102 steps): the maxima of the E_x field
-- energy decay at the rate 0.0570973 with the frequency 0.673231, against 0.0570973 and 0.673231
-- from the eigenvalues of the step of the uniform state (SSP-RK3 of dE_x/dt = (S_e - S_p) / h and
-- dS/dt = q n E_x for the momenta S_e and S_p, h = 4.4, with the friction steps of the difference
-- of the momenta at the rate nu = 0.05716). The sum of the field energy and of the fluid energies
-- tau decreases by 5.4e-12 (1.8e-13 of its value), and a replay of the uniform state that carries
-- the fluid energies gives -3.6e-12: the difference, below 2e-12, is the size of the round-off
-- change of the sum in rt_dg_sr_5m_wavy_plasma_osc_cross_2x.c (the largest field energy is 2.4e-7).
-- The densities change by less than 2e-14. The state stays uniform: the field energies of E_y and
-- B_z stay below 2e-30, and at t = 50 the cell averages of the densities differ by less than 3e-14
-- of their values.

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

-- Electron/positron equations (RC equation of state, HLLC fluxes).
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.RC, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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

  -- Fluid-field coupling in the SSP-RK3 stages instead of the implicit operator split.
  useExplicitSources = true,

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
