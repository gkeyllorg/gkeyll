-- Relaxation of three DG special relativistic Euler fluids to a common flow and temperature on a
-- mapped grid (2x, no field): rt_dg_sr_euler_cross_relax_three_1x.c on the non-orthogonal map of
-- rt_dg_euler_wavy_cross_relax_three_2x.c, x = u + a sin(2 pi u) sin(2 pi v),
-- y = v - a sin(2 pi u) sin(4 pi v), a = 0.05, periodic in both directions. Homogeneous electrons
-- (Synge gas with three velocity dimensions, T = 1 in units of the electron rest-mass energy,
-- four-velocity 1 c along x), positrons (RC equation of state, T = 0.3, four-velocity -0.5 c) and
-- ions (mass 4, RC equation of state, T = 0.05, at rest), each with rest-frame density 1, collide
-- with each other: every species exchanges four-momentum with the other two as the Beliaev-Budker
-- (relativistic Landau) collision operator does between drifting Maxwell-Juttner distributions
-- (gkyl_fluid_coll_cross, one node solve for all pairs in one backward-Euler step in each SSP-RK3
-- stage), with the collision rates scaled by nu_frac = 100. The evolved states are
-- J [D, S_x, S_y, S_z, tau] with J the Jacobian of the map, which differs from node to node; the
-- exchange reads the physical state at the nodes.
--
-- Figures of merit (serendipity p1, 8 x 8 cells, to t = 20, 1345 steps): the densities change by
-- less than 4e-14, and the total momentum and the total energy by less than 5e-14 of their values
-- (round-off). In every cell the species end at T = 0.829492 and the four-velocity 0.323100 c of
-- rt_dg_sr_euler_cross_relax_three_1x.c, the common temperature and flow that have the momentum sum
-- and the energy sum of the initial state, to below 2e-13, and the state stays uniform: the cell
-- averages agree to 3e-13 and the slope coefficients stay below 7e-14 of the cell averages. The
-- distance of the momentum of each species from its final value falls by a factor e at
-- t = 0.15 to 0.31 and by 1e6 at t = 2.9 to 3.2.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
epsilon0 = 1.0 -- Permittivity of free space (in the Coulomb logarithm).
mass_elc = 1.0 -- Mass of the electrons and of the positrons.
charge_elc = -1.0 -- Electron charge.
charge_pos = 1.0 -- Positron charge.
mass_ion = 4.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.
n0 = 1.0 -- Rest-frame number density of each species.
T_elc = 1.0 -- Electron temperature (units of the electron rest-mass energy).
T_pos = 0.3 -- Positron temperature.
T_ion = 0.05 -- Ion temperature.
u_elc = 1.0 -- Electron four-velocity along x (units of c).
u_pos = -0.5 -- Positron four-velocity along x.
nu_frac = 100.0 -- Factor of the collision rates.
T_ref = 1.0 -- Reference temperature of the Coulomb logarithm.

-- Simulation parameters.
pi = math.pi -- Pi.
map_amp = 0.05 -- Amplitude of the sinusoidal map.
Nx = 8 -- Cell count (x-direction).
Ny = 8 -- Cell count (y-direction).
L = 1.0 -- Domain size (every direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons (Synge gas with three velocity dimensions, HLLC fluxes): every species collides with
-- the other two.
elc_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }

-- Positrons (RC equation of state, HLLC fluxes).
pos_euler = SrEuler.new { eos = G0.SrEulerEOS.RC, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }

-- Ions (RC equation of state, HLLC fluxes), at rest.
ion_euler = SrEuler.new { eos = G0.SrEulerEOS.RC, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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

  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_euler,

    init = function (t, xn)
      return SrEuler.consVars(elc_euler, n0 * mass_elc, T_elc / mass_elc, u_elc, 0.0, 0.0)
    end,

    collisions = {
      numCrossCollisions = 2,
      collideWith = { "pos", "ion" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },
  },

  pos = Vlasov.FluidSpecies.new {
    charge = charge_pos, mass = mass_elc,
    equation = pos_euler,

    init = function (t, xn)
      return SrEuler.consVars(pos_euler, n0 * mass_elc, T_pos / mass_elc, u_pos, 0.0, 0.0)
    end,

    collisions = {
      numCrossCollisions = 2,
      collideWith = { "elc", "ion" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },
  },

  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    equation = ion_euler,

    init = function (t, xn)
      return SrEuler.consVars(ion_euler, n0 * mass_ion, T_ion / mass_ion, 0.0, 0.0, 0.0)
    end,

    collisions = {
      numCrossCollisions = 2,
      collideWith = { "elc", "pos" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },
  },

  skipField = true,
}

vlasovApp:run()
