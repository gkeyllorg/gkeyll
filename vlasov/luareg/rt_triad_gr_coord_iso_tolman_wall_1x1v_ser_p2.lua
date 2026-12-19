-- Juttner gas in global thermal equilibrium (Tolman) between two reflecting walls around a
-- Schwarzschild black hole, in isotropic coordinates, through the GR triad Vlasov solver (1x1v,
-- collisionless): a slab along the x axis of the Cartesian-like coordinates (the coordinate along
-- the slab is the isotropic radius rho, with r = rho (1 + M / (2 rho))^2), with the walls at the
-- areal radii r = 3 M and r = 10 M. The distribution is A exp(-E / T_inf) in the energy E of a
-- particle, with T_inf = 0.1 m, an exact stationary state (gkyl_gr_stationary,
-- GKYL_GR_STATIONARY_TOLMAN). The walls are at rest with the observers of the momenta (no shift): a
-- particle returns from a wall with its momentum reversed. Figures of merit (serendipity p2, 32 x
-- 64 cells, 527 steps): at t = 20 M the number of particles (the sum of the cell averages of M0)
-- has changed by less than 1e-13 of itself, and M0 and M1 differ from their initial projections by
-- 1.9e-5 and 1.4e-6 of the sum of |M0| (sums over the cells of the differences of the cell
-- averages).
local Vlasov = G0.Vlasov

mass = 1.0 -- Neutral mass.
charge = 0.0 -- Neutral charge.
mass_bh = 1.0 -- Black hole mass M.
r_lo = 3.0 -- Areal radius of the inner wall.
r_up = 10.0 -- Areal radius of the outer wall.
rho_up = 1.0 -- Rest-mass density at the outer wall.
temp_inf = 0.1 -- Temperature far from the hole, T_inf.

-- Coordinates of the walls: the isotropic radius rho of the areal radius r,
-- (r - M + sqrt(r (r - 2 M))) / 2.
x_lo = 0.5 * (r_lo - mass_bh + math.sqrt(r_lo * (r_lo - (2.0 * mass_bh))))
x_up = 0.5 * (r_up - mass_bh + math.sqrt(r_up * (r_up - (2.0 * mass_bh))))
-- Temperature at the outer wall, T_inf / sqrt(1 - 2 M / r_up).
temp_up = temp_inf / math.sqrt(1.0 - (2.0 * mass_bh / r_up))

Nx = 32 -- Cell count (configuration space: x-direction).
Nv = 64 -- Cell count (velocity space: momentum along x).
p_lo = -4.0 -- Lower boundary of the momentum domain.
p_up = 4.0 -- Upper boundary of the momentum domain.
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { x_lo },
  upper = { x_up },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction.

  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Spacetime: a black hole in isotropic coordinates.
  spacetime = Vlasov.Spacetime.new {
    metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = 0.0, coordinates = "isotropic" },
  },

  -- Neutral species.
  neut = Vlasov.Species.new {
    modelID = G0.Model.TriadGR,
    charge = charge, mass = mass,

    -- Velocity space grid.
    lower = { p_lo },
    upper = { p_up },
    cells = { Nv },

    -- Initial conditions.
    numInit = 1,
    projections = {
      {
        projectionID = G0.Projection.GRStationary,
        stationary = {
          state = G0.Stationary.Tolman,
          refPoint = { x_up },
          refDensity = rho_up,
          refPressure = rho_up * temp_up / mass,
        },
      }
    },

    bcx = {
      lower = {
        type = G0.SpeciesBc.bcReflect
      },
      upper = {
        type = G0.SpeciesBc.bcReflect
      }
    },

    evolve = true, -- Evolve species?
    diagnostics = { G0.Moment.M0, G0.Moment.M1 }
  },

  skipField = true,
}

vlasovApp:run()
