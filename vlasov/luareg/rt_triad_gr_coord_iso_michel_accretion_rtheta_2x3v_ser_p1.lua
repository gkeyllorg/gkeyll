-- Michel accretion of a Juttner gas onto a Schwarzschild black hole in isotropic coordinates (the
-- areal radius is r = rho psi^2 with psi = 1 + M/(2 rho)) through the GR triad Vlasov solver with
-- implicit BGK collisions (2x3v, the rho and theta directions of the spherical chart with a single
-- reflecting theta cell about the equator, on cubic velocity maps). The exact transonic Michel
-- solution with sonic radius 8 M (temperature 0.037 at r = 15 M rising to 0.088 at r = 4 M, radial
-- four-velocity U^r -0.14 to -0.45; the observers of these coordinates are at rest and see the gas
-- fall at the four-velocity -0.15 to -0.63, so the map of the radial momentum is centred on -0.4
-- and reaches -2.4: the distribution of a gas that moves at this speed has a long tail along its
-- motion, 1e-2 of its peak at a momentum of -1.9 and 6e-4 at -2.4 in the innermost cell) is the
-- initial state (the Michel state of gkyl_gr_stationary, GKYL_GR_STATIONARY_MICHEL, projected as a
-- local thermal equilibrium); both radial boundaries, at the areal radii r = 4 M and 15 M (rho =
-- 2.914 M and 13.982 M), hold the Michel state: these coordinates end at the horizon, and outside
-- of it collisions can scatter a particle back out, so an absorbing edge is not the flow into the
-- hole. This variant runs the serendipity p = 1 hybrid basis on a coarser grid and shorter run (t =
-- 5 M) than the radial driver and must reproduce it at equal resolution. The accretion rate r^2 n
-- U^r computed from the rest-frame LTE moments must equal the exact -16 M^2 at every radius, and
-- the profile must stay stationary over the run. Twin of
-- rt_triad_gr_coord_ks_michel_accretion_rtheta_2x3v (Kerr-Schild coordinates, through the horizon).
-- Figures of merit (serendipity p1 hybrid, 10 x 1 x 6 x 6 x 6 cells on cubic velocity maps): the
-- accretion rate r^2 n U^r from the rest-frame LTE moments is -16.010 at t = 0 (exact -16, constant
-- in r to 2.0e-3) and -16.05 at t = 5 M (constant to 1.6e-2); over the run the density, temperature
-- and drift profiles change by at most 1.2e-2, 2.2e-2 and 8.5e-3 inside r = 12 M; the mass changes
-- by -3.3e-4.
local Vlasov = G0.Vlasov

mass = 1.0 -- Neutral mass.
charge = 0.0 -- Neutral charge.
mass_bh = 1.0 -- Black hole mass M.
nu = 15000.0 -- Collision frequency.
r_sonic = 8.0 -- Sonic radius.
n_sonic = 1.0 -- Rest-frame number density at the sonic radius.
vt = 1.0 -- Momentum scale (units of m c).

Nr = 10 -- Cell count (configuration space: radial direction).
Ntheta = 1 -- Cell count (configuration space: polar direction).
Nvr = 6 -- Cell count (velocity space: radial momentum).
Nvtheta = 6 -- Cell count (velocity space: polar momentum).
Nvphi = 6 -- Cell count (velocity space: azimuthal momentum).
dtheta = 0.1 -- Polar extent of the single cell about the equator.
rad_min = 4.0 -- Areal radius of the inner edge.
rad_max = 15.0 -- Areal radius of the outer edge.
-- Edges: the isotropic radius of the areal radius r, (r - M + sqrt(r (r - 2 M))) / 2.
r_min = 0.5 * (rad_min - mass_bh + math.sqrt(rad_min * (rad_min - 2.0 * mass_bh))) -- Inner radius (fixed to the Michel state).
r_max = 0.5 * (rad_max - mass_bh + math.sqrt(rad_max * (rad_max - 2.0 * mass_bh))) -- Outer radius (fixed to the Michel state).
vr_max = 2.0 * vt -- Half-width of the radial momentum domain.
pr_mid = -0.4 * vt -- Centre of the map of the radial momentum.
vtheta_max = 1.5 * vt -- Domain boundary (velocity space: polar momentum).
vphi_max = 1.5 * vt -- Domain boundary (velocity space: azimuthal momentum).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 5.0 -- Final simulation time.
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
  lower = { r_min, (math.pi / 2.0) - (dtheta / 2.0) },
  upper = { r_max, (math.pi / 2.0) + (dtheta / 2.0) },
  cells = { Nr, Ntheta },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    chart = "spherical",

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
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
    lower = { -vr_max, -vtheta_max, -vphi_max },
    upper = { vr_max, vtheta_max, vphi_max },
    cells = { Nvr, Nvtheta, Nvphi },
    -- Cubic velocity maps: linear core at the centre of the map, stretched tails.
    mapc2pVel = {
      { vmap = function (t, xn)
        local vc = xn[1]
        return pr_mid + vc * (1.0 + 1.5 * (vc / vr_max) * (vc / vr_max)) / (1.0 + 1.5)
      end },
      { vmap = function (t, xn)
        local vc = xn[1]
        return vc * (1.0 + 1.5 * (vc / vtheta_max) * (vc / vtheta_max)) / (1.0 + 1.5)
      end },
      { vmap = function (t, xn)
        local vc = xn[1]
        return vc * (1.0 + 1.5 * (vc / vphi_max) * (vc / vphi_max)) / (1.0 + 1.5)
      end },
    },

    -- Initial conditions.
    numInit = 1,
    projections = {
      {
        projectionID = G0.Projection.GRStationary,
        stationary = {
          state = G0.Stationary.Michel,
          refDensity = n_sonic,
          sonicRadius = r_sonic,
        },
        correctAllMoments = true,
        iterationEpsilon = 0.0,
        maxIterations = 0,
        useLastConverged = false
      }
    },

    collisions = {
      collisionID = G0.Collisions.BGK,
      selfNu = function (t, xn)
        return nu -- Collision frequency.
      end,
      useImplicitCollisionScheme = true
    },
    correct = {
      correctAllMoments = true,
      iterationEpsilon = 1e-12,
      maxIterations = 100,
      useLastConverged = false
    },

    bcx = {
      lower = {
        type = G0.SpeciesBc.bcFixedFunc
      },
      upper = {
        type = G0.SpeciesBc.bcFixedFunc
      }
    },

    bcy = {
      lower = {
        type = G0.SpeciesBc.bcReflect
      },
      upper = {
        type = G0.SpeciesBc.bcReflect
      }
    },

    evolve = true, -- Evolve species?
    diagnostics = { G0.Moment.M0, G0.Moment.M1, G0.Moment.LTEMoments, G0.Moment.EnergyMoment }
  },

  skipField = true,
}

vlasovApp:run()
