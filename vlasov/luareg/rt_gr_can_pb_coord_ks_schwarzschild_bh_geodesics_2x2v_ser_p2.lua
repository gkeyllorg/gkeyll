-- Geodesic motion of a phase-space blob on a bound orbit in the Schwarzschild equatorial plane
-- through the general-relativistic canonical Poisson-bracket solver (2x2v, collisionless). The
-- Hamiltonian is H = alpha sqrt(1 + gamma^ij p_i p_j) - beta^i p_i with the lapse, shift and
-- spatial metric of a black hole of mass M = 1 in Kerr-Schild coordinates (alpha = (1 +
-- 2M/r)^(-1/2), beta^r = 2M/(r + 2M), gamma^rr = 1/(1 + 2M/r)); the blob is released at the
-- apoapsis r = 15 of the strongly relativistic bound orbit with semi-latus rectum 7.5 and
-- eccentricity 0.5 (angular momentum L = 3.64, energy E = 0.958, periapsis 5), where the covariant
-- radial momentum of these coordinates is p_r = 2 M E/(r - 2M) = 0.147, and its centroid must
-- follow the geodesic integrated from the same Hamiltonian for t = 30 (Kerr-Schild time). Twin of
-- rt_gr_can_pb_coord_bl_schwarzschild_bh_geodesics_2x2v (Boyer-Lindquist coordinates). Over that
-- time the geodesic only begins its infall, from (r, theta) = (15, pi) to (14.517, 2.693), while a
-- Newtonian orbit with the same angular momentum would reach (14.768, 2.651). Figures of merit
-- (serendipity p2, 8 x 12 x 10 x 10 cells, 392 steps): at t = 30 the centroid of the density (mean
-- r and theta weighted by M0 dr dtheta, integrated exactly over the DG polynomials) is at (14.368,
-- 2.670), i.e. 0.149 inside the geodesic in r and 0.023 rad ahead of it in theta (further along the
-- orbit), against 0.40 in r for the Newtonian orbit; 2.0% of the mass is lost through the walls.
-- The offset from the geodesic is that of the blob, not of the solver: a cloud of 4e5 geodesics of
-- the same Hamiltonian drawn from the Gaussian of the blob (cut to the grid, removed at the walls)
-- has its centroid at (14.368, 2.669), with a statistical error of 0.004 in r, and loses 2.0%.
local Vlasov = G0.Vlasov

mass = 1.0 -- Neutral mass.
charge = 0.0 -- Neutral charge.
bh_mass = 1.0 -- Mass of the black hole (geometric units).
latus_rectum = 7.5 -- Semi-latus rectum of the orbit (bound orbits need p > 6 + 2e).
eccentricity = 0.5 -- Eccentricity of the orbit.

Nr = 8 -- Cell count (configuration space: radial direction).
Ntheta = 12 -- Cell count (configuration space: angular direction).
Nvr = 10 -- Cell count (velocity space: radial momentum).
Nvtheta = 10 -- Cell count (velocity space: angular momentum).
r_min = 3.0 -- Lower radius of the domain.
r_max = 20.0 -- Upper radius of the domain.
pr_mid = 0.15 -- Centre of the radial momentum domain (the orbit starts with p_r = 0.147).
vr_max = 0.5 -- Half-width of the radial momentum domain.
ptheta_lo = -4.4 -- Lower boundary of the angular-momentum domain.
ptheta_hi = -2.9 -- Upper boundary of the angular-momentum domain (orbit: p_theta = -3.64).
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 30.0 -- Final simulation time.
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
  lower = { r_min, 0.0 },
  upper = { r_max, 2.0 * math.pi },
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
    coordinates = { "r", "phi" },

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Spacetime: a black hole without spin in Kerr-Schild coordinates.
  spacetime = Vlasov.Spacetime.new {
    metric = Vlasov.Spacetime.BlackHole.new { mass = bh_mass },
  },

  -- Neutral species.
  neut = Vlasov.Species.new {
    modelID = G0.Model.CanonicalPBGR,
    charge = charge, mass = mass,

    -- Velocity space grid.
    lower = { pr_mid - vr_max, ptheta_lo },
    upper = { pr_mid + vr_max, ptheta_hi },
    cells = { Nvr, Nvtheta },

    -- Initial conditions.
    numInit = 1,
    projections = {
      {
        projectionID = G0.Projection.Func,
        init = function (t, xn)
          local q_r, q_theta = xn[1], xn[2]
          local p_r_dot, p_theta_dot = xn[3], xn[4]
          local M, lr, e = bh_mass, latus_rectum, eccentricity
          local dr, dtheta = (r_max - r_min) / Nr, 2.0 * math.pi / Ntheta
          local dpr, dptheta = 2.0 * vr_max / Nvr, (ptheta_hi - ptheta_lo) / Nvtheta

          -- Conserved angular momentum and energy of the bound orbit (p, e), released at apoapsis.
          local L = math.sqrt((M * lr * lr) / (lr - (M * (3.0 + (e * e)))))
          local E = math.sqrt(1.0 - ((L * L) / (lr * lr * lr)) * (lr - (4.0 * M)) * (1.0 - (e * e)))
          -- At the apoapsis the covariant radial momentum of Kerr-Schild coordinates is
          -- 2 M E / (r - 2 M).
          local r0, theta0, ptheta0 = lr / (1.0 - e), math.pi, -L
          local pr0 = 2.0 * M * E / (r0 - 2.0 * M)

          -- Gaussian blob on the orbit: sigma of half a cell in position and one cell in momentum.
          local g = math.exp(-0.5 * (q_r - r0) * (q_r - r0) / (0.25 * dr * dr)) *
            math.exp(-0.5 * (q_theta - theta0) * (q_theta - theta0) / (0.25 * dtheta * dtheta)) *
            math.exp(-0.5 * (p_r_dot - pr0) * (p_r_dot - pr0) / (dpr * dpr)) *
            math.exp(-0.5 * (p_theta_dot - ptheta0) * (p_theta_dot - ptheta0) / (dptheta * dptheta))
          return g
        end
      }
    },

    bcx = {
      lower = {
        type = G0.SpeciesBc.bcAbsorb
      },
      upper = {
        type = G0.SpeciesBc.bcAbsorb
      }
    },

    evolve = true, -- Evolve species?
    diagnostics = { G0.Moment.M0, G0.Moment.M1, G0.Moment.EnergyMoment }
  },

  skipField = true,
}

vlasovApp:run()
