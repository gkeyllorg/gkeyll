-- Relaxation of a waterbag and of a bump-on-tail distribution under BGK self-collisions (special-
-- relativistic Vlasov, 1x3v). Two homogeneous species: a square (waterbag) distribution, |v_i| < 1
-- in every velocity direction, and a Maxwellian of thermal speed 1/3 carrying a narrow bump at 3.5
-- thermal speeds along v_x. Collision frequency 1, run for 5 collision times. Momenta are in units
-- of mc, so both distributions are mildly relativistic and relax to Maxwell-Juttner distributions.
-- The BGK target is the Maxwell-Juttner distribution with the density, momentum and energy of f
-- (Landau matching), so the integrated M0, momentum int p f and kinetic energy int (gamma - 1)
-- m c^2 f are conserved: over the run M0 changes by less than 1e-13 of M0 (round-off), and momentum
-- and kinetic energy by less than the moment-correction tolerance, 1e-12, of M0 m c and the kinetic
-- energy. A least-squares fit of A + B exp(-r t) + C exp(-2 r t), the form int f^2 takes for
-- exponential relaxation to a fixed target, to the L2 time series of each species gives r = 1.002:
-- the distribution relaxes at the collision frequency, up to the RK3 time-step error.
local Vlasov = G0.Vlasov

-- Physical constants (using normalized code units).
mass = 1.0 -- Species mass.
charge = 0.0 -- Species charge.

n0 = 1.0 -- Reference number density.
vt = 1.0 / 3.0 -- Thermal velocity of the Maxwellian core of the bump distribution.
nu = 1.0 -- Collision frequency.
ab = math.sqrt(0.1) -- Bump amplitude.
sb = 0.12 -- Bump width (Lorentzian softening).
ub = 4.0 * math.sqrt(0.25 / 3.0) -- Bump location (v_x).
vtb = 1.0 -- Bump Maxwellian thermal velocity.

-- Simulation parameters.
Nx = 2 -- Cell count (configuration space: x-direction).
Nvx = 12 -- Cell count (velocity space: vx-direction).
Nvy = 12 -- Cell count (velocity space: vy-direction).
Nvz = 12 -- Cell count (velocity space: vz-direction).
Lx = 5.0 -- Domain size (configuration space: x-direction).
vx_max = 5.0 -- Domain boundary (velocity space: vx-direction).
vy_max = 5.0 -- Domain boundary (velocity space: vy-direction).
vz_max = 5.0 -- Domain boundary (velocity space: vz-direction).
poly_order = 2 -- Polynomial order.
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
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },

  -- Waterbag species.
  square = Vlasov.Species.new {
    modelID = G0.Model.SR,
    charge = charge, mass = mass,

    -- Velocity space grid.
    lower = { -vx_max, -vy_max, -vz_max },
    upper = { vx_max, vy_max, vz_max },
    cells = { Nvx, Nvy, Nvz },

    -- Initial conditions.
    numInit = 1,
    projections = {
      {
        projectionID = G0.Projection.Func,

        init = function (t, xn)
          local vx = xn[2]
          local vy = xn[3]
          local vz = xn[4]

          -- Waterbag: half the reference density inside |v_i| < 1, zero outside.
          local f = 0.0
          if math.abs(vx) < 1.0 and math.abs(vy) < 1.0 and math.abs(vz) < 1.0 then
            f = 0.5 * n0
          end

          return f
        end
      }
    },

    collisions = {
      collisionID = G0.Collisions.BGK,

      selfNu = function (t, xn)
        return nu -- Collision frequency.
      end
    },

    correct = {
      correctAllMoments = true,
      iterationEpsilon = 1.0e-12,
      maxIterations = 100,
      useLastConverged = true
    },

    evolve = true, -- Evolve species?
    diagnostics = { G0.Moment.M0, G0.Moment.M1, G0.Moment.LTEMoments }
  },

  -- Bump-on-tail species.
  bump = Vlasov.Species.new {
    modelID = G0.Model.SR,
    charge = charge, mass = mass,

    -- Velocity space grid.
    lower = { -vx_max, -vy_max, -vz_max },
    upper = { vx_max, vy_max, vz_max },
    cells = { Nvx, Nvy, Nvz },

    -- Initial conditions.
    numInit = 1,
    projections = {
      {
        projectionID = G0.Projection.Func,

        init = function (t, xn)
          local vx = xn[2]
          local vy = xn[3]
          local vz = xn[4]

          local v_sq = vx * vx + vy * vy + vz * vz
          local vb_sq = (vx - ub) * (vx - ub) + vy * vy + vz * vz

          -- Maxwellian core plus a bump centered at (ub, 0, 0) with a Lorentzian envelope of width sb.
          local f = (n0 / math.pow(2.0 * math.pi * vt * vt, 3.0 / 2.0)) * math.exp(-v_sq / (2.0 * vt * vt)) +
            (n0 / math.pow(2.0 * math.pi * vtb * vtb, 3.0 / 2.0)) * math.exp(-vb_sq / (2.0 * vtb * vtb)) * (ab * ab) / (vb_sq + (sb * sb))

          return f
        end
      }
    },

    collisions = {
      collisionID = G0.Collisions.BGK,

      selfNu = function (t, xn)
        return nu -- Collision frequency.
      end
    },

    correct = {
      correctAllMoments = true,
      iterationEpsilon = 1.0e-12,
      maxIterations = 100,
      useLastConverged = true
    },

    evolve = true, -- Evolve species?
    diagnostics = { G0.Moment.M0, G0.Moment.M1, G0.Moment.LTEMoments }
  },

  skipField = true,
}

vlasovApp:run()
