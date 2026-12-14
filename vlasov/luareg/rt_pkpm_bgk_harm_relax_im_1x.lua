-- Relaxation of first-harmonic perturbations under BGK self-collisions with the PKPM system of
-- equations (1x, normalized parallel velocity w = v_par/xi), implicit update: the backward-Euler
-- twin of rt_pkpm_bgk_harm_relax_1x.c at 50 times its collision frequency.
-- Two homogeneous neutral species start from a unit Maxwellian, F = G = M(w), with a small first
-- gyroangle harmonic about a static magnetic field along x. Species drift carries M0_y = a w M and
-- N_y = 2 M0_y, the reduced moments of f = f_M (1 + a v_par v_y). Species heat carries only N_y = 2
-- a M, the reduced moments of f = f_M (1 + a v_y (v_perp^2/2 - 2)), a perpendicular heat flux with
-- no perpendicular drift. Collision frequency 50, run for 25 collision times in 10 steps, with nu
-- dt = 2.62 (2.01 in the last two).
-- Figures of merit (2 x 32 cells, to t = 0.5): the harmonic moments are w integrals of the M0_perp
-- and N_perp blocks of the distribution frames (no moment output carries them); the 10 frames
-- sample the decay at their step times. The relaxation takes one backward-Euler step in each
-- SSP-RK3 stage, over the time weight of the stage, so with z = nu dt a step multiplies each
-- harmonic moment by R(z) = [1/3 + (2/3) (3/4 + (1/4)/(1 + z))/(1 + z/4)]/(1 + 2 z/3). int w M0_y
-- dw, int w N_y dw and int N_y dw follow the product of R(nu dt) over the steps to round-off (below
-- 2e-14, relative) at every frame, down to 1.0367e-6 of their initial values (the exact exponential
-- would give 1.4e-11). int M0_perp dw = 0 holds to round-off.
local Vlasov = G0.Vlasov

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass = 1.0 -- Species mass.
charge = 0.0 -- Species charge.

n0 = 1.0 -- Reference number density.
nu = 50.0 -- Collision frequency.
a_drift = 0.1 -- Amplitude of the drift-like first harmonic.
a_heat = 0.05 -- Amplitude of the heat-flux-like first harmonic.
B0 = 1.0 -- Magnetic field along x (sets the field direction b).


-- Simulation parameters.
Nx = 2 -- Cell count (configuration space: x-direction).
Nvx = 32 -- Cell count (velocity space: normalized parallel velocity w).
Lx = 2.5 -- Domain size (configuration space: x-direction).
vx_max = 8.0 -- Domain boundary (velocity space: w = v_par/xi).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 0.5 -- Final simulation time.
num_frames = 10 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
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
  decompCuts = { 1 }, -- Cuts in each coordinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },

  -- Species seeded with the drift-like first harmonic.
  drift = Vlasov.PKPMSpecies.new {
    charge = charge, mass = mass,

    kinetic = {
      -- Velocity space grid.
      lower = { -vx_max },
      upper = { vx_max },
      cells = { Nvx },

      -- Initial conditions.
      numInit = 1,
      projections = {
        {
          projectionID = G0.Projection.Func,

          init = function (t, xn)
            local w = xn[2]
            local F = math.exp(-0.5 * w * w) / math.sqrt(2.0 * pi) -- Unit Maxwellian in w.

            local M0_y = a_drift * w * F -- Reduced moment of f = f_M (1 + a w z_y).

            return F, F, 0.0, M0_y, 0.0, 0.0, 2.0 * M0_y, 0.0
          end
        }
      },

      collisions = {
        collisionID = G0.Collisions.BGK,
        useImplicitCollisionScheme = true,

        selfNu = function (t, xn)
          return nu
        end
      }
    },

    fluid = {
      -- Initial conditions.
      init = function (t, xn)
        local rho = mass * n0 -- Mass density.

        return rho, 0.0, 0.0, 0.0, 1.5 * rho
      end
    },

    evolve = true -- Evolve species?
  },

  -- Species seeded with the heat-flux-like first harmonic.
  heat = Vlasov.PKPMSpecies.new {
    charge = charge, mass = mass,

    kinetic = {
      -- Velocity space grid.
      lower = { -vx_max },
      upper = { vx_max },
      cells = { Nvx },

      -- Initial conditions.
      numInit = 1,
      projections = {
        {
          projectionID = G0.Projection.Func,

          init = function (t, xn)
            local w = xn[2]
            local F = math.exp(-0.5 * w * w) / math.sqrt(2.0 * pi) -- Unit Maxwellian in w.

            -- The reduced moments of f = f_M (1 + a z_y (z^2/2 - 2)), which has no M0_perp.
            return F, F, 0.0, 0.0, 0.0, 0.0, 2.0 * a_heat * F, 0.0
          end
        }
      },

      collisions = {
        collisionID = G0.Collisions.BGK,
        useImplicitCollisionScheme = true,

        selfNu = function (t, xn)
          return nu
        end
      }
    },

    fluid = {
      -- Initial conditions.
      init = function (t, xn)
        local rho = mass * n0 -- Mass density.

        return rho, 0.0, 0.0, 0.0, 1.5 * rho
      end
    },

    evolve = true -- Evolve species?
  },

  -- Field.
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      return 0.0, 0.0, 0.0, B0, 0.0, 0.0, 0.0, 0.0
    end,

    evolve = false, -- Evolve field?
    elcErrorSpeedFactor = 0.0,
    mgnErrorSpeedFactor = 0.0
  }
}

vlasovApp:run()
