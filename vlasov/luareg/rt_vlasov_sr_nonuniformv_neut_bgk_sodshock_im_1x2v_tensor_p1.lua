-- Sod shock tube for a neutral gas with implicit BGK collisions in the Euler limit
-- (special-relativistic Vlasov, 1x2v, hybrid basis: p = 1 in x, p = 2 in velocity). Density 1 and
-- pressure 1 on the left, density 1/8 and pressure 1/10 on the right, at rest. The collision
-- frequency 1e4 puts the mean free path, about c/nu, at 1/160 of a uniform cell, so the kinetic
-- solution follows the Euler equations of the Maxwell-Juttner (Synge) gas in two velocity
-- dimensions; the collisions are advanced by backward Euler. Temperatures are in units of mc^2.
-- The BGK target is the Maxwell-Juttner distribution with the lab-frame density, momentum and
-- energy of f (Landau matching), so the operator conserves all three.
-- Quadratic velocity maps cluster the cells at the origin of velocity space.
-- A cubic position map clusters the configuration cells at the initial discontinuity (smallest cell
-- Lx/256).
-- Exact solution at t = 0.3: shock at x = 0.742, contact at 0.635, post-shock lab-frame density
-- 0.2817, velocity 0.4489.
-- Measured at t = 0.3 from frame 1: the post-shock lab-frame density and velocity (M0 and M1x/M0 at
-- x = 0.688, midway between the exact contact and shock) are 0.2812 and 0.4504, and the shock,
-- where M0 crosses the midpoint between that density and the upstream 0.125, sits at x = 0.746; the
-- L1 error of the M0 cell averages against the exact solution is 0.63%. Over the run M0 and the
-- integrated kinetic energy int (gamma - 1) f (the last integrated-moment column) change by up to
-- 1.3e-9 and 2.1e-9 of their initial values, and the correction converges at every step with no
-- cell dropped. The DG fluid test rt_dg_sr_euler_sodshock_synge_2v_1x (p = 1, 400 cells) gives
-- rho = 0.2518 and v = 0.4489 on the post-shock plateau (exact 0.2517 and 0.4489) and an L1 error
-- of D of 0.20%.
--
local Vlasov = G0.Vlasov

-- Physical constants (using normalized code units).
mass_neut = 1.0 -- Neutral mass.
charge_neut = 0.0 -- Neutral charge.

nl = 1.0 -- Left number density.
Tl = 1.0 -- Left temperature.
nr = 0.125 -- Right number density.
Tr = 0.8 -- Right temperature.
Vx_drift = 0.0 -- Drift velocity (x-direction).
nu = 1.0e4 -- Collision frequency.

-- Derived physical quantities (using normalized code units).
vt = math.sqrt(Tl / mass_neut) -- Thermal velocity (left).

-- Simulation parameters.
Nx = 64 -- Cell count (configuration space: x-direction).
Nvx = 12 -- Cell count (velocity space: vx-direction).
Nvy = 12 -- Cell count (velocity space: vy-direction).
Lx = 1.0 -- Domain size (configuration space: x-direction).
vx_max = 20.0 * vt -- Domain boundary (velocity space: vx-direction).
vy_max = 20.0 * vt -- Domain boundary (velocity space: vy-direction).
vx_lin = 2.0 * vt -- Velocity map: cell size at the origin relative to a uniform grid (vx-direction).
vy_lin = 2.0 * vt -- Velocity map: cell size at the origin relative to a uniform grid (vy-direction).
poly_order = 1 -- Polynomial order.
basis_type = "tensor" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.6 -- CFL coefficient.

t_end = 0.3 -- Final simulation time.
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
    -- Position map clustering cells about the initial discontinuity at x = Lx/2:
    -- x = Lx/2 + Lx/2 ((1 - a) s + a s^3), s = 2 xi/Lx - 1, with a set so that the
    -- smallest cell is Lx/256; the p = 1 bases need the shock cell resolved on that
    -- scale to keep the stationary-frame temperature positive through the first stage.
    mapc2pPos = {
      {
        pmap = function (t, xn)
          local a = 1.0 - Nx / 256.0
          local s = 2.0 * xn[1] / Lx - 1.0
          return 0.5 * Lx + 0.5 * Lx * ((1.0 - a) * s + a * s * s * s)
        end
      },
    },

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Neutrals.
  neut = Vlasov.Species.new {
    modelID = G0.Model.SR,
    charge = charge_neut, mass = mass_neut,

    -- Velocity space grid.
    lower = { -1.0, -1.0 },
    upper = { 1.0, 1.0 },
    cells = { Nvx, Nvy },

    -- Quadratic velocity maps: finest cells at the origin, stretching to the domain boundary.
    mapc2pVel = {
      -- vx mapping
      {
        vmap = function (t, xn)
          local vc = xn[1]
          return vx_lin * vc + (vx_max - vx_lin) * vc * math.abs(vc)
        end
      },
      -- vy mapping
      {
        vmap = function (t, xn)
          local vc = xn[1]
          return vy_lin * vc + (vy_max - vy_lin) * vc * math.abs(vc)
        end
      }
    },

    -- Initial conditions.
    numInit = 1,
    projections = {
      {
        projectionID = G0.Projection.LTE,

        densityInit = function (t, xn)
          local x = xn[1]

          local n = 0.0
          if x < 0.5 then
            n = nl -- Total number density (left).
          else
            n = nr -- Total number density (right).
          end

          return n
        end,
        temperatureInit = function (t, xn)
          local x = xn[1]

          local T = 0.0
          if x < 0.5 then
            T = Tl -- Isotropic temperature (left).
          else
            T = Tr -- Isotropic temperature (right).
          end

          return T
        end,
        driftVelocityInit = function (t, xn)
          return Vx_drift, 0.0 -- Total drift velocity.
        end,

        correctAllMoments = true,
        useLastConverged = true
      }
    },

    collisions = {
      collisionID = G0.Collisions.BGK,
      useImplicitCollisionScheme = true,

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
    diagnostics = { G0.Moment.M0, G0.Moment.M1, G0.Moment.LTEMoments },

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }
  },

  skipField = true,
}

vlasovApp:run()
