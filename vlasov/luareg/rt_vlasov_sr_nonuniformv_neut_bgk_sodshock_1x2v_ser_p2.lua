-- Sod shock tube for a neutral gas with BGK collisions (special-relativistic Vlasov, 1x2v).
-- Density 1 and pressure 1 on the left, density 1/8 and pressure 1/10 on the right, at rest. The
-- collision frequency puts the mean free path, about c/nu, at two thirds of a uniform cell.
-- Temperatures are in units of mc^2, so
-- the gas is relativistically hot; the reference is the exact Riemann solution of the
-- Maxwell-Juttner gas.
-- The BGK target is the Maxwell-Juttner distribution with the lab-frame density, momentum and
-- energy of f (Landau matching), so the operator conserves all three: the integrated kinetic energy
-- int (gamma - 1) f (the last integrated-moment column) changes by 2.2e-7 of its initial value over
-- this run. Quadratic velocity maps cluster the cells at the origin of velocity space. A cubic
-- position map clusters the configuration cells at the initial discontinuity (smallest cell Lx/256,
-- about half a mean free path), which the p = 1 bases need to keep the stationary-frame temperature
-- positive through the first stage. Exact solution at t = 0.3: shock at x = 0.742, contact at
-- 0.635, post-shock lab-frame density 0.282, velocity 0.449. Measured at t = 0.3 from frame 1: the
-- post-shock lab-frame density and velocity (M0 and M1x/M0 at x = 0.688, midway between the exact
-- contact and shock) are 0.288 and 0.452, and the shock, where M0 crosses the midpoint between that
-- density and the upstream 0.125, sits at x = 0.742.
-- rt_vlasov_sr_nonuniformv_neut_bgk_sodshock_im_1x2v runs the problem in the Euler limit.
local Vlasov = G0.Vlasov

-- Physical constants (using normalized code units).
mass_neut = 1.0 -- Neutral mass.
charge_neut = 0.0 -- Neutral charge.

nl = 1.0 -- Left number density.
Tl = 1.0 -- Left temperature.
nr = 0.125 -- Right number density.
Tr = 0.8 -- Right temperature.
Vx_drift = 0.0 -- Drift velocity (x-direction).
nu = 100.0 -- Collision frequency.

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
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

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
    -- smallest cell is Lx/256 (about half a mean free path); the p = 1 bases need the
    -- shock cell resolved on that scale to keep the stationary-frame temperature
    -- positive through the first stage.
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
