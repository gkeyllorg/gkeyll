-- Two-stream instability with the Vlasov-Maxwell system (1x1v).
-- Two counter-streaming Maxwellian electron beams (drift +-4 vt, n0/2 each, lambda_D = 1) on a
-- neutralizing ion background are perturbed in density at k lambda_D = 0.1 with amplitude 1e-5; the
-- electric field follows from Gauss's law. LBO self-collisions at nu = 1e-4 omega_pe act on the
-- electrons.
-- Kinetic linear theory: a purely growing mode with gamma = 0.2770 omega_pe (cold-beam limit
-- 0.308).
-- Figures of merit (serendipity p2, 64 x 32 cells): W_E = (epsilon_0/2) int E_x^2 dx (the
-- field-energy diagnostic) grows at gamma = 0.2734 over t = 20-40 and saturates at t = 45.6 with
-- W_E = 27.8 at t = 50; electron number conserved to round-off (below 1e-12).

local Vlasov = G0.Vlasov

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.

n0 = 1.0 -- Reference number density.
vt = 1.0 -- Thermal velocity.
Vx_drift = 4.0 -- Drift velocity (x-direction).
lambda_D = 1.0 -- Electron Debye length.

alpha = 1.0e-5 -- Applied perturbation amplitude.
nu = 1.0e-4 -- Collision frequency (units of the plasma frequency).

-- Derived physical quantities (using normalized code units).
T = (vt * vt) * mass_elc -- Temperature.

kx = 0.1 / lambda_D -- Perturbed wave number (x-direction).
omega_pe = vt / lambda_D -- Electron plasma frequency.

-- Simulation parameters.
Nx = 64 -- Cell count (configuration space: x-direction).
Nvx = 32 -- Cell count (velocity space: vx-direction).
Lx = 2.0 * pi / kx -- Domain size (configuration space: x-direction).
vx_max = 16.0 * vt -- Domain boundary (velocity space: vx-direction).
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.6 -- CFL coefficient.

t_end = 50.0 / omega_pe -- Final simulation time.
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
  lower = { -0.5 * Lx },
  upper = { 0.5 * Lx },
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

  -- Electrons.
  elc = Vlasov.Species.new {
    modelID = G0.Model.Default,
    charge = charge_elc, mass = mass_elc,
    
    -- Velocity space grid.
    lower = { -vx_max },
    upper = { vx_max },
    cells = { Nvx },

    -- Initial conditions.
    numInit = 2,
    projections = {
      -- Two counter-streaming Maxwellians.
      {
        projectionID = G0.Projection.LTE,

        densityInit = function (t, xn)
          local x = xn[1]

          local n = 0.5 * (1.0 + alpha * math.cos(kx * x)) * n0 -- Total number density.
          return n
        end,
        temperatureInit = function (t, xn)
          return T -- Isotropic temperature.
        end,
        driftVelocityInit = function (t, xn)
          return Vx_drift -- Total left-going drift velocity.
        end,

        correctAllMoments = true
      },
      {
        projectionID = G0.Projection.LTE,

        densityInit = function (t, xn)
          local x = xn[1]

          local n = 0.5 * (1.0 + alpha * math.cos(kx * x)) * n0 -- Total number density.
          return n
        end,
        temperatureInit = function (t, xn)
          return T -- Isotropic temperature.
        end,
        driftVelocityInit = function (t, xn)
          return -Vx_drift -- Total right-going drift velocity.
        end,

        correctAllMoments = true
      }
    },

    collisions = {
      collisionID = G0.Collisions.LBO,
      selfNu = function (t, xn)
        return nu * omega_pe -- Collision frequency.
      end,
    },

    evolve = true, -- Evolve species?
    diagnostics = { G0.Moment.M0, G0.Moment.M1, G0.Moment.M2  }
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local Ex = -alpha * math.sin(kx * x) / kx -- Total electric field (x-direction).
      local Ey = 0.0 -- Total electric field (y-direction).
      local Ez = 0.0 -- Total electric field (z-direction).

      local Bx = 0.0 -- Total magnetic field (x-direction).
      local By = 0.0 -- Total magnetic field (y-direction).
      local Bz = 0.0 -- Total magnetic field (z-direction).

      return Ex, Ey, Ez, Bx, By, Bz, 0.0, 0.0
    end,
    
    evolve = true, -- Evolve field?
    elcErrorSpeedFactor = 0.0,
    mgnErrorSpeedFactor = 0.0
  }
}

vlasovApp:run()
