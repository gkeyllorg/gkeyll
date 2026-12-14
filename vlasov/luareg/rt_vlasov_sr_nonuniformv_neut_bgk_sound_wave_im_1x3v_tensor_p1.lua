-- Sound wave in a relativistically hot neutral gas with implicit BGK collisions in the Euler limit
-- (special-relativistic Vlasov, 1x3v, hybrid basis: p = 1 in x, p = 2 in velocity): a right-going
-- eigenmode of the linearized Euler equations of the Maxwell-Juttner (Synge) gas in three velocity
-- dimensions about a gas at rest with density 1 and temperature 1, n = 1 + w, p = 1 + c_s^2 h w,
-- drift velocity v_x = c_s w with w = 10^-4 cos(2 pi x), one wavelength in a periodic domain of 16
-- cells, run for two wave periods, t = 2/c_s. The collision frequency 1e4 puts the mean free path,
-- about c/nu, at 10^-4 of the wavelength; the collisions are advanced by backward Euler.
-- Temperatures are in units of mc^2.
-- The sound speed is c_s = sqrt(Theta h'/(h (h' - 1))) = 0.55854, with the specific enthalpy h =
-- K_3(1/Theta)/K_2(1/Theta) = 4.3704 at Theta = 1 and h' its derivative in Theta.
-- The BGK target is the Maxwell-Juttner distribution with the lab-frame density, momentum and
-- energy of f (Landau matching), so the operator conserves all three.
-- Quadratic velocity maps cluster the cells at the origin of velocity space.
-- Measured from frames 0 and 1: the k = 2 pi Fourier mode of M0 (from the p = 1 expansions) returns
-- with a phase change that gives the phase speed c_s (1 - 2.6e-3) and with 0.98803 of its
-- amplitude, and the cell averages of M0 differ from the initial ones by 3.4e-2 of the L1 norm of
-- the initial wave. Over the run the integrated M0 changes by less than 2e-14 (round-off), and the
-- momentum and kinetic energy int (gamma - 1) f (the last integrated-moment column) by less than
-- the moment-correction tolerance, 1e-12, of M0 m c and the kinetic energy. The DG fluid test
-- rt_dg_sr_euler_sound_wave_synge_3v_1x (p = 1, 32 cells) gives the phase speed c_s (1 + 5.8e-6)
-- and 0.99858 of the amplitude.
--
local Vlasov = G0.Vlasov

-- Physical constants (using normalized code units).
mass_neut = 1.0 -- Neutral mass.
charge_neut = 0.0 -- Neutral charge.

n0 = 1.0 -- Background number density.
T0 = 1.0 -- Background temperature (units of the rest-mass energy).
h0 = 4.3704411746314179 -- Specific enthalpy of the background.
cs = 0.55854238234650024 -- Sound speed of the background.
eps_amp = 1.0e-4 -- Relative amplitude of the density perturbation.
nu = 1.0e4 -- Collision frequency.

-- Derived physical quantities (using normalized code units).
vt = math.sqrt(T0 / mass_neut) -- Thermal velocity.

-- Simulation parameters.
Nx = 16 -- Cell count (configuration space: x-direction).
Nvx = 6 -- Cell count (velocity space: vx-direction).
Nvy = 6 -- Cell count (velocity space: vy-direction).
Nvz = 6 -- Cell count (velocity space: vz-direction).
Lx = 1.0 -- Domain size (configuration space: x-direction).
vx_max = 20.0 * vt -- Domain boundary (velocity space: vx-direction).
vy_max = 20.0 * vt -- Domain boundary (velocity space: vy-direction).
vz_max = 20.0 * vt -- Domain boundary (velocity space: vz-direction).
vx_lin = 2.0 * vt -- Velocity map: cell size at the origin relative to a uniform grid (vx-direction).
vy_lin = 2.0 * vt -- Velocity map: cell size at the origin relative to a uniform grid (vy-direction).
vz_lin = 2.0 * vt -- Velocity map: cell size at the origin relative to a uniform grid (vz-direction).
poly_order = 1 -- Polynomial order.
basis_type = "tensor" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 2.0 * Lx / cs -- Final simulation time (two wave periods).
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

  -- Neutrals.
  neut = Vlasov.Species.new {
    modelID = G0.Model.SR,
    charge = charge_neut, mass = mass_neut,

    -- Velocity space grid.
    lower = { -1.0, -1.0, -1.0 },
    upper = { 1.0, 1.0, 1.0 },
    cells = { Nvx, Nvy, Nvz },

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
      },
      -- vz mapping
      {
        vmap = function (t, xn)
          local vc = xn[1]
          return vz_lin * vc + (vz_max - vz_lin) * vc * math.abs(vc)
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

          local wave = eps_amp * math.cos(2.0 * math.pi * x / Lx)

          return n0 * (1.0 + wave) -- Total number density.
        end,
        temperatureInit = function (t, xn)
          local x = xn[1]

          local wave = eps_amp * math.cos(2.0 * math.pi * x / Lx)

          return (T0 + cs * cs * h0 * wave) / (1.0 + wave) -- Isotropic temperature.
        end,
        driftVelocityInit = function (t, xn)
          local x = xn[1]

          local vx = cs * eps_amp * math.cos(2.0 * math.pi * x / Lx)

          return vx / math.sqrt(1.0 - vx * vx), 0.0, 0.0 -- Total drift velocity (spatial four-velocity).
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
    diagnostics = { G0.Moment.M0, G0.Moment.M1, G0.Moment.LTEMoments }
  },

  skipField = true,
}

vlasovApp:run()
