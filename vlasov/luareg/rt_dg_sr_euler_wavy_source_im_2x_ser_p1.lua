-- Uniform drifting gas heated by an LTE source and relaxed by the implicit temperature source with
-- the DG SR Euler solver on a mapped grid (2x), on the non-orthogonal map of
-- rt_dg_euler_wavy_free_stream_2x, x = u + a sin(2 pi u) sin(2 pi v),
-- y = v - a sin(2 pi u) sin(4 pi v), a = 0.05, periodic in both directions; the special
-- relativistic counterpart of rt_dg_euler_wavy_source_im_2x, with the gas and the source drifting
-- at the spatial four-velocity u = (0.8, 0.6, 0) (W = sqrt(2)). A gas with rest-frame density 1 and
-- pressure 1 (ideal gas, gas_gamma = 1.4, mass 1) takes the fluid image of an LTE source of density
-- rate S = 0.5 and temperature T_s = 2 at the same four-velocity, the conserved state of the
-- rest-frame density S at Theta = T_s with that four-velocity, sampled at the nodes of the
-- geometry, and a temperature source of rate nu_Q = 10 and temperature T_Q = 0.5 (one
-- backward-Euler step in each SSP-RK3 stage); the evolved state is J [D, S_x, S_y, S_z, tau]. Exact
-- solution (derived): the conserved states of the ideal gas at one four-velocity are linear in the
-- rest-frame density and the pressure, so the gas keeps u, and its rest-frame density and pressure
-- follow those of the Newtonian test, rho = 1 + S t and p = A + S T_Q t + (1 - A) exp(-nu_Q t),
-- A = T_Q + S (T_s - T_Q)/nu_Q = 0.575, which are 1.5 and 0.8250193 at t = 1.
--
-- Figures of merit (serendipity p1, 16 x 16 cells, 176 steps): the cell averages of the rest-frame
-- density differ from the exact one by less than 3e-14 and the pressure from the exact one by
-- 6.0e-6 (relative); the velocity differs from u/W by less than 5e-15 and the coefficients of the
-- slopes of the primitive variables stay below 4e-14; the rates of the source file are those of the
-- image, (S W, S h W u_x, S h W u_y, 0, S h W^2 - S T_s - S W) =
-- (0.70711, 4.5255, 3.3941, 0, 6.2929) with h = 1 + gas_gamma / (gas_gamma - 1) T_s, to round-off.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
mass = 1.0 -- Species mass.
n0 = 1.0 -- Initial number density.
p0 = 1.0 -- Initial pressure.
ux0 = 0.8 -- Spatial four-velocity of the gas and of the LTE source (x-component).
uy0 = 0.6 -- Spatial four-velocity of the gas and of the LTE source (y-component).
n_src = 0.5 -- Number density rate of the LTE source.
T_src = 2.0 -- Temperature of the LTE source.
nu_Q = 10.0 -- Rate of the temperature source.
T_Q = 0.5 -- Temperature of the temperature source.

Nx = 16 -- Cell count (x-direction).
Ny = 16 -- Cell count (y-direction).
L = 1.0 -- Domain size (every direction).
map_amp = 0.05 -- Amplitude of the sinusoidal map.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 1.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations (ideal gas, HLLC fluxes).
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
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

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    mass = mass,
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      -- Uniform gas at rest.
      local rho = mass * n0
      local p = p0

      -- Conserved state [D, S_x, S_y, S_z, tau].
      return SrEuler.consVars(sr_euler, rho, p / rho, ux0, uy0, 0.0)
    end,

    -- LTE source.
    source = {
      sourceID = G0.Source.Proj,
      writeSource = true,

      numSources = 1,
      projections = {
        {
          projectionID = G0.Projection.LTE,

          densityInit = function (t, xn)
            return n_src -- Number density rate of the LTE source.
          end,
          driftVelocityInit = function (t, xn)
            return ux0, uy0, 0.0 -- Drift of the LTE source (spatial four-velocity).
          end,
          temperatureInit = function (t, xn)
            return T_src -- Temperature of the LTE source.
          end,
        },
      },
    },

    -- Temperature source.
    sourceBGK = {
      rateProfile = function (t, xn)
        return nu_Q -- Rate of the temperature source.
      end,
      tempShape = function (t, xn)
        return T_Q -- Temperature of the temperature source.
      end,
      useImplicitScheme = true,
    },
  },

  skipField = true,
}

vlasovApp:run()
