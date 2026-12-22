-- Relaxation of the temperature of an SR Euler fluid under the temperature source, the moments of
-- the BGK-form source nu_Q (f_J(n, u, T_Q) - f), with the DG SR Euler solver (1x), explicit update;
-- the special relativistic counterpart of rt_dg_euler_temp_source_relax_1x. Two homogeneous gases
-- (ideal gas, gas_gamma = 1.4) drifting at v = (0.5, 0.3, 0) start with rest-frame density 1 at
-- Theta = T/m = 1 on a periodic domain. The source of the first has T_Q = 10 (heating) and that of
-- the second T_Q = 0.1 (cooling). Source rate 1, run for 5 relaxation times. The Maxwell-Juttner
-- target keeps the density and the four-velocity, so the source is nu_Q (q_Q - q), with q_Q the
-- conserved state of the rest-frame density and the four-velocity of the fluid at Theta_Q = T_Q/m,
-- and D has no source. Exact solution (derived): the h = 1 + gas_gamma / (gas_gamma - 1) Theta of
-- the ideal gas is linear in Theta, and so is the conserved state at a fixed rest-frame density and
-- four-velocity; both stay fixed and Theta follows Theta_Q + (Theta_0 - Theta_Q) exp(-nu_Q t), as
-- in the Newtonian test: 9.9394 and 0.10606 at t = 5.
--
-- Figures of merit (serendipity p1, 2 cells, 16 steps, to t = 5): D does not change and the
-- rest-frame density and the four-velocity are kept to round-off (below 5e-15). Theta is 9.9399 and
-- 0.10601 at t = 5, with Theta - Theta_Q decaying at rate 1.0019 (largest departure from the
-- exponential 7.3e-4 of Theta_0 - Theta_Q, with nu_Q dt between 0.18 and 0.33). Each step
-- multiplies Theta - Theta_Q by 1 - z + z^2/2 - z^3/6, z = nu_Q dt, the SSP-RK3 step of the decay,
-- to below 1e-15 of Theta_0 - Theta_Q.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
mass = 1.0 -- Species mass.
n0 = 1.0 -- Number density.
T0 = 1.0 -- Initial temperature.
vx0 = 0.5 -- Flow velocity (x-direction).
vy0 = 0.3 -- Flow velocity (y-direction).
nu_Q = 1.0 -- Rate of the temperature source.
T_heat = 10.0 -- Temperature of the source of the heated species.
T_cool = 0.1 -- Temperature of the source of the cooled species.

Nx = 2 -- Cell count (x-direction).
Lx = 2.5 -- Domain size (x-direction).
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

-- Fluid equations (ideal gas, HLLC fluxes).
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, vdim = 3, rpType = G0.SrEulerRP.HLLC }

-- Initial conditions function of both species.
local function init_fluid(t, xn)
  local rho = mass * n0 -- Rest-frame mass density.
  local p = n0 * T0 -- Pressure.
  local W = 1.0 / math.sqrt(1.0 - vx0 * vx0 - vy0 * vy0) -- Lorentz factor.

  -- Conserved state [D, S_x, S_y, S_z, tau].
  return SrEuler.consVars(sr_euler, rho, p / rho, W * vx0, W * vy0, 0.0)
end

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
  decompCuts = { 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },

  -- Heated species.
  heat = Vlasov.FluidSpecies.new {
    mass = mass,
    equation = sr_euler,

    -- Initial conditions function.
    init = init_fluid,

    -- Temperature source.
    sourceBGK = {
      rateProfile = function (t, xn)
        return nu_Q
      end,
      tempShape = function (t, xn)
        return T_heat
      end,
    },
  },

  -- Cooled species.
  cool = Vlasov.FluidSpecies.new {
    mass = mass,
    equation = sr_euler,

    -- Initial conditions function.
    init = init_fluid,

    -- Temperature source.
    sourceBGK = {
      rateProfile = function (t, xn)
        return nu_Q
      end,
      tempShape = function (t, xn)
        return T_cool
      end,
    },
  },

  skipField = true,
}

vlasovApp:run()
