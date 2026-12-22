-- Relaxation of the temperature of an SR Euler fluid under the temperature source, the moments of
-- the BGK-form source nu_Q (f_J(n, u, T_Q) - f), with the DG SR Euler solver (1x), implicit update:
-- the backward-Euler twin of rt_dg_sr_euler_temp_source_relax_1x.c at 100 times its source rate;
-- the special relativistic counterpart of rt_dg_euler_temp_source_relax_im_1x. Two homogeneous
-- gases (ideal gas, gas_gamma = 1.4) drifting at v = (0.5, 0.3, 0) start with rest-frame density 1
-- at Theta = T/m = 1 on a periodic domain. The source of the first has T_Q = 10 (heating) and that
-- of the second T_Q = 0.1 (cooling). Source rate 100. The source takes one backward-Euler step in
-- each SSP-RK3 stage, over the time weight of the stage, with a = nu_Q dt for that weight: D is
-- kept, the four-velocity is S/(D H) with the inertia H = (1 + a) h(Theta') - a h(Theta_Q), and
-- Theta' is the root of the recovery with that inertia. Exact solution (derived): the ideal gas
-- keeps its rest-frame density and four-velocity, with Theta' = (Theta + a Theta_Q)/(1 + a), so
-- with z = nu_Q dt a step multiplies Theta - Theta_Q by
-- R(z) = [1/3 + (2/3) (3/4 + (1/4)/(1 + z))/(1 + z/4)]/(1 + 2 z/3), as in the Newtonian test.
--
-- Figures of merit (serendipity p1, 2 cells, 6 steps, to t = 0.5): D does not change and the
-- rest-frame density and the four-velocity are kept to round-off (below 5e-15). Each step
-- multiplies Theta - Theta_Q by R(z) to below 1e-15 of Theta_0 - Theta_Q (z between 5.3 and 9.9;
-- the explicit update needs z below 1), and Theta stays between Theta_0 and Theta_Q: 9.4269 and
-- 0.15731 after the first step.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
mass = 1.0 -- Species mass.
n0 = 1.0 -- Number density.
T0 = 1.0 -- Initial temperature.
vx0 = 0.5 -- Flow velocity (x-direction).
vy0 = 0.3 -- Flow velocity (y-direction).
nu_Q = 100.0 -- Rate of the temperature source.
T_heat = 10.0 -- Temperature of the source of the heated species.
T_cool = 0.1 -- Temperature of the source of the cooled species.

Nx = 2 -- Cell count (x-direction).
Lx = 0.5 -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 0.5 -- Final simulation time.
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
      useImplicitScheme = true,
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
      useImplicitScheme = true,
    },
  },

  skipField = true,
}

vlasovApp:run()
