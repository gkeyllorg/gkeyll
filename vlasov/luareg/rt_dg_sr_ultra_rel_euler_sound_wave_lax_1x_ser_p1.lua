-- Simple sound wave of finite amplitude for the special relativistic Euler equations of an
-- ultra-relativistic gas, p = (gas_gamma - 1) e with gas_gamma = 4/3, with the DG solver (1x,
-- polynomial order 1, vertex positivity limiter only) and the Lax flux: e = e0 (1 + 0.1 sin(2 pi
-- x)) with v_x = tanh((c_s/gas_gamma) ln(e/e0)), for which atanh(v_x) - (c_s/gas_gamma) ln(e), the
-- Riemann invariant of the left-going characteristics, is uniform, so the wave moves to the right
-- only; one wavelength in a periodic domain of 64 cells, to t = 1/c_s, one sound-crossing time of
-- the domain (c_s = sqrt(gas_gamma - 1) = 0.57735). e is the rest-frame energy density. The problem
-- of rt_dg_sr_ultra_rel_euler_sound_wave_1x, which uses the HLLC flux.
-- Exact: e and v_x are constant along x = x0 + lambda_+(x0) t with lambda_+ = (v_x + c_s)/(1 + v_x
-- c_s), until the wave breaks at t = -1/min(d lambda_+/d x0) = 5.45. The cell averages of E of the
-- final frame differ from the exact ones by 1.36e-4 in L1, relative to the L1 norm of the wave (E
-- minus its mean), and the expansions of E by 5.70e-4 (1.37e-4 and 5.84e-4 with the HLLC flux); the
-- mean difference of the cell averages of E from the run with the HLLC flux is 5.6e-7 of the mean
-- E. The totals of E and S_x are kept to round-off (below 5e-14).

local Vlasov = G0.Vlasov
local SrUltraRelEuler = G0.Vlasov.Eq.SrUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.

e0 = 1.0 -- Rest-frame energy density of the gas at rest.
amp = 0.1 -- Relative amplitude of the rest-frame energy density.
cs = math.sqrt(gas_gamma - 1.0) -- Sound speed.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = Lx / cs -- Final simulation time (one sound-crossing time).
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
sr_ultra_rel_euler = SrUltraRelEuler.new { gasGamma = gas_gamma, rpType = G0.SrUltraRelEulerRP.Lax }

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

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_ultra_rel_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Right-going simple wave: atanh(v_x) - (c_s / gas_gamma) ln(e) is uniform.
      local e = e0 * (1.0 + amp * math.sin(2.0 * math.pi * x / Lx))
      local vx = math.tanh(cs / gas_gamma * math.log(e / e0))

      -- Conserved state [E, S_x, S_y, S_z] with the adiabatic index of the object.
      return SrUltraRelEuler.consVars(sr_ultra_rel_euler, e, vx, 0.0, 0.0)
    end
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
