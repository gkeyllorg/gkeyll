-- Simple sound wave of finite amplitude for the general relativistic Euler equations of an ideal
-- gas, p = K rho^gas_gamma along the flow, gas_gamma = 5/3, with the DG solver (2x, polynomial
-- order 1, positivity limiter only) and the HLLC flux in the locally flat frame of each face, on
-- the Minkowski spacetime, on a mapped grid: the wave of rt_dg_gr_euler_sound_wave_1x along x, rho
-- = rho0 (1 + 0.1 sin(2 pi x)), p = K rho^gas_gamma, with atanh(v_x) - (2/sqrt(gas_gamma - 1))
-- atanh(c_s/sqrt(gas_gamma - 1)), the Riemann invariant of the left-going characteristics, uniform,
-- so the wave moves along x only; rho0 = p0 = 1, on the periodic unit box, which the non-orthogonal
-- sinusoidal map x = u + a sin(2 pi u) sin(2 pi v), y = v - a sin(2 pi u) sin(4 pi v), a = 0.05,
-- takes onto itself (the map of rt_dg_euler_wavy_vortex_2x on the unit box), with 64 x 64 cells, to
-- t = 1/c_s0, one sound-crossing time of the gas at rest (c_s0 = 0.690). Exact: rho and v_x are
-- constant along x = x0 + lambda_+(x0) t, lambda_+ = (v_x + c_s)/(1 + v_x c_s), until the wave
-- breaks at t = 3.65. The evolved state is J sqrt(gamma) [D, S_x, S_y, S_z, tau], momentum index
-- down, with J the Jacobian of the map: in Minkowski space in Cartesian coordinates sqrt(gamma) = 1
-- and S is the Cartesian momentum. The frame files hold sqrt(gamma) [D, S_x, S_y, S_z, tau].
-- Special relativistic twin: rt_dg_sr_euler_wavy_sound_wave_2x (the special relativistic solver).
-- Figures of merit (64 x 64 cells, polynomial order 1, to t = 1/c_s0, 862 steps): the cell averages
-- in the computational coordinates of D differ from the exact ones by 2.23e-4 in L1, relative to
-- the L1 norm of the wave (D minus its mean), and those of S_x by 2.18e-4 (1.94e-4 for D in
-- rt_dg_gr_euler_sound_wave_tetrad_1x, HLLC on 64 uniform cells); the largest cell average of
-- |S_y|, which the exact solution does not have, is 3.5e-5. The totals of D, S_x, S_y and tau
-- change by below 2e-13 of the total of D. After one step of 1e-3 (t_end = 1e-3) the state differs
-- from that of the twin by below 1e-14 of the largest value of each of D, S_x and tau, and at t =
-- 1/c_s0 by below 1e-11 of them; S_y differs by below 1e-12.

local Vlasov = G0.Vlasov
local GREuler = G0.Vlasov.Eq.GREuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
rho0 = 1.0 -- Rest-mass density of the gas at rest.
p0 = 1.0 -- Pressure of the gas at rest.
amp = 0.1 -- Relative amplitude of the rest-mass density.
kappa = p0 / rho0 ^ gas_gamma -- Entropy constant K, p = K rho^gas_gamma.
cs0 = math.sqrt(gas_gamma * p0 / (rho0 + gas_gamma / (gas_gamma - 1.0) * p0)) -- Sound speed of the gas at rest.
L = 1.0 -- Domain size (every direction).
map_amp = 0.05 -- Amplitude of the sinusoidal map.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Ny = 64 -- Cell count (y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = L / cs0 -- Final simulation time (one sound-crossing time of the gas at rest).
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Conserved state [D, S_x, S_y, S_z, tau] of rho, p and v_x;
-- in Minkowski space sqrt(gamma) = 1, and in Cartesian coordinates the momentum with the index
-- down is the Cartesian one.
local function consState(rho, p, vx)
  local lorentz = 1.0 / math.sqrt(1.0 - vx * vx)
  local rhw2 = (rho + gas_gamma / (gas_gamma - 1.0) * p) * lorentz * lorentz
  return rho * lorentz, rhw2 * vx, 0.0, 0.0, rhw2 - p - rho * lorentz
end

-- Riemann invariant term (2/sqrt(gas_gamma - 1)) atanh(c_s/sqrt(gas_gamma - 1)) of rho.
local function riemannPhi(rho)
  local p = kappa * rho ^ gas_gamma
  local cs = math.sqrt(gas_gamma * p / (rho + gas_gamma / (gas_gamma - 1.0) * p))
  local a = math.sqrt(gas_gamma - 1.0)
  return 1.0 / a * math.log((a + cs) / (a - cs))
end

local function evalInit(t, xn)
  local x = xn[1]

  -- Right-going simple wave along x: atanh(v_x) - riemannPhi(rho) is uniform.
  local rho = rho0 * (1.0 + amp * math.sin(2.0 * math.pi * x / L))
  local p = kappa * rho ^ gas_gamma
  local vx = math.tanh(riemannPhi(rho) - riemannPhi(rho0))
  return consState(rho, p, vx)
end

-- Fluid equations.
gr_euler = GREuler.new { gasGamma = gas_gamma, rpType = "hllc" }

-- Geometry: Minkowski.
spacetime = Vlasov.Spacetime.new { metric = Vlasov.Spacetime.Minkowski.new { } }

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

  spacetime = spacetime,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Non-orthogonal sinusoidal map of the box onto itself.
    mapc2p = function (t, zc)
      local u, v = zc[1], zc[2]
      local k = 2.0 * math.pi / L
      local su = math.sin(k * u)

      return u + map_amp * su * math.sin(k * v), v - map_amp * su * math.sin(2.0 * k * v)
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Fluid.
  gr_euler = Vlasov.FluidSpecies.new {
    equation = gr_euler,

    -- Initial conditions function.
    init = evalInit,
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
