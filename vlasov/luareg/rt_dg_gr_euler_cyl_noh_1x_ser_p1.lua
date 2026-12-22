-- Relativistic Noh implosion in the cylindrical chart of Minkowski space with the DG general
-- relativistic Euler solver (1x), an ideal gas, the HLLC flux and the characteristic slope limiter:
-- rt_dg_euler_cyl_noh_1x for the general relativistic Euler equations, with the speed of
-- rt_dg_sr_euler_axi_noh_2x. The chart (geometry) has the coordinates (r, z, phi); the state is
-- sqrt(gamma) [D, S_r, S_z, S_phi, tau], sqrt(gamma) = r, with the momentum index down in the basis
-- of the chart; the initial condition and the output hold that state (the primitive variables,
-- [rho, v^r, v^z, v^phi, p] with the velocity index up, are written without sqrt(gamma)). A gas
-- with rho = 1, p = 1e-6, rho the rest-frame mass density, and gas_gamma = 5/3 moves toward the
-- axis at the speed v = 0.9 (W = 2.294) on r < 1; the edge r = 0 is the axis and the outer edge
-- copies; t_end = 0.5. Exact solution for p = 0 (the reflection of a cold flow from a wall, J. M.
-- Marti & E. Muller (2003), "Numerical hydrodynamics in special relativity", Living Rev. Relativ.
-- 6, 7, with the density of the converging flow): ahead of the shock the rest-frame density is
-- rho_0 (1 + v t / r); the shock moves at V_s = (gas_gamma - 1) W v / (W + 1) = 0.4179, to
-- r = 0.2089, and meets the density rho_1 = rho_0 (1 + v / V_s) = 3.154; behind it the gas is at
-- rest with the density rho_2 = rho_1 (gas_gamma W + 1) / (gas_gamma - 1) = 22.82 and the pressure
-- (gas_gamma - 1) rho_2 (W - 1) = 19.69. The copy edge is not the exact inflow: what it changes
-- moves inward at the speed v and stays in r > 0.55 (derived: 1 - v t_end), so the figures are
-- taken in r < 0.35.
--
-- Figures of merit (serendipity p1, 128 cells, 196 steps), a cell average of a primitive variable
-- being its integral over the cell with the volume element r, over that of r: over the cells with
-- centres in r < 0.15 the density cell averages have the mean 21.84 and lie in [21.27, 22.39],
-- except in the four cells next to the axis, which have 59.12, 44.58, 32.83 and 24.01 at the
-- pressure 19.52, and the pressure has the mean 19.50; the shock, where the density falls through
-- 12.99, the mean of the two sides, is at r = 0.2116; over r < 0.35 the density differs from the
-- exact cell averages by 4.5% of their mean (L1, weighted with the cell volumes), and between
-- r = 0.25 and 0.35 by up to 3.2e-5.

local Vlasov = G0.Vlasov
local GREuler = G0.Vlasov.Eq.GREuler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
rho0 = 1.0 -- Rest-frame mass density.
v0 = 0.9 -- Inward radial speed.
p0 = 1.0e-6 -- Fluid pressure.

-- Simulation parameters.
Nr = 128 -- Cell count (radial direction).
Lr = 1.0 -- Domain size (radial direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.5 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
gr_euler = GREuler.new { gasGamma = gas_gamma, rpType = "hllc" }

-- Spacetime: Minkowski.
spacetime = Vlasov.Spacetime.new { metric = Vlasov.Spacetime.Minkowski.new { } }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0 },
  upper = { Lr },
  cells = { Nr },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Chart of flat space: cylindrical, with the grid in r.
    chart = "cylindrical",

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Axis, upper = G0.Topology.Physical }, -- r-direction.
    },
  },

  -- Spacetime of the fluid.
  spacetime = spacetime,

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = gr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local r = xn[1]

      -- Uniform gas moving toward the axis at the speed v0.
      local rho = rho0
      local vr = -v0
      local p = p0
      local w = 1.0 / math.sqrt(1.0 - vr * vr) -- Lorentz factor.
      local h = 1.0 + gas_gamma / (gas_gamma - 1.0) * p / rho -- Specific enthalpy.

      local sqrt_det = r -- Square root of the determinant of the spatial metric.

      -- Set the conserved state sqrt(gamma) [D, S_r, S_z, S_phi, tau], momentum index down.
      return sqrt_det * rho * w, sqrt_det * rho * h * w * w * vr, 0.0, 0.0, sqrt_det * (rho * h * w * w - p - rho * w)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
