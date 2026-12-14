-- Shock heating (Wu & Tang 2015) with the DG SR Euler solver (1x, polynomial order 1, vertex
-- positivity limiter only), an ideal gas, gas_gamma = 4/3, and the HLLC flux: a cold gas (rho = 1,
-- p = 10^-4/3) moving at v_x = 1 - 10^-10 (W = 7.071 x 10^4) onto a reflecting wall at x = 1, 100
-- cells, t = 2. The inflow is admissible by a margin q/E of 2 x 10^-14 only (q = tau - |S|^2/(D +
-- sqrt(D^2 + |S|^2)), E = tau + D).
-- Exact (as in rt_dg_sr_euler_shock_reflection_1x): the reflected shock moves at -0.33333 and
-- leaves the gas at rest with rho = D = 2.828457 x 10^5 and p = 6.66753 x 10^9 (6.66664 x 10^9 for
-- a cold inflow). The final frame gives D = 2.82836 x 10^5 and p = 6.6675 x 10^9 (medians between
-- x = 0.43 and 0.95), the post-shock D within 0.5% of the exact value in every cell there, and the
-- shock at x = 0.3322 (exact 0.3333; the D half-way between the two states).
-- K. Wu & H. Tang (2015), "High-order accurate physical-constraints-preserving finite difference
-- WENO schemes for special relativistic hydrodynamics", J. Comput. Phys. 298, 539.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
eos = G0.SrEulerEOS.Ideal -- Equation of state.
gas_gamma = 4.0 / 3.0 -- Adiabatic index (ideal equation of state).
vdim = 3 -- Velocity dimensions of the gas (Synge equation of state).

rhol = 1.0 -- Left rest-frame mass density.
pl = 1.0e-4 / 3.0 -- Left pressure.
vxl = 1.0 - 1.0e-10 -- Left velocity (x-direction).
vyl = 0.0 -- Left velocity (y-direction).

rhor = 1.0 -- Right rest-frame mass density.
pr = 1.0e-4 / 3.0 -- Right pressure.
vxr = 1.0 - 1.0e-10 -- Right velocity (x-direction).
vyr = 0.0 -- Right velocity (y-direction).

-- Simulation parameters.
Nx = 100 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
x0 = 1.0 -- Initial position of the discontinuity.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 2.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
sr_euler = SrEuler.new { eos = eos, gasGamma = gas_gamma, vdim = vdim, rpType = G0.SrEulerRP.HLLC }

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
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local rho, p, vx, vy = rhor, pr, vxr, vyr
      if x < x0 then
        rho, p, vx, vy = rhol, pl, vxl, vyl
      end

      local W = 1.0 / math.sqrt((1.0 - vx) * (1.0 + vx) - vy * vy) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object.
      return SrEuler.consVars(sr_euler, rho, p / rho, W * vx, W * vy, 0.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcReflect } } -- Boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
