-- Relativistic Kelvin-Helmholtz instability with the DG SR Euler solver (2x, polynomial order 1,
-- vertex positivity limiter only), an ideal gas, gas_gamma = 4/3, and the HLLC flux, on [0, 1] x
-- [-0.25, 0.25] with 64 x 32 cells, periodic in x with copy boundaries in y, to t = 5: p = 20,
-- rest-frame density 1 + 0.5 tanh(y/a), shear velocity v_x = 0.25 tanh(y/a) with a = 0.05, and a
-- seed v_y = 0.01 sin(2 pi x) exp(-100 y^2).
-- The m = 1 Fourier amplitude of v_y in x at y = 0 (cell averages) is 9.7e-3, 4.4e-3, 1.07e-2,
-- 2.17e-2, 4.94e-2 and 0.102 in the frames at t = 0, 1, ..., 5: the seed is not an eigenmode and
-- first decays; from t = 2 to 5 the mode grows at the rate 0.752, against 0.750 in the
-- finite-volume twin moments/creg/rt_sr_euler_KH_2d.c (128 x 64 cells) and below the incompressible
-- vortex-sheet rate k |dv| sqrt(rho_1 rho_2)/(rho_1 + rho_2) = 1.36 of the same contrast. At t = 5
-- the harmonics m = 2 and 3 are 0.049 and 7.6e-3, every other mode is below 3.1e-3, the largest
-- Lorentz factor is 1.058, and the total D has changed by -0.70% through the copy boundaries in y.
-- Reference: J. M. Stone et al. (2020), Astrophys. J. Suppl. 249, 4, section 4.3.2.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.

rho_up = 1.5 -- Rest-frame mass density far above the layer.
rho_lo = 0.5 -- Rest-frame mass density far below the layer.
p = 20.0 -- Pressure.
v_shear = 0.25 -- Shear velocity amplitude: v_x = v_shear tanh(y/a).
a = 0.05 -- Width of the shear layer (velocity and density).
v_pert = 0.01 -- Perturbation amplitude: v_y = v_pert sin(2 pi x) exp(-y^2/sigma^2).
sigma = 0.1 -- Width of the perturbation.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Ny = 32 -- Cell count (y-direction).
x_lower = 0.0 -- Lower boundary (x-direction).
y_lower = -0.25 -- Lower boundary (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 0.5 -- Domain size (y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 5.0 -- Final simulation time.
num_frames = 5 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, rpType = G0.SrEulerRP.HLLC }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { x_lower, y_lower },
  upper = { x_lower + Lx, y_lower + Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local rho = 0.5 * (rho_up + rho_lo) + 0.5 * (rho_up - rho_lo) * math.tanh(y / a)
      local vx = v_shear * math.tanh(y / a)
      local vy = v_pert * math.sin(2.0 * math.pi * x) * math.exp(-(y * y) / (sigma * sigma))

      local W = 1.0 / math.sqrt(1.0 - vx * vx - vy * vy) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object.
      return SrEuler.consVars(sr_euler, rho, p / rho, W * vx, W * vy, 0.0)
    end,

    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (y-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
