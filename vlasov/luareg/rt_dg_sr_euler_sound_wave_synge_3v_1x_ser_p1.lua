-- Sound wave in a relativistically hot gas with the DG SR Euler solver (1x, polynomial order 1,
-- vertex positivity limiter only), the exact Maxwell-Juttner (Synge) gas in three velocity
-- dimensions and the HLLC flux: a right-going eigenmode of the linearized equations about a gas at
-- rest with rho = 1 and Theta = p/rho = 1, rho = 1 + w, p = 1 + c_s^2 h w, v_x = c_s w with w =
-- 10^-4 cos(2 pi x), one wavelength in a periodic domain of 32 cells, run for two wave periods, t =
-- 2/c_s. Rho is the rest-frame density, Theta the temperature in units of the rest-mass energy.
-- The sound speed is c_s = sqrt(Theta h'/(h (h' - 1))) = 0.55854, with the specific enthalpy h =
-- K_3(1/Theta)/K_2(1/Theta) = 4.3704 at Theta = 1 and h' its derivative in Theta.
-- Measured from frames 0 and 1: the k = 2 pi Fourier mode of D (from the p = 1 expansions) returns
-- with a phase change that gives the phase speed c_s (1 + 5.8e-6) and with 0.99858 of its
-- amplitude, and the cell averages of D differ from the initial ones by 1.4e-3 of the L1 norm of
-- the initial wave. The totals of D and tau are kept to round-off (below 5e-14).
-- The kinetic test rt_vlasov_sr_nonuniformv_neut_bgk_sound_wave_im_1x3v runs the same wave with
-- implicit BGK collisions in the Euler limit.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
eos = G0.SrEulerEOS.Synge -- Equation of state.
gas_gamma = 5.0 / 3.0 -- Adiabatic index (ideal equation of state).
vdim = 3 -- Velocity dimensions of the gas (Synge equation of state).

rho0 = 1.0 -- Background rest-frame mass density.
theta0 = 1.0 -- Background temperature p/rho (units of the rest-mass energy).
h0 = 4.3704411746314179 -- Specific enthalpy of the background.
cs = 0.55854238234650024 -- Sound speed of the background.
eps_amp = 1.0e-4 -- Relative amplitude of the density perturbation.

Nx = 32 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 2.0 * Lx / cs -- Final simulation time (two wave periods).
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
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Right-going eigenmode of the linearized equations about the background at rest.
      local wave = eps_amp * math.cos(2.0 * math.pi * x / Lx)
      local rho = rho0 * (1.0 + wave)
      local p = rho0 * (theta0 + cs * cs * h0 * wave)
      local vx = cs * wave

      local W = 1.0 / math.sqrt(1.0 - vx * vx) -- Lorentz factor.

      return SrEuler.consVars(sr_euler, rho, p / rho, W * vx, 0.0, 0.0)
    end
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
