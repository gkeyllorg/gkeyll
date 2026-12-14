-- Relativistic Sod shock tube with the DG SR Euler solver (1x, polynomial order 1, vertex
-- positivity limiter only), the exact Maxwell-Juttner (Synge) gas in three velocity dimensions and
-- the HLLC flux: rho = 1, Theta = p/rho = 1 (left) and rho = 0.125, Theta = 0.8 (right), at rest,
-- discontinuity at x = 0.5, t = 0.2. Rho is the rest-frame density, Theta the temperature in units
-- of the rest-mass energy. The DG twin of moments/creg/rt_sr_euler_sodshock_synge_3v.c.
-- The initial states and the equation of state are those of the kinetic test
-- rt_vlasov_sr_nonuniformv_neut_bgk_sodshock_1x3v; its Euler limit,
-- rt_vlasov_sr_nonuniformv_neut_bgk_sodshock_im_1x3v, gives the post-shock lab-frame density
-- 0.316 and velocity 0.445 (M0 and M1x/M0 at x = 0.617) and an L1 error of M0 of 1.2%.
-- Exact: a rarefaction (-0.559 to -0.143), the contact at v* = 0.4376 and a shock at 0.7291, with
-- p* = 0.3124 and rho = 0.4280 (left of the contact) and 0.2812 (right; lab-frame density 0.3127).
-- The final frame (400 cells) gives rho = 0.4280 and 0.2812, p = 0.3125 and 0.3124, v = 0.4375 and
-- 0.4376 on the plateaus; the L1 error of D is 0.16% (0.25% in the finite-volume twin, HLLC flux,
-- on the same cells with one value per cell instead of two), and the density undershoots the right
-- state by 16% just ahead of the shock.
-- The exact solution is that of the SR Riemann problem for a general equation of state (J. A. Pons,
-- J. M. Marti & E. Muller (2000), J. Fluid Mech. 422, 125).

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
eos = G0.SrEulerEOS.Synge -- Equation of state.
gas_gamma = 5.0 / 3.0 -- Adiabatic index (ideal equation of state).
vdim = 3 -- Velocity dimensions of the gas (Synge equation of state).

rhol = 1.0 -- Left rest-frame mass density.
pl = 1.0 -- Left pressure.
vxl = 0.0 -- Left velocity (x-direction).
vyl = 0.0 -- Left velocity (y-direction).

rhor = 0.125 -- Right rest-frame mass density.
pr = 0.1 -- Right pressure.
vxr = 0.0 -- Right velocity (x-direction).
vyr = 0.0 -- Right velocity (y-direction).

-- Simulation parameters.
Nx = 400 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
x0 = 0.5 -- Initial position of the discontinuity.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.2 -- Final simulation time.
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

      local W = 1.0 / math.sqrt(1.0 - vx * vx - vy * vy) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object.
      return SrEuler.consVars(sr_euler, rho, p / rho, W * vx, W * vy, 0.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
