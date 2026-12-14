-- The relativistic Sod shock tube of rt_dg_sr_euler_sodshock_synge_3v_1x (exact Maxwell-Juttner gas
-- in three velocity dimensions, HLLC flux, rho = 1, Theta = 1 | rho = 0.125, Theta = 0.8, at rest,
-- discontinuity at x = 0.5, t = 0.2) with the DG SR Euler solver (1x, polynomial order 1, vertex
-- positivity limiter only), on the position map x_p = (1 + A) x_c - A x_c^2/Lx with A = 0.5: 400
-- cells from 0.00375 wide at x = 0 to 0.00125 at x = 1.
-- Exact: p* = 0.3124, rho = 0.4280 left of the contact at v* = 0.4376 and 0.2812 right of it. The
-- final frame gives rho = 0.4280 and 0.2813, p = 0.3125 and 0.3125, v = 0.4375 and 0.4376 on the
-- plateaus (physical cell centers); the L1 error of D over the physical cells is 0.21%, against
-- 0.16% on the uniform grid, and the total D is kept to round-off (below 2e-14).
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
map_A = 0.5 -- Strength of the position map.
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
    -- Position map clustering the cells at the right end: the cell size goes from (1 + A) Lx/Nx at
    -- x = 0 to (1 - A) Lx/Nx at x = Lx.
    mapc2pPos = {
      {
        pmap = function (t, xn)
          local xc = xn[1]

          return (1.0 + map_A) * xc - map_A * (xc * xc) / Lx
        end
      },
    },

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
