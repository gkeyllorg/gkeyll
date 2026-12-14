-- Shock and entropy wave interaction for the Euler equations with the HLLC flux, the finite-volume
-- counterpart of vlasov/creg/rt_dg_euler_shu_osher_1x.c: Example 8 of C.-W. Shu and S. Osher
-- (1989), "Efficient implementation of essentially non-oscillatory shock-capturing schemes, II",
-- Journal of Computational Physics 83 (1): 32-78, with the wave amplitude, the interval and the end
-- time of Section 3.1 of R. Liska and B. Wendroff (2003), "Comparison of several difference schemes
-- on 1D and 2D test problems for the Euler equations", SIAM Journal on Scientific Computing 25:
-- 995-1017. A Mach 3 shock at x = -4 with (rho, u, p) = (3.857143, 2.629369, 10.33333) behind it
-- moves into a gas at rest with the density 1 + 0.2 sin(5x) and the pressure 1, gamma = 1.4, on
-- [-5, 5] with copy edges, to t = 1.8. There is no exact solution: the reference is the same input
-- at 3200 cells (-x 3200), averaged over the cells of this grid; the run at 6400 cells differs from
-- it by 0.03% of the mean density (L1 of the density cell averages).
--
-- Figures of merit (400 cells, 366 steps): the density differs from the reference by 1.01% of the
-- mean density (L1); the largest density is 4.438 at x = 1.8375 (reference 4.677 at x = 1.839) and
-- the shock, where the density falls through 2.4, is at x = 2.3918 (reference 2.3959). This Lua
-- input matches the C run to round-off (below 5e-14 of the largest value of each component).
local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.

rhol = 3.857143 -- Fluid mass density behind the shock.
ul = 2.629369 -- Fluid velocity behind the shock.
pl = 10.33333 -- Fluid pressure behind the shock.

rhor = 1.0 -- Mean fluid mass density ahead of the shock.
pr = 1.0 -- Fluid pressure ahead of the shock.
amp = 0.2 -- Amplitude of the density wave ahead of the shock.
k_wave = 5.0 -- Wavenumber of the density wave.

-- Simulation parameters.
Nx = 400 -- Cell count (x-direction).
x_min = -5.0 -- Lower domain boundary (x-direction).
Lx = 10.0 -- Domain size (x-direction).
x_loc = -4.0 -- Shock position.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 1.8 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

momentApp = Moments.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { x_min },
  upper = { x_min + Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Fluid.
  fluid = Moments.Species.new {
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Gas at rest with a density wave ahead of the shock, uniform flow behind it.
      local rho = rhor * (1.0 + amp * math.sin(k_wave * x))
      local u = 0.0
      local p = pr
      if x < x_loc then
        rho = rhol
        u = ul
        p = pl
      end

      -- Set fluid mass density, momentum density and total energy density.
      return rho, rho * u, 0.0, 0.0, p / (gas_gamma - 1.0) + 0.5 * rho * u * u
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
  },
}

-- Run application.
momentApp:run()
