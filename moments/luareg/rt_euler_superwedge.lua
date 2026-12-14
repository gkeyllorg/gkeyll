-- Mach 8 flow over a 15 degree ramp on a mapped grid for the Euler equations, with the HLLC flux:
-- the finite-volume counterpart of vlasov/creg/rt_dg_euler_superwedge_2x.c. The channel [-0.1, 1] x
-- [0, 0.55] has a ramp of angle theta = 15 degrees on its lower wall from x = 0, and the map y =
-- eta + (1 - eta / 0.55) x tan(theta) for x > 0 keeps the lines of constant x straight. A Mach 8
-- flow, (rho, u, p) = (1, 8 sqrt(gamma), 1) with gamma = 1.4, fills x < -0.05 and enters a gas at
-- rest with rho = p = 1e-5; both walls reflect and the edges in x copy. An oblique shock attaches
-- to the foot of the ramp with a uniform state behind it. Exact values, derived from the
-- oblique-shock relations tan(theta) = 2 cot(beta) (Mn^2 - 1) / (M^2 (gamma + cos(2 beta)) + 2), p2
-- / p1 = 1 + 2 gamma (Mn^2 - 1) / (gamma + 1) and rho2 / rho1 = (gamma + 1) Mn^2 / ((gamma - 1)
-- Mn^2 + 2) with Mn = M sin(beta) and M = 8: the shock angle beta = 20.860 degrees, p2 = 9.3013 and
-- rho2 = 3.7126. Figures of merit (200 x 100 cells, 2402 steps), read in 0.3 < x < 0.9: the line
-- through the heights at which the pressure of the cells of a column crosses (1 + p2) / 2 has the
-- angle 20.834 degrees; between the ramp and the shock, leaving out the three cells next to each,
-- the pressure of the cells averages 9.3073 and lies in [9.2963, 9.3233], and the density averages
-- 3.7180 and lies in [3.7141, 3.7253]; the density of the cells on the ramp averages 3.575. This
-- run gives the same figures; it differs from the C run by 9.3e-8 on average in the density of the
-- cells, and by at most 3.2e-5, in a cell of the shock at the outflow edge.

local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.

rhol = 1.0 -- Left fluid mass density.
ul = 8.0 * math.sqrt(1.4) -- Left fluid velocity.
pl = 1.0 -- Left fluid pressure.

rhor = 1.0e-5 -- Right fluid mass density.
ur = 0.0 -- Right fluid velocity.
pr = 1.0e-5 -- Right fluid pressure.

theta = 15.0 * pi / 180.0 -- Wedge angle.

-- Simulation parameters.
Nx = 200 -- Cell count (x-direction).
Ny = 100 -- Cell count (y-direction).
Lx = 1.1 -- Domain size (x-direction).
Ly = 0.55 -- Domain size (y-direction).
cfl_frac = 0.9 -- CFL coefficient.

t_end = 1.0 -- Final simulation time.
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
  lower = { -0.1, 0.0 },
  upper = { -0.1 + Lx, Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).
    
  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    -- Computational coordinates (x, y) to physical coordinates (x, y).
    mapc2p = function (t, zc)
      local x, y = zc[1], zc[2]

      local xp = { }

      xp[1] = x
      xp[2] = y

      if x > 0.0 then
        local yb = math.tan(theta) * x
        local a = (Ly - yb) / Ly

        xp[2] = a * y + yb
      end

      return xp[1], xp[2]
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Moments.Species.new {
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },
    
    -- Initial conditions function.
    init = function (t, zc)
      local x = zc[1]

      local rho = 0.0
      local u = 0.0
      local p = 0.0
      
      if x < -0.05 then
        rho = rhol -- Fluid mass density (left).
        u = ul -- Fluid velocity (left).
        p = pl -- Fluid pressure (left).
      else
        rho = rhor -- Fluid mass density (right).
        u = ur -- Fluid velocity (right).
        p = pr -- Fluid pressure (right).
      end
    
      local mom_x = rho * u -- Fluid momentum density (x-direction).
      local mom_y = 0.0 -- Fluid momentum density (y-direction).
      local mom_z = 0.0 -- Fluid momentum density (z-direction).
      local Etot = (p / (gas_gamma - 1.0)) + (0.5 * rho * u * u) -- Fluid total energy density.
      
      return rho, mom_x, mom_y, mom_z, Etot
    end,
  
    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcWall }, upper = { type = G0.SpeciesBc.bcWall } } -- Wall boundary conditions (y-direction).
  }
}

-- Run application.
momentApp:run()
