-- Ideal-MHD limit of the generalized Brio-Wu Riemann problem of the 5-moment equations
-- (moments/creg/rt_5m_riem_mhd_limit.c, q_i / m_i -> infinity): the states of M. Brio and C. C. Wu
-- (1988), J. Comput. Phys. 75, 400, with gas_gamma = 5/3 in the units of the 5-moment problem and
-- the total mass density and pressure of its two species, rho = 1 + m_e / m_i, p = 1e-4, B = (0.75,
-- 0, 1) 1e-2 (left) and rho = 0.125 (1 + m_e / m_i), p = 1e-5, B = (0.75, 0, -1) 1e-2 (right), at
-- rest, the jump at x = 0.5 (mu_0 = 1, m_i / m_e = 1836.2). Finite-volume solver, Roe fluxes, no
-- divergence treatment (B_x is uniform in 1D), [0, 1] with 4000 cells and copy edges, to t = 10
-- (0.1 in the units of Brio and Wu), cfl_frac 0.95.
--
-- Figures of merit (1541 steps), from the cell averages: the density lies between 0.1158 and
-- 1.0005, u_x between -0.00276 and 0.00684, the smallest u_z is -0.01610 and the smallest pressure
-- 8.799e-06. DG counterpart: vlasov/creg/rt_dg_mhd_riem_1x.c. This Lua run matches the C twin
-- (moments/creg/rt_mhd_riem.c) to round-off.

local Moments = G0.Moments
local MHD = G0.Moments.Eq.MHD

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mu0 = 1.0 -- Permeability of free space.

rhol = 1.0 * (1.0 + 1.0 / 1836.2) -- Left fluid mass density (ions and electrons).
ul = 0.0 -- Left fluid velocity.
pl = 1.0e-4 -- Left fluid pressure (ions and electrons).
Bx_l = 0.75e-2 -- Left magnetic field (x-direction).
Bz_l = 1.0e-2 -- Left magnetic field (z-direction).

rhor = 0.125 * (1.0 + 1.0 / 1836.2) -- Right fluid mass density (ions and electrons).
ur = 0.0 -- Right fluid velocity.
pr = 1.0e-5 -- Right fluid pressure (ions and electrons).
Bx_r = 0.75e-2 -- Right magnetic field (x-direction).
Bz_r = -1.0e-2 -- Right magnetic field (z-direction).

-- Simulation parameters.
Nx = 4000 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
cfl_frac = 0.95 -- CFL coefficient.

t_end = 10.0 -- Final simulation time.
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
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).
    
  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },
  
  -- Fluid.
  fluid = Moments.Species.new {
    equation = MHD.new {
      gasGamma = gas_gamma,
      mu0 = mu0,
      divergenceConstraint = G0.DivB.None
    },
    
    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local rho = 0.0
      local u = 0.0
      local p = 0.0

      local Bx = 0.0
      local By = 0.0 -- Magnetic field (y-direction).
      local Bz = 0.0

      if x < 0.5 then
        rho = rhol -- Fluid mass density (left).
        u = ul -- Fluid velocity (left).
        p = pl -- Fluid pressure (left).

        Bx = Bx_l -- Magnetic field (x-direction, left).
        Bz = Bz_l -- Magnetic field (z-direction, left).
      else
        rho = rhor -- Fluid mass density (right).
        u = ur -- Fluid velocity (right).
        p = pr -- Fluid pressure (right).

        Bx = Bx_r -- Magnetic field (x-direction, right).
        Bz = Bz_r -- Magnetic field (z-direction, right).
      end
  
      local mom_x = rho * u -- Fluid momentum density (x-direction).
      local mom_y = 0.0 -- Fluid momentum density (y-direction).
      local mom_z = 0.0 -- Fluid momentum density (z-direction).
      local Etot = (p / (gas_gamma - 1.0)) + (0.5 * rho * u * u) + (0.5 * ((Bx * Bx) + (By * By) + (Bz * Bz)) / mu0) -- Fluid total energy density.
      
      return rho, mom_x, mom_y, mom_z, Etot, Bx, By, Bz, 0.0
    end,
  
    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (x-direction).
  }
}

-- Run application.
momentApp:run()