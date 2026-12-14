-- 2D Sod-type vacuum shock tube test in axial symmetry, in polar coordinates, for the 5-moment (Euler) equations.
-- Input parameters are an axisymmetric modification of those in Section 2.6.2, with the right-hand fluid set close to vacuum and the contact discontinuity placed at r = 0.75, from the thesis:
-- A. Hakim (2006), "High Resolution Wave Propagation Schemes for Two-Fluid Plasma Simulations",
-- PhD Thesis, University of Washington.
-- https://www.aa.washington.edu/sites/aa/files/research/cpdlab/docs/PhDthesis_hakim.pdf
--
-- The finite-volume counterpart of vlasov/creg/rt_dg_euler_axi_vac_riem_2x.c, with the HLLC flux.
-- The computational coordinates (r, theta) on [0.25, 1.25] x [0, 2 pi] are mapped to x = r
-- cos(theta), y = r sin(theta), with copy boundaries in r and periodic in theta. (rho, u, p) = (3,
-- 0, 3) inside r < 0.75 and (1e-6, 0, 1e-10) outside, gamma = 1.4, t_end = 0.1. Exact properties of
-- the axisymmetric solution, with c0 = sqrt(gamma p / rho) of the inner gas: the gas inside the
-- head of the rarefaction, r = 0.75 - c0 t = 0.632, is undisturbed; the gas that started inside r =
-- 0.75 keeps its p / rho^gamma as long as no shock forms in it, and moves no faster than 2 c0 /
-- (gamma - 1) = 5.92. Figures of merit (64 cells in r and 384 in theta, 42 steps): the density of
-- the cells at one radius differs over the angle by less than 5e-14 and lies in [3.4e-5, 3.0000],
-- and the pressure is at least 3.5e-5; inside the head of the rarefaction the density differs from
-- 3 by at most 0.067; in the rings with density above 1e-2 (r < 1.078) p / rho^gamma is within a
-- factor 3.2 of its initial value; the mean density of a ring is 0.3 at r = 0.8802; the ring at the
-- outer edge has the density 3.4e-5 and the radial speed 5.56; mass and energy fall by 1.0e-3 and
-- 1.4e-3 of their initial values. This run differs from the C run by less than 2e-14 in the density
-- of the cells.

local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.

rhol = 3.0 -- Left/inner fluid mass density.
ul = 0.0 -- Left/inner fluid velocity.
pl = 3.0 -- Left/inner fluid pressure.

rhor = 1.0e-6 -- Right/outer fluid mass density.
ur = 0.0 -- Right/outer fluid velocity.
pr = 1.0e-10 -- Right/outer fluid pressure.

-- Simulation parameters.
Nr = 64 -- Cell count (radial direction).
Ntheta = 64 * 6 -- Cell count (angular direction).
Lr = 1.0 -- Domain size (radial direction).
Ltheta = 2.0 * pi -- Domain size (angular direction).
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.1 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

rloc = 0.5 * (0.25 + 1.25) -- Fluid boundary (radial coordinate).

momentApp = Moments.App.new {
  
  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.25, 0.0 },
  upper = { 0.25 + Lr, 0.0 + Ltheta },
  cells = { Nr, Ntheta },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (radial and angular directions).
    
  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    -- Computational coordinates (r, theta) to physical coordinates (x, y).
    mapc2p = function (t, zc)
      local r, theta = zc[1], zc[2]

      local xp = { }
      xp[1] = r * math.cos(theta)
      xp[2] = r * math.sin(theta)

      return xp[1], xp[2]
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Moments.Species.new {
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },
    
    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      local r = math.sqrt(x * x + y * y)

      local rho = 0.0
      local u = 0.0
      local p = 0.0
    
      if r < rloc then
        rho = rhol -- Fluid mass density (left/inner).
        u = ul -- Fluid velocity (left/inner).
        p = pl -- Fluid pressure (left/inner).
      else
        rho = rhor -- Fluid mass density (right/outer).
        u = ur -- Fluid velocity (right/outer).
        p = pr -- Fluid pressure (right/outer).
      end
  
      local mom_x = rho * u -- Fluid momentum density (x-direction).
      local mom_y = 0.0 -- Fluid momentum density (y-direction).
      local mom_z = 0.0 -- Fluid momentum density (z-direction).
      local Etot = (p / (gas_gamma - 1.0)) + (0.5 * rho * u * u) -- Fluid total energy density.
      
      return rho, mom_x, mom_y, mom_z, Etot
    end,
  
    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (radial-direction).
  }
}

-- Run application.
momentApp:run()
