-- MHD rotor with the DG MHD solver (2x, polynomial order 1, characteristic slope limiter and
-- positivity limiter): the first rotor problem of Toth (2000), after Balsara & Spicer (1999). A
-- dense disk (rho = 10, rim speed 2, radius 0.1, linear taper to 0.115) spins in a uniform field
-- B_x = 5/sqrt(4 pi) of an ambient fluid at rest (rho = 1, p = 1, gas_gamma = 1.4) and launches
-- torsional Alfven waves; copy boundaries, to t = 0.15. The HLLD flux (Miyoshi & Kusano 2005) and
-- the GLM correction with c_h set each step (damping alpha = 0.4). The DG twin of
-- moments/creg/rt_mhd_rotor.c and the Lua twin of vlasov/creg/rt_dg_mhd_rotor_2x.c.
-- G. Toth (2000), "The div B = 0 constraint in shock-capturing magnetohydrodynamics codes", J.
-- Comput. Phys. 161, 605.
--
-- Figures of merit (serendipity p1, 128 x 128 cells, 527 steps): density 0.474 to 10.125, pressure
-- 0.037 to 1.894, largest |B| 2.255 and |u| 1.145 (rt_mhd_rotor.c at 128 x 128 cells: 0.500 to
-- 11.357, 0.031 to 1.879, 2.275 and 1.182). The mass changes by -9.3e-8 of its initial value (the
-- fluxes through the copy boundaries) and the energy by -4.5e-5. The mean |div B| dx/|B|, with
-- central differences of the cell averages, is 1.2e-3 (rt_mhd_rotor.c: 2.1e-3), and |psi| stays
-- below 0.050.

local Vlasov = G0.Vlasov
local MHD = G0.Vlasov.Eq.MHD

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
mu0 = 1.0 -- Permeability of free space.
rho_in = 10.0 -- Fluid mass density (disk).
rho_out = 1.0 -- Fluid mass density (ambient).
p = 1.0 -- Fluid pressure.
u0 = 2.0 -- Rim speed of the disk.
r0 = 0.1 -- Radius of the disk.
r1 = 0.115 -- Outer radius of the taper.
B0 = 5.0 / math.sqrt(4.0 * pi) -- Magnetic field strength (x-direction).

-- Simulation parameters.
Nx = 128 -- Cell count (x-direction).
Ny = 128 -- Cell count (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 1.0 -- Domain size (y-direction).
glm_alpha = 0.4 -- Damping of the GLM correction potential.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.15 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations: GLM with c_h set each step (glmCh = 0).
mhd = MHD.new { gasGamma = gas_gamma, mu0 = mu0, rpType = G0.MHDRP.HLLD, divergenceConstraint = G0.DivB.GLM, glmAlpha = glm_alpha }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -0.5 * Lx, -0.5 * Ly },
  upper = { 0.5 * Lx, 0.5 * Ly },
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
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = mhd,
    limitFluid = true, -- Characteristic slope limiter.

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      local r = math.sqrt(x * x + y * y)

      local rho = rho_out -- Fluid mass density.
      local u = 0.0 -- Fluid velocity (x-direction).
      local v = 0.0 -- Fluid velocity (y-direction).
      if r < r0 then
        rho = rho_in
        u = -u0 * y / r0
        v = u0 * x / r0
      elseif r < r1 then
        local f = (r1 - r) / (r1 - r0) -- Linear taper between the disk and the ambient fluid.
        rho = rho_out + (rho_in - rho_out) * f
        u = -f * u0 * y / r
        v = f * u0 * x / r
      end
      local w = 0.0 -- Fluid velocity (z-direction).

      local Bx = B0 -- Magnetic field (x-direction).
      local By = 0.0 -- Magnetic field (y-direction).
      local Bz = 0.0 -- Magnetic field (z-direction).

      local mom_x = rho * u -- Fluid momentum density (x-direction).
      local mom_y = rho * v -- Fluid momentum density (y-direction).
      local mom_z = rho * w -- Fluid momentum density (z-direction).
      local Etot = (p / (gas_gamma - 1.0)) + (0.5 * rho * ((u * u) + (v * v) + (w * w))) + (0.5 * ((Bx * Bx) + (By * By) + (Bz * Bz)) / mu0) -- Fluid total energy density.

      -- [rho, rho u, E, B, psi], with psi = 0.
      return rho, mom_x, mom_y, mom_z, Etot, Bx, By, Bz, 0.0
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Boundary conditions (y-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
