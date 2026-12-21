-- MHD blast wave with the DG MHD solver (2x, polynomial order 1, characteristic slope limiter and
-- positivity limiter), after Gardiner & Stone (2005) and Balsara & Spicer (1999): a disk of
-- pressure 10 (radius 0.1) expands into a plasma of pressure 0.1 (beta 0.2) threaded by a unit
-- field at 45 degrees to x, rho = 1, gas_gamma = 5/3, periodic in x and y, to t = 0.2. The HLLD
-- flux (Miyoshi & Kusano 2005) and the GLM correction with c_h set each step (damping alpha = 0.4).
-- The DG twin of moments/creg/rt_mhd_blast_wave.c and the Lua twin of
-- vlasov/creg/rt_dg_mhd_blast_wave_2x.c.
-- T. A. Gardiner & J. M. Stone (2005), "An unsplit Godunov method for ideal MHD via constrained
-- transport", J. Comput. Phys. 205, 509.
--
-- Figures of merit (serendipity p1, 128 x 192 cells, 676 steps): density 0.152 to 2.565, pressure
-- 0.098 to 0.917, largest |B| 1.650 and |u| 0.833 (rt_mhd_blast_wave.c at 128 x 192 cells: 0.149 to
-- 2.606, 0.097 to 0.917, 1.677 and 0.824). The mass changes by less than 3e-14 of its initial value
-- and the energy by -1.8e-4 (the GLM damping). The mean |div B| dx/|B|, with central differences of
-- the cell averages, is 1.2e-3 (rt_mhd_blast_wave.c: 2.2e-3), and |psi| stays below 0.017.

local Vlasov = G0.Vlasov
local MHD = G0.Vlasov.Eq.MHD

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mu0 = 1.0 -- Permeability of free space.
rho = 1.0 -- Fluid mass density.
p_in = 10.0 -- Fluid pressure (disk).
p_out = 0.1 -- Fluid pressure (ambient).
r0 = 0.1 -- Radius of the disk.
B0 = 1.0 -- Magnetic field strength.
theta = pi / 4.0 -- Angle of the magnetic field to the x-axis.

-- Simulation parameters.
Nx = 128 -- Cell count (x-direction).
Ny = 192 -- Cell count (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 1.5 -- Domain size (y-direction).
glm_alpha = 0.4 -- Damping of the GLM correction potential.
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
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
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

      local u = 0.0 -- Fluid velocity (x-direction).
      local v = 0.0 -- Fluid velocity (y-direction).
      local w = 0.0 -- Fluid velocity (z-direction).
      local p = r < r0 and p_in or p_out -- Fluid pressure.

      local Bx = B0 * math.cos(theta) -- Magnetic field (x-direction).
      local By = B0 * math.sin(theta) -- Magnetic field (y-direction).
      local Bz = 0.0 -- Magnetic field (z-direction).

      local mom_x = rho * u -- Fluid momentum density (x-direction).
      local mom_y = rho * v -- Fluid momentum density (y-direction).
      local mom_z = rho * w -- Fluid momentum density (z-direction).
      local Etot = (p / (gas_gamma - 1.0)) + (0.5 * rho * ((u * u) + (v * v) + (w * w))) + (0.5 * ((Bx * Bx) + (By * By) + (Bz * Bz)) / mu0) -- Fluid total energy density.

      -- [rho, rho u, E, B, psi], with psi = 0.
      return rho, mom_x, mom_y, mom_z, Etot, Bx, By, Bz, 0.0
    end,
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
