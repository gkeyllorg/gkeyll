-- Orszag-Tang vortex with the DG MHD solver (2x, polynomial order 1, characteristic slope limiter
-- and positivity limiter), gas_gamma = 5/3, periodic in x and y: the vortex steepens into
-- interacting shocks. The Roe flux (Cargo & Gallice 1997) and the GLM correction with c_h set each
-- step (damping alpha = 0.4); to t = 0.5. Variant of rt_dg_mhd_ot_2x (HLLD flux) with the Roe
-- Riemann solver; the DG twin of moments/creg/rt_mhd_ot.c (which uses the eight-wave scheme, a
-- finite-volume scheme only). Lua twin of creg/rt_dg_mhd_ot_roe_2x.c.
--
-- Figures of merit (serendipity p1, 128 x 128 cells, 1188 steps): the L1 differences of the cell
-- averages of the density and of |B| from the last frame of rt_dg_mhd_ot_2x, over the mean
-- magnitude of each there, are 1.6e-3 and 1.9e-3; the largest |B| of the cell averages is 0.830
-- (rt_dg_mhd_ot_2x: 0.832).
-- S. A. Orszag & C.-M. Tang (1979), "Small-scale structure of two-dimensional magnetohydrodynamic
-- turbulence", J. Fluid Mech. 90, 129.
-- P. Cargo & G. Gallice (1997), "Roe matrices for ideal MHD and systematic construction of Roe
-- matrices for systems of conservation laws", J. Comput. Phys. 136, 446.

local Vlasov = G0.Vlasov
local MHD = G0.Vlasov.Eq.MHD

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mu0 = 1.0 -- Permeability of free space.
rho = 25.0 / (36.0 * pi) -- Fluid mass density.
p = 5.0 / (12.0 * pi) -- Fluid pressure.
B0 = 1.0 / math.sqrt(4.0 * pi) -- Reference magnetic field strength.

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

t_end = 0.5 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations: GLM with c_h set each step (glmCh = 0).
mhd = MHD.new { gasGamma = gas_gamma, mu0 = mu0, rpType = G0.MHDRP.Roe, divergenceConstraint = G0.DivB.GLM, glmAlpha = glm_alpha }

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

      local u = math.sin(2.0 * pi * y) -- Fluid velocity (x-direction).
      local v = -math.sin(2.0 * pi * x) -- Fluid velocity (y-direction).
      local w = 0.0 -- Fluid velocity (z-direction).

      local Bx = B0 * math.sin(2.0 * pi * y) -- Magnetic field (x-direction).
      local By = B0 * math.sin(4.0 * pi * x) -- Magnetic field (y-direction).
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
