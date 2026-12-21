-- Ryu-Jones shock tube 2a with the DG MHD solver (1x, polynomial order 1, characteristic slope
-- limiter and positivity limiter; D. Ryu and T. W. Jones (1995), Astrophys. J. 442, 228), gas_gamma
-- = 5/3, all three components of the field and the velocity: fast and slow shocks, rotational
-- discontinuities and a contact; copy boundaries, to t = 0.2, the Roe flux (Cargo & Gallice) and no
-- divergence treatment (B_x is uniform in 1D). The DG twin of moments/creg/rt_mhd_rj2.c.
--
-- Figures of merit (serendipity p1, 256 cells, 494 steps): L1 errors of rho, the momentum along x,
-- y and z, E, B_y and B_z, over their mean magnitudes, relative to a finite-volume run of the twin
-- with 4096 cells averaged to the cells here: 1.8e-3, 2.6e-3, 2.3e-2, 5.4e-3, 1.5e-3, 1.8e-3 and
-- 3.0e-3 (the twin: 2.0e-3, 2.8e-3, 3.0e-2, 7.4e-3, 1.6e-3, 2.2e-3 and 4.1e-3 with 256 cells, 0.4
-- times that with 512). This Lua run matches the C twin (vlasov/creg/rt_dg_mhd_rj2_1x.c) to
-- round-off.

local Vlasov = G0.Vlasov
local MHD = G0.Vlasov.Eq.MHD

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mu0 = 1.0 -- Permeability of free space.

rhol = 1.08 -- Left fluid mass density.
ul = 1.2 -- Left fluid velocity (x-direction).
vl = 0.01 -- Left fluid velocity (y-direction).
wl = 0.5 -- Left fluid velocity (z-direction).
pl = 0.95 -- Left fluid pressure.

Bx_l = 2.0 / math.sqrt(4.0 * pi) -- Left magnetic field (x-direction).
By_l = 3.6 / math.sqrt(4.0 * pi) -- Left magnetic field (y-direction).
Bz_l = 2.0 / math.sqrt(4.0 * pi) -- Left magnetic field (z-direction).

rhor = 1.0 -- Right fluid mass density.
ur = 0.0 -- Right fluid velocity (x-direction).
vr = 0.0 -- Right fluid velocity (y-direction).
wr = 0.0 -- Right fluid velocity (z-direction).
pr = 1.0 -- Right fluid pressure.

Bx_r = 2.0 / math.sqrt(4.0 * pi) -- Right magnetic field (x-direction).
By_r = 4.0 / math.sqrt(4.0 * pi) -- Right magnetic field (y-direction).
Bz_r = 2.0 / math.sqrt(4.0 * pi) -- Right magnetic field (z-direction).

-- Simulation parameters.
Nx = 256 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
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
mhd = MHD.new { gasGamma = gas_gamma, mu0 = mu0, rpType = G0.MHDRP.Roe, divergenceConstraint = G0.DivB.None }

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
  mhd = Vlasov.FluidSpecies.new {
    equation = mhd,
    limitFluid = true, -- Characteristic slope limiter.

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local rho = 0.0
      local u = 0.0
      local v = 0.0
      local w = 0.0
      local p = 0.0

      local Bx = 0.0
      local By = 0.0
      local Bz = 0.0 -- Magnetic field (z-direction).

      if x < 0.5 then
        rho = rhol -- Fluid mass density (left).
        u = ul -- Fluid velocity (x-direction, left).
        v = vl -- Fluid velocity (y-direction, left).
        w = wl -- Fluid velocity (z-direction, left).
        p = pl -- Fluid pressure (left).

        Bx = Bx_l -- Magnetic field (x-direction, left).
        By = By_l -- Magnetic field (y-direction, left).
        Bz = Bz_l -- Magnetic field (z-direction, left).
      else
        rho = rhor -- Fluid mass density (right).
        u = ur -- Fluid velocity (x-direction, right).
        v = vr -- Fluid velocity (y-direction, right).
        w = wr -- Fluid velocity (z-direction, right).
        p = pr -- Fluid pressure (right).

        Bx = Bx_r -- Magnetic field (x-direction, right).
        By = By_r -- Magnetic field (y-direction, right).
        Bz = Bz_r -- Magnetic field (z-direction, right).
      end

      local mom_x = rho * u -- Fluid momentum density (x-direction).
      local mom_y = rho * v -- Fluid momentum density (y-direction).
      local mom_z = rho * w -- Fluid momentum density (z-direction).
      local Etot = (p / (gas_gamma - 1.0)) + (0.5 * rho * ((u * u) + (v * v) + (w * w))) + (0.5 * ((Bx * Bx) + (By * By) + (Bz * Bz)) / mu0) -- Fluid total energy density.

      -- [rho, rho u, E, B, psi], with psi = 0.
      return rho, mom_x, mom_y, mom_z, Etot, Bx, By, Bz, 0.0
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
