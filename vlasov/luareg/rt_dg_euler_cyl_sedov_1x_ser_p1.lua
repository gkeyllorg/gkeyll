-- Sedov blast on the axis of the cylindrical chart of flat space with the DG Euler solver (1x), the
-- HLLC flux and the characteristic slope limiter: the problem of rt_dg_euler_sedov_2x (Section 4.2
-- of X. Zhang and C.-W. Shu (2010), "On positivity-preserving high order discontinuous Galerkin
-- schemes for compressible Euler equations on rectangular meshes", Journal of Computational Physics
-- 229: 8918-8934) with the radius as the coordinate of the grid. The chart (geometry) has the
-- coordinates (r, z, phi); the state is [rho, S_r, S_z, S_phi, E] with the momentum covariant,
-- evolved with the volume element r; the initial condition and the output hold the state times r
-- (the primitive variables are written without it). A gas at rest with density 1 and gamma = 1.4
-- fills r < 1.1; the first cell, the disc r < dr, holds the blast energy per unit length of the
-- axis E = 0.979264 (four times the 0.244816 of the corner cell of the quadrant of
-- rt_dg_euler_sedov_2x) as internal energy, so its energy density is E / (pi dr^2); the edge r = 0
-- is the axis and the outer edge copies; t_end = 1. The ambient pressure is 1e-12, as in
-- rt_dg_euler_sedov_2x. The exact solution is the cylindrical similarity solution: a shock with the
-- density jump (gamma + 1) / (gamma - 1) = 6 at R = (E t^2 / (alpha rho0))^(1/4) = 0.9988, with
-- alpha = 0.9840 (Eq. 12 and Table 4 of J. R. Kamm and F. X. Timmes (2007), "On efficient
-- generation of numerically robust Sedov solutions", Los Alamos report LA-UR-07-2849).
--
-- Figures of merit (serendipity p1, 100 cells, 3651 steps), a cell average of the state being the
-- integral of the written expansion over the cell, over the volume of the cell, and one of a
-- primitive variable the same with the volume element r: the shock, where the density cell averages
-- fall through 3.5, is at r = 1.0012; the largest density cell average is 4.656 and the smallest
-- 1.03e-3, in the cell on the axis; the density cell averages differ from those of the similarity
-- solution by 5.3% of the mean density (L1, weighted with the cell volumes); 2 pi times the
-- integrated energy at t = 0 is 0.979264, the deposit; mass and energy change by less than 5e-13 of
-- their initial values. The Cartesian quadrant run rt_dg_euler_sedov_2x (100 x 100 cells) has the
-- shock at 1.0017 along its walls and 1.0052 on its diagonal, a largest density of 4.942 and an L1
-- difference of 5.6%. This Lua input reproduces the C run bit for bit.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Ambient fluid mass density.
p0 = 1.0e-12 -- Ambient fluid pressure.
E_blast = 0.979264 -- Blast energy per unit length of the axis.

-- Simulation parameters.
Nr = 100 -- Cell count (radial direction).
Lr = 1.1 -- Domain size (radial direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 1.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0 },
  upper = { Lr },
  cells = { Nr },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Chart of flat space: cylindrical, with the grid in r.
    chart = "cylindrical",

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Axis, upper = G0.Topology.Physical }, -- r-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local r = xn[1]

      -- Cell size (radial direction).
      local dr = Lr / Nr

      -- Ambient gas at rest; the disc r < dr holds the blast energy as uniform internal energy.
      local rho = rho0
      local p = p0
      if r < dr then
        p = (gas_gamma - 1.0) * E_blast / (pi * dr * dr)
      end

      local vol = r -- Volume element of the chart.

      -- Set the state times the volume element of the chart: fluid mass density, covariant momentum
      -- density and total energy density.
      return vol * rho, 0.0, 0.0, 0.0, vol * p / (gas_gamma - 1.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
