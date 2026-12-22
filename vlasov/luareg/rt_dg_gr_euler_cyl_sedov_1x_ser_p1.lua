-- Blast on the axis of the cylindrical chart of Minkowski space with the DG general relativistic
-- Euler solver (1x), an ideal gas, the HLLC flux and the characteristic slope limiter:
-- rt_dg_euler_cyl_sedov_1x for the general relativistic Euler equations, with a hundredth of its
-- energy and ten times its duration, as rt_dg_sr_euler_axi_sedov_2x. The chart (geometry) has the
-- coordinates (r, z, phi); the state is sqrt(gamma) [D, S_r, S_z, S_phi, tau], sqrt(gamma) = r,
-- with the momentum index down in the basis of the chart; the initial condition and the output hold
-- that state (the primitive variables are written without sqrt(gamma)). A gas at rest with rho = 1,
-- rho the rest-frame mass density, and gas_gamma = 1.4 fills r < 1.1; the first cell, the disc r <
-- dr, holds the blast energy per unit length of the axis E = 9.79264e-3 as internal energy (tau),
-- so its pressure is (gas_gamma - 1) E / (pi dr^2) = 10.30 (Theta = p / rho = 10.30); the
-- edge r = 0 is the axis and the outer edge copies; t_end = 10. The ambient pressure is 1e-12. The
-- blast starts relativistic and slows into the Newtonian regime, where the cylindrical similarity
-- solution applies (J. R. Kamm and F. X. Timmes (2007), "On efficient generation of numerically
-- robust Sedov solutions", Los Alamos report LA-UR-07-2849): a shock with the density jump
-- (gamma + 1) / (gamma - 1) = 6 at R = (E t^2 / (alpha rho0))^(1/4) = 0.9988 at t = 10, with alpha
-- = 0.9840, moving at R / (2 t) = 0.0499. The relativistic start makes it approximate.
--
-- Figures of merit (serendipity p1, 100 cells, 1816 steps), a cell average of a primitive variable
-- being its integral over the cell with the volume element r, over that of r: the shock, where the
-- density cell averages fall through 3.5, is at r = 1.0010; the largest density cell average is
-- 4.660 and the smallest 4.89e-4, in the cell on the axis; the density cell averages differ from
-- those of the similarity solution by 5.9% of the mean density (L1, weighted with the cell
-- volumes); the largest speed is 0.0402; 2 pi times the integrated tau at t = 0 is 9.79264e-3, the
-- deposit; D and tau change by less than 2e-13 of their initial values.

local Vlasov = G0.Vlasov
local GREuler = G0.Vlasov.Eq.GREuler

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Ambient rest-frame mass density.
p0 = 1.0e-12 -- Ambient fluid pressure.
E_blast = 0.00979264 -- Blast energy per unit length of the axis.

-- Simulation parameters.
Nr = 100 -- Cell count (radial direction).
Lr = 1.1 -- Domain size (radial direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 10.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
gr_euler = GREuler.new { gasGamma = gas_gamma, rpType = "hllc" }

-- Spacetime: Minkowski.
spacetime = Vlasov.Spacetime.new { metric = Vlasov.Spacetime.Minkowski.new { } }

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

  -- Spacetime of the fluid.
  spacetime = spacetime,

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = gr_euler,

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

      local sqrt_det = r -- Square root of the determinant of the spatial metric.

      -- Set the conserved state sqrt(gamma) [D, S_r, S_z, S_phi, tau] of the gas at rest, momentum index
      -- down: D = rho and tau = p / (gas_gamma - 1).
      return sqrt_det * rho, 0.0, 0.0, 0.0, sqrt_det * p / (gas_gamma - 1.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
