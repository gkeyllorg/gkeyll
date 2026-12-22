-- Point blast at the origin of the spherical chart of Minkowski space with the DG general
-- relativistic Euler solver (1x), an ideal gas, the HLLC flux and the characteristic slope limiter:
-- rt_dg_euler_sph_sedov_1x for the general relativistic Euler equations, with a hundredth of its
-- energy and ten times its duration, set up as rt_dg_gr_euler_cyl_sedov_1x. The chart (geometry)
-- has the coordinates (r, theta, phi), here at theta = pi/2; the state is
-- sqrt(gamma) [D, S_r, S_theta, S_phi, tau], sqrt(gamma) = r^2, with the momentum index down in the
-- basis of the chart; the initial condition and the output hold that state (the primitive variables
-- are written without sqrt(gamma)). A gas at rest with rho = 1, rho the rest-frame mass density,
-- and gas_gamma = 1.4 fills r < 1.1; the first cell, the ball r < dr, holds the blast energy
-- E = 8.51072e-3 as internal energy (tau), so its pressure is (gas_gamma - 1) E / (4 pi dr^3 / 3) =
-- 610.6 (Theta = p / rho = 610.6); the edge r = 0 is the origin (an axis edge) and the outer edge
-- copies; t_end = 10. The ambient pressure is 1e-12. The blast starts relativistic and slows into
-- the Newtonian regime, where the spherical similarity solution applies (J. R. Kamm and F. X.
-- Timmes (2007), "On efficient generation of numerically robust Sedov solutions", Los Alamos report
-- LA-UR-07-2849): a shock with the density jump (gamma + 1) / (gamma - 1) = 6 at
-- R = (E t^2 / (alpha rho0))^(1/5) = 1.0000 at t = 10, with alpha = 0.8511, moving at
-- 2 R / (5 t) = 0.0400. The relativistic start makes it approximate.
--
-- Figures of merit (serendipity p1, 100 cells, 2333 steps), a cell average of a primitive variable
-- being its integral over the cell with the volume element r^2, over that of r^2: the shock, where
-- the density cell averages fall through 3.5, is at r = 1.0011; the largest density cell average is
-- 4.377 and the smallest 9.72e-6, in the third cell from the origin; the density cell averages
-- differ from those of the similarity solution by 8.1% of the mean density (L1, weighted with the
-- cell volumes); the largest speed is 0.0322; 4 pi times the integrated tau at t = 0 is 8.51072e-3,
-- the deposit; D and tau change by less than 2e-13 of their initial values.

local Vlasov = G0.Vlasov
local GREuler = G0.Vlasov.Eq.GREuler

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Ambient rest-frame mass density.
p0 = 1.0e-12 -- Ambient fluid pressure.
E_blast = 0.00851072 -- Blast energy.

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
    -- Chart of flat space: spherical, with the grid in r.
    chart = "spherical",

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Origin, upper = G0.Topology.Physical }, -- r-direction.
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

      -- Ambient gas at rest; the ball r < dr holds the blast energy as uniform internal energy.
      local rho = rho0
      local p = p0
      if r < dr then
        p = (gas_gamma - 1.0) * E_blast / (4.0 / 3.0 * pi * dr * dr * dr)
      end

      local sqrt_det = r * r -- Square root of the determinant of the spatial metric.

      -- Set the conserved state sqrt(gamma) [D, S_r, S_theta, S_phi, tau] of the gas at rest, momentum index
      -- down: D = rho and tau = p / (gas_gamma - 1).
      return sqrt_det * rho, 0.0, 0.0, 0.0, sqrt_det * p / (gas_gamma - 1.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
