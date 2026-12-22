-- Rigid rotation about the axis in the cylindrical chart of Minkowski space with the DG general
-- relativistic Euler solver (2x) and the HLLC flux, without the slope limiter (the flow is smooth):
-- rt_dg_euler_cyl_rot_2x for the general relativistic Euler equations. The chart (geometry) has the
-- coordinates (r, z, phi), the grid being in (r, z); the state is
-- sqrt(gamma) [D, S_r, S_z, S_phi, tau], sqrt(gamma) = r, with the momentum index down in the basis
-- of the chart (S_phi = rho h W^2 r^2 Omega, the density of angular momentum); the initial
-- condition and the output hold that state (the primitive variables, [rho, v^r, v^z, v^phi, p] with
-- the velocity index up, are written without sqrt(gamma)). A gas of uniform rest-frame density
-- rho0 = 1 with gas_gamma = 1.4 turns at the angular velocity Omega = 0.5 on [0, 1] x [0, 1], at
-- the speed 0.5 at r = 1, with the specific enthalpy h = h_axis W^(gas_gamma / (gas_gamma - 1)),
-- W = (1 - Omega^2 r^2)^(-1/2), h_axis = 1 + gas_gamma / (gas_gamma - 1) p_axis / rho0 and
-- p_axis = 1, so the pressure (gas_gamma - 1) rho0 (h - 1) / gas_gamma rises from 1 to 1.804. The
-- state is steady (derived): with v^r = v^z = 0 and nothing depending on z and phi the equations of
-- D, S_z, S_phi and tau hold identically, and the radial one reduces to
-- dp/dr = rho h W^2 Omega^2 r = rho h d ln(W)/dr, which h(r) satisfies at uniform rho. The
-- edge r = 0 is the axis and the other three edges are reflecting walls; t_end = 2 (2 pi / Omega),
-- two turns.
--
-- Figures of merit (serendipity p1, 32 x 32 cells, 2991 steps), a cell average of a primitive
-- variable being its integral over the cell with the volume element r, over that of r: between the
-- first and the last frame the cell averages of the density and of S_phi change by 6.2e-6 and
-- 6.1e-6 of their sums (L1, weighted with the cell volumes), the density by at most 9.4e-5, in the
-- cells on the axis; in the last frame the pressure differs from the exact one by at most 6.6e-5 of
-- its largest value, the radial velocity is at most 6.9e-7 and the cell averages are uniform in z
-- to round-off (below 1e-13); the integrated D, S_phi and tau, 0.535898 (4 (1 - sqrt(3)/2) for D),
-- 0.951705 and 2.146867 per radian, change by less than 1e-12 of their values. The angular velocity
-- v^phi of the primitive variables is within 2.0% of Omega in its cell averages of the last frame
-- except in the cells on the axis, where it is 0.266.

local Vlasov = G0.Vlasov
local GREuler = G0.Vlasov.Eq.GREuler

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Rest-frame mass density.
Omega = 0.5 -- Angular velocity.
p_axis = 1.0 -- Fluid pressure on the axis.

-- Simulation parameters.
Nr = 32 -- Cell count (radial direction).
Nz = 32 -- Cell count (axial direction).
Lr = 1.0 -- Domain size (radial direction).
Lz = 1.0 -- Domain size (axial direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 2.0 * (2.0 * pi / Omega) -- Final simulation time.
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
  lower = { 0.0, 0.0 },
  upper = { Lr, Lz },
  cells = { Nr, Nz },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Chart of flat space: cylindrical, with the grid in (r, z).
    chart = "cylindrical",

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Axis, upper = G0.Topology.Physical }, -- r-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- z-direction.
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

      -- Rigid rotation about the axis at the uniform rest-frame density rho0, with the enthalpy that
      -- balances it, h = h_axis W^(gas_gamma / (gas_gamma - 1)).
      local rho = rho0
      local vphi = Omega * r -- Azimuthal speed.
      local w = 1.0 / math.sqrt(1.0 - vphi * vphi) -- Lorentz factor.
      local h_axis = 1.0 + gas_gamma / (gas_gamma - 1.0) * p_axis / rho
      local h = h_axis * w ^ (gas_gamma / (gas_gamma - 1.0)) -- Specific enthalpy.
      local p = (gas_gamma - 1.0) / gas_gamma * rho * (h - 1.0)

      local sqrt_det = r -- Square root of the determinant of the spatial metric.

      -- Set the conserved state sqrt(gamma) [D, S_r, S_z, S_phi, tau], momentum index down
      -- (S_phi = rho h W^2 r vphi, the density of angular momentum).
      return sqrt_det * rho * w, 0.0, 0.0, sqrt_det * rho * h * w * w * r * vphi, sqrt_det * (rho * h * w * w - p - rho * w)
    end,

    bcx = { upper = { type = G0.SpeciesBc.bcReflect } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  skipField = true,
}

vlasovApp:run()
