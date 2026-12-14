-- Rigid rotation about the axis in the cylindrical chart of flat space with the DG Euler solver
-- (2x) and the HLLC flux, without the slope limiter (the flow is smooth). The chart (geometry) has
-- the coordinates (r, z, phi), the grid being in (r, z); the state is [rho, S_r, S_z, S_phi, E]
-- with the momentum covariant (S_phi = rho r^2 Omega, the density of angular momentum), evolved
-- with the volume element r; the initial condition and the output hold the state times r (the
-- primitive variables are written without it). A gas of density rho0 = 1 with gamma = 1.4 turns at
-- the angular velocity Omega = 0.5 on [0, 1] x [0, 1] with the pressure p = p_axis + rho0 Omega^2
-- r^2 / 2, p_axis = 1 (values chosen for this test). The state is steady (derived): with v_r = v_z
-- = 0 and nothing depending on z and phi the equations of mass, axial momentum, angular momentum
-- and energy hold identically, and the radial one reduces to dp/dr = rho v_phi^2 / r = rho0 Omega^2
-- r. The edge r = 0 is the axis and the other three edges are reflecting walls; t_end = 2 (2 pi /
-- Omega), two turns.
--
-- Figures of merit (serendipity p1, 32 x 32 cells, 6727 steps), a cell average of the state being
-- the integral of the written expansion over the cell, over the volume of the cell, and one of a
-- primitive variable the same with the volume element r: between the first and the last frame the
-- cell averages change by 2.0e-6 (density) and 1.9e-6 (S_phi) of their sums (L1, weighted with the
-- cell volumes), the density by at most 2.0e-5, in the cells on the axis; in the last frame the
-- radial velocity is at most 6.0e-7 and the cell averages are uniform in z to round-off (below
-- 2e-13); the integrated mass, angular momentum (the integral of S_phi) and energy, 1/2, 1/8 and
-- 1.359375 per radian, change by less than 1e-12 of their values. The angular velocity u^phi of the
-- primitive variables is within 1.1% of Omega in its cell averages of the last frame except in the
-- cells on the axis, where it is 0.356. This Lua input reproduces the C run bit for bit.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Fluid mass density.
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

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local r = xn[1]

      -- Rigid rotation about the axis with the pressure that balances it.
      local rho = rho0
      local vphi = Omega * r -- Azimuthal speed.
      local p = p_axis + 0.5 * rho * vphi * vphi

      local vol = r -- Volume element of the chart.

      -- Set the state times the volume element of the chart: fluid mass density, covariant momentum
      -- density (S_phi = rho r vphi) and total energy density.
      return vol * rho, 0.0, 0.0, vol * rho * r * vphi, vol * (p / (gas_gamma - 1.0) + 0.5 * rho * vphi * vphi)
    end,

    bcx = { upper = { type = G0.SpeciesBc.bcReflect } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  skipField = true,
}

vlasovApp:run()
