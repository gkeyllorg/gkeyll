-- Riemann problem with tangential velocities for the special relativistic Euler equations of an
-- ultra-relativistic gas, p = (gas_gamma - 1) e with gas_gamma = 4/3, with the DG solver (1x,
-- polynomial order 1, vertex positivity limiter only) and the Lax flux: (e, v_x, v_y) = (1, 0.5,
-- 1/3) for x < 0 and (20, 0.5, 0.5) for x > 0 on [-1, 1] with 400 cells, t = 1 (Riemann problem 1
-- of Mach & Pietka 2010, the parameters of moments/creg/rt_gr_ultra_rel_shock.c). e is the
-- rest-frame energy density. The problem of rt_dg_sr_ultra_rel_euler_shock_1x, which uses the HLLC
-- flux.
-- Exact (the jump conditions of the shock and the simple wave of the system, matched in e and v_x
-- at the contact): a shock at -0.3909, the contact at v_x* = 0.03213 with e* = 3.5774 and v_y =
-- 0.2823 (left of it) and 0.7357 (right), and a rarefaction from 0.4575 to 0.8. The cell averages
-- of the final frame differ from the exact ones by 2.22% (E), 2.18% (S_x) and 2.52% (S_y) in L1,
-- relative to the L1 norm of each, against 1.99%, 1.94% and 2.44% with the HLLC flux. The plateaus
-- on the two sides of the contact are not flat: the cell averages of E scatter about the exact ones
-- by 20% rms of the exact E on -0.33 < x < -0.05 and by 4.4% on 0.10 < x < 0.40 (5.6% and 3.3% with
-- the HLLC flux). The mean difference of the cell averages of E from the run with the HLLC flux is
-- 2.05% of the mean E.
-- Reference: P. Mach & M. Pietka (2010), "Exact solution of the hydrodynamical Riemann problem with
-- nonzero tangential velocities and the ultrarelativistic equation of state", Phys. Rev. E 81,
-- 046313.

local Vlasov = G0.Vlasov
local SrUltraRelEuler = G0.Vlasov.Eq.SrUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.

el = 1.0 -- Left rest-frame energy density.
ul = 0.5 -- Left normal velocity.
vl = 1.0 / 3.0 -- Left tangential velocity.

er = 20.0 -- Right rest-frame energy density.
ur = 0.5 -- Right normal velocity.
vr = 0.5 -- Right tangential velocity.

-- Simulation parameters.
Nx = 400 -- Cell count (x-direction).
Lx = 2.0 -- Domain size (x-direction).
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

-- Fluid equations.
sr_ultra_rel_euler = SrUltraRelEuler.new { gasGamma = gas_gamma, rpType = G0.SrUltraRelEulerRP.Lax }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -0.5 * Lx },
  upper = { 0.5 * Lx },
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
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_ultra_rel_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local e, u, v = er, ur, vr
      if x < 0.0 then
        e, u, v = el, ul, vl
      end

      -- Conserved state [E, S_x, S_y, S_z] with the adiabatic index of the object.
      return SrUltraRelEuler.consVars(sr_ultra_rel_euler, e, u, v, 0.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
