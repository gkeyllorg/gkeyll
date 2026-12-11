#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH void maxwell_divide_map_jac_1x_ser_p1(const struct gkyl_dg_map_vol *map, const double *em,
    double* GKYL_RESTRICT em_no_J) 
{ 
  // map:     Terms of the map of the grid at the nodes: node i (of 3 volume Gauss-Legendre
  //          nodes) takes map[i].
  // em:      [Ex, Ey, Ez, Bx, By, Bz, phi, psi] times the Jacobian of the map.
  // em_no_J: Output fields without the Jacobian.

  for (int c = 0; c < 8; ++c) { 
    const double *f = &em[c*2]; 
    double *g = &em_no_J[c*2]; 

    double v_n[3]; 
    v_n[0] = map[0].rjac*(0.7071067811865475*f[0]-0.9486832980505137*f[1]); 
    v_n[1] = map[1].rjac*(0.7071067811865475*f[0]); 
    v_n[2] = map[2].rjac*(0.9486832980505137*f[1]+0.7071067811865475*f[0]); 

    g[0] = 0.39283710065919303*v_n[2]+0.6285393610547091*v_n[1]+0.39283710065919303*v_n[0]; 
    g[1] = 0.5270462766947298*v_n[2]-0.5270462766947298*v_n[0]; 
  } 
} 
