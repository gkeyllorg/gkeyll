#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH void maxwell_divide_map_jac_1x_ser_p2(const struct gkyl_dg_map_vol *map, const double *em,
    double* GKYL_RESTRICT em_no_J) 
{ 
  // map:     Terms of the map of the grid at the nodes: node i (of 4 volume Gauss-Legendre
  //          nodes) takes map[i].
  // em:      [Ex, Ey, Ez, Bx, By, Bz, phi, psi] times the Jacobian of the map.
  // em_no_J: Output fields without the Jacobian.

  for (int c = 0; c < 8; ++c) { 
    const double *f = &em[c*3]; 
    double *g = &em_no_J[c*3]; 

    double v_n[4]; 
    v_n[0] = map[0].rjac*(0.9681844646844028*f[2]-1.0546722811938851*f[1]+0.7071067811865475*f[0]); 
    v_n[1] = map[1].rjac*(-(0.5164305132317774*f[2])-0.41639003950091297*f[1]+0.7071067811865475*f[0]); 
    v_n[2] = map[2].rjac*(-(0.5164305132317774*f[2])+0.41639003950091297*f[1]+0.7071067811865475*f[0]); 
    v_n[3] = map[3].rjac*(0.9681844646844028*f[2]+1.0546722811938851*f[1]+0.7071067811865475*f[0]); 

    g[0] = 0.24597051986529*v_n[3]+0.46113626132125757*v_n[2]+0.46113626132125757*v_n[1]+0.24597051986529*v_n[0]; 
    g[1] = 0.3668728630454641*v_n[3]+0.271546746793545*v_n[2]-0.271546746793545*v_n[1]-0.3668728630454641*v_n[0]; 
    g[2] = 0.3367876570272824*v_n[3]-0.3367876570272824*v_n[2]-0.3367876570272824*v_n[1]+0.3367876570272824*v_n[0]; 
  } 
} 
