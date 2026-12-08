#include <gkyl_pkpm_kinetic_kernels.h> 
GKYL_CU_DH void pkpm_harm_mat_1x_ser_p1(int e, const double *dxv, const double *jacob_pos, const double *ho,
  double* GKYL_RESTRICT mat) 
{ 
  // e:         Entry of the stored operator (0 <= e < 162). 
  // dxv[NDIM]: Cell spacing (computational). 
  // jacob_pos: Position-map Jacobian per configuration direction (cdim blocks of 2 equal entries). 
  // ho:        Stored operator of the configuration cell (gkyl_pkpm_harm_ops.h): 162 entries of 3 modes. 
  // mat:       Output 2 x 2 matrices of the entries, of which entry e is written: int phi_m Q_k phi_l ho[e][k] 
  //            (the couplings of direction d: (2/(dx_d J_d)) int d_d phi_m Q_k phi_l ho[e][k]); structural 
  //            zeros are not written. 
  const double *ho_e = &ho[3*e]; 
  double *mat_e = &mat[4*e]; 
  if (e < 151) { 
    mat_e[0] = 0.7071067811865475*ho_e[0]; 
    mat_e[1] = 0.7071067811865475*ho_e[1]; 
    mat_e[2] = 0.7071067811865475*ho_e[1]; 
    mat_e[3] = 0.6324555320336759*ho_e[2]+0.7071067811865475*ho_e[0]; 
  } else { 
    const double dx10 = 2.0/(dxv[0]*jacob_pos[0]); 
    mat_e[2] = 1.224744871391589*ho_e[0]*dx10; 
    mat_e[3] = 1.224744871391589*ho_e[1]*dx10; 
  } 
} 
