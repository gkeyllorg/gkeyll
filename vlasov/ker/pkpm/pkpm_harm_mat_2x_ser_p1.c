#include <gkyl_pkpm_kinetic_kernels.h> 
GKYL_CU_DH void pkpm_harm_mat_2x_ser_p1(int e, const double *dxv, const double *jacob_pos, const double *ho,
  double* GKYL_RESTRICT mat) 
{ 
  // e:         Entry of the stored operator (0 <= e < 173). 
  // dxv[NDIM]: Cell spacing (computational). 
  // jacob_pos: Position-map Jacobian per configuration direction (cdim blocks of 2 equal entries). 
  // ho:        Stored operator of the configuration cell (gkyl_pkpm_harm_ops.h): 173 entries of 9 modes. 
  // mat:       Output 4 x 4 matrices of the entries, of which entry e is written: int phi_m Q_k phi_l ho[e][k] 
  //            (the couplings of direction d: (2/(dx_d J_d)) int d_d phi_m Q_k phi_l ho[e][k]); structural 
  //            zeros are not written. 
  const double *ho_e = &ho[9*e]; 
  double *mat_e = &mat[16*e]; 
  if (e < 151) { 
    mat_e[0] = 0.5*ho_e[0]; 
    mat_e[1] = 0.5*ho_e[1]; 
    mat_e[2] = 0.5*ho_e[3]; 
    mat_e[3] = 0.5*ho_e[4]; 
    mat_e[4] = 0.5*ho_e[1]; 
    mat_e[5] = 0.4472135954999579*ho_e[2]+0.5*ho_e[0]; 
    mat_e[6] = 0.5*ho_e[4]; 
    mat_e[7] = 0.4472135954999579*ho_e[5]+0.5*ho_e[3]; 
    mat_e[8] = 0.5*ho_e[3]; 
    mat_e[9] = 0.5*ho_e[4]; 
    mat_e[10] = 0.4472135954999579*ho_e[6]+0.5*ho_e[0]; 
    mat_e[11] = 0.4472135954999579*ho_e[7]+0.5*ho_e[1]; 
    mat_e[12] = 0.5*ho_e[4]; 
    mat_e[13] = 0.4472135954999579*ho_e[5]+0.5*ho_e[3]; 
    mat_e[14] = 0.4472135954999579*ho_e[7]+0.5*ho_e[1]; 
    mat_e[15] = 0.4*ho_e[8]+0.4472135954999579*ho_e[6]+0.4472135954999579*ho_e[2]+0.5*ho_e[0]; 
  } else if (e < 162) { 
    const double dx10 = 2.0/(dxv[0]*jacob_pos[0]); 
    mat_e[4] = 0.8660254037844386*ho_e[0]*dx10; 
    mat_e[5] = 0.8660254037844386*ho_e[1]*dx10; 
    mat_e[6] = 0.8660254037844386*ho_e[3]*dx10; 
    mat_e[7] = 0.8660254037844386*ho_e[4]*dx10; 
    mat_e[12] = 0.8660254037844386*ho_e[3]*dx10; 
    mat_e[13] = 0.8660254037844386*ho_e[4]*dx10; 
    mat_e[14] = (0.7745966692414833*ho_e[6]+0.8660254037844386*ho_e[0])*dx10; 
    mat_e[15] = (0.7745966692414833*ho_e[7]+0.8660254037844386*ho_e[1])*dx10; 
  } else { 
    const double dx11 = 2.0/(dxv[1]*jacob_pos[2]); 
    mat_e[8] = 0.8660254037844386*ho_e[0]*dx11; 
    mat_e[9] = 0.8660254037844386*ho_e[1]*dx11; 
    mat_e[10] = 0.8660254037844386*ho_e[3]*dx11; 
    mat_e[11] = 0.8660254037844386*ho_e[4]*dx11; 
    mat_e[12] = 0.8660254037844386*ho_e[1]*dx11; 
    mat_e[13] = (0.7745966692414833*ho_e[2]+0.8660254037844386*ho_e[0])*dx11; 
    mat_e[14] = 0.8660254037844386*ho_e[4]*dx11; 
    mat_e[15] = (0.7745966692414833*ho_e[5]+0.8660254037844386*ho_e[3])*dx11; 
  } 
} 
