#include <gkyl_pkpm_remap_flux_kernels.h> 
#include <gkyl_pkpm_harm_coeffs.h> 
GKYL_CU_DH void pkpm_remap_flux_store_y_2x1v_ser_p1(const double *wpsi, const double *rot, const double *proj,
  double* GKYL_RESTRICT flux) 
{ 
  // wpsi:  Weight of the transverse node times the area element of the face and the 
  //        transverse modes at the node. 
  // rot:   Frame of the node: rot[3*a + i], component i of vector a. 
  // proj:  Legendre projections in w of the eight blocks at the node, the vector blocks in 
  //        the frame of the node: proj[m*8 + c]. 
  // flux:  Accumulated surface modes of one side of the face: flux[c*6 + k]. 
  double Z[24]; 
  pkpm_harm_from_frame(rot, &proj[0], &Z[0]); 
  pkpm_harm_from_frame(rot, &proj[8], &Z[8]); 
  pkpm_harm_from_frame(rot, &proj[16], &Z[16]); 
  for (int c = 0; c < 8; ++c) { 
    double *out = &flux[c*6]; 
    out[0] += 2.0*wpsi[0]*Z[0 + c]; 
    out[1] += 2.886751345948129*wpsi[1]*Z[0 + c]; 
    out[2] += 2.886751345948129*wpsi[0]*Z[8 + c]; 
    out[3] += 4.166666666666667*wpsi[1]*Z[8 + c]; 
    out[4] += -3.4401045807689083*wpsi[0]*Z[16 + c]; 
    out[5] += -4.9653632643684835*wpsi[1]*Z[16 + c]; 
  } 
} 
