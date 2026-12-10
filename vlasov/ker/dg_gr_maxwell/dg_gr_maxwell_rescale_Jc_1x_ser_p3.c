#include <gkyl_dg_gr_maxwell_kernels.h> 
GKYL_CU_DH void dg_gr_maxwell_rescale_Jc_1x_ser_p3(const double *J, const double *fields_no_J, double* GKYL_RESTRICT Jfields) 
{ 
  const double *f_comp_no_J;
  double *Jf_comp;
  for (int i=0; i<8; ++i) {
    f_comp_no_J = &fields_no_J[i*4];
    Jf_comp = &Jfields[i*4];
    double Jfields_nodal[4] = {0.0};
    
    Jfields_nodal[0] = J[0]*(-(0.5701294036773671*f_comp_no_J[3])+0.9681844646844028*f_comp_no_J[2]-1.0546722811938851*f_comp_no_J[1]+0.7071067811865475*f_comp_no_J[0]);
    Jfields_nodal[1] = J[1]*(0.7702725556588816*f_comp_no_J[3]-0.5164305132317774*f_comp_no_J[2]-0.41639003950091297*f_comp_no_J[1]+0.7071067811865475*f_comp_no_J[0]);
    Jfields_nodal[2] = J[2]*(-(0.7702725556588816*f_comp_no_J[3])-0.5164305132317774*f_comp_no_J[2]+0.41639003950091297*f_comp_no_J[1]+0.7071067811865475*f_comp_no_J[0]);
    Jfields_nodal[3] = J[3]*(0.5701294036773671*f_comp_no_J[3]+0.9681844646844028*f_comp_no_J[2]+1.0546722811938851*f_comp_no_J[1]+0.7071067811865475*f_comp_no_J[0]);
    
  Jf_comp[0] = 0.24597051986529*Jfields_nodal[3]+0.46113626132125757*Jfields_nodal[2]+0.46113626132125757*Jfields_nodal[1]+0.24597051986529*Jfields_nodal[0]; 
  Jf_comp[1] = 0.3668728630454641*Jfields_nodal[3]+0.271546746793545*Jfields_nodal[2]-0.271546746793545*Jfields_nodal[1]-0.3668728630454641*Jfields_nodal[0]; 
  Jf_comp[2] = 0.3367876570272824*Jfields_nodal[3]-0.3367876570272824*Jfields_nodal[2]-0.3367876570272824*Jfields_nodal[1]+0.3367876570272824*Jfields_nodal[0]; 
  Jf_comp[3] = 0.19832227542449957*Jfields_nodal[3]-0.5023295150965308*Jfields_nodal[2]+0.5023295150965308*Jfields_nodal[1]-0.19832227542449957*Jfields_nodal[0]; 
  }
} 
