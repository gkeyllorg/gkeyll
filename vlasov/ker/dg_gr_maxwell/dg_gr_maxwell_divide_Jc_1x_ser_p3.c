#include <gkyl_dg_gr_maxwell_kernels.h> 
GKYL_CU_DH void dg_gr_maxwell_divide_Jc_1x_ser_p3(const double *J, const double *Jfields, double* GKYL_RESTRICT fields_no_J) 
{ 
  const double *Jf_comp;
  double *f_comp_no_J;
  for (int i=0; i<8; ++i) {
  Jf_comp = &Jfields[i*4];
  f_comp_no_J = &fields_no_J[i*4];
    double fields_no_J_nodal[4] = {0.0};
    
    fields_no_J_nodal[0] = 1.0/J[0]*(-(0.5701294036773671*Jf_comp[3])+0.9681844646844028*Jf_comp[2]-1.0546722811938851*Jf_comp[1]+0.7071067811865475*Jf_comp[0]);
    fields_no_J_nodal[1] = 1.0/J[1]*(0.7702725556588816*Jf_comp[3]-0.5164305132317774*Jf_comp[2]-0.41639003950091297*Jf_comp[1]+0.7071067811865475*Jf_comp[0]);
    fields_no_J_nodal[2] = 1.0/J[2]*(-(0.7702725556588816*Jf_comp[3])-0.5164305132317774*Jf_comp[2]+0.41639003950091297*Jf_comp[1]+0.7071067811865475*Jf_comp[0]);
    fields_no_J_nodal[3] = 1.0/J[3]*(0.5701294036773671*Jf_comp[3]+0.9681844646844028*Jf_comp[2]+1.0546722811938851*Jf_comp[1]+0.7071067811865475*Jf_comp[0]);
  
  f_comp_no_J[0] = 0.24597051986529*fields_no_J_nodal[3]+0.46113626132125757*fields_no_J_nodal[2]+0.46113626132125757*fields_no_J_nodal[1]+0.24597051986529*fields_no_J_nodal[0]; 
  f_comp_no_J[1] = 0.3668728630454641*fields_no_J_nodal[3]+0.271546746793545*fields_no_J_nodal[2]-0.271546746793545*fields_no_J_nodal[1]-0.3668728630454641*fields_no_J_nodal[0]; 
  f_comp_no_J[2] = 0.3367876570272824*fields_no_J_nodal[3]-0.3367876570272824*fields_no_J_nodal[2]-0.3367876570272824*fields_no_J_nodal[1]+0.3367876570272824*fields_no_J_nodal[0]; 
  f_comp_no_J[3] = 0.19832227542449957*fields_no_J_nodal[3]-0.5023295150965308*fields_no_J_nodal[2]+0.5023295150965308*fields_no_J_nodal[1]-0.19832227542449957*fields_no_J_nodal[0]; 
  }
} 
