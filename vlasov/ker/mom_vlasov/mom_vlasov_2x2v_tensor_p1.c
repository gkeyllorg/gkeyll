#include <gkyl_mom_vlasov_kernels.h> 
GKYL_CU_DH void mom_vlasov_M0_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
  const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[2]*dxv[3]/4; 
  out[0] += 2.0*f[0]*volFact; 
  out[1] += 2.0*f[1]*volFact; 
  out[2] += 2.0*f[2]*volFact; 
  out[3] += 2.0*f[5]*volFact; 
} 
GKYL_CU_DH void mom_vlasov_M2ij_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
  const double *vmap, const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[2]*dxv[3]/4; 
  const double *vmap_vx = &vmap[0]; 
  const double *vmap_vy = &vmap[4]; 
  const double vmap_vx0_sq = vmap_vx[0]*vmap_vx[0]; 
  const double vmap_vx1_sq = vmap_vx[1]*vmap_vx[1]; 
  const double vmap_vx2_sq = vmap_vx[2]*vmap_vx[2]; 
  const double vmap_vx3_sq = vmap_vx[3]*vmap_vx[3]; 
  const double vmap_vy0_sq = vmap_vy[0]*vmap_vy[0]; 
  const double vmap_vy1_sq = vmap_vy[1]*vmap_vy[1]; 
  const double vmap_vy2_sq = vmap_vy[2]*vmap_vy[2]; 
  const double vmap_vy3_sq = vmap_vy[3]*vmap_vy[3]; 
  out[0] += (0.5962847939999438*f[11]*vmap_vx3_sq+f[0]*vmap_vx3_sq+0.6388765649999399*f[11]*vmap_vx2_sq+f[0]*vmap_vx2_sq+0.8944271909999159*f[11]*vmap_vx1_sq+f[0]*vmap_vx1_sq+f[0]*vmap_vx0_sq+1.7566201313073593*vmap_vx[1]*vmap_vx[3]*f[11]+2.0*vmap_vx[0]*vmap_vx[2]*f[11]+1.7566201313073593*vmap_vx[2]*f[3]*vmap_vx[3]+1.7888543819998317*vmap_vx[1]*vmap_vx[2]*f[3]+2.0*vmap_vx[0]*vmap_vx[1]*f[3])*volFact; 
  out[1] += (0.5962847939999442*f[17]*vmap_vx3_sq+f[1]*vmap_vx3_sq+0.63887656499994*f[17]*vmap_vx2_sq+f[1]*vmap_vx2_sq+0.8944271909999161*f[17]*vmap_vx1_sq+f[1]*vmap_vx1_sq+f[1]*vmap_vx0_sq+1.7566201313073595*vmap_vx[1]*vmap_vx[3]*f[17]+2.0000000000000004*vmap_vx[0]*vmap_vx[2]*f[17]+1.7566201313073593*vmap_vx[2]*vmap_vx[3]*f[6]+1.7888543819998317*vmap_vx[1]*vmap_vx[2]*f[6]+2.0*vmap_vx[0]*vmap_vx[1]*f[6])*volFact; 
  out[2] += (0.5962847939999442*f[18]*vmap_vx3_sq+f[2]*vmap_vx3_sq+0.63887656499994*f[18]*vmap_vx2_sq+f[2]*vmap_vx2_sq+0.8944271909999161*f[18]*vmap_vx1_sq+f[2]*vmap_vx1_sq+f[2]*vmap_vx0_sq+1.7566201313073595*vmap_vx[1]*vmap_vx[3]*f[18]+2.0000000000000004*vmap_vx[0]*vmap_vx[2]*f[18]+1.7566201313073593*vmap_vx[2]*vmap_vx[3]*f[7]+1.7888543819998317*vmap_vx[1]*vmap_vx[2]*f[7]+2.0*vmap_vx[0]*vmap_vx[1]*f[7])*volFact; 
  out[3] += (0.5962847939999438*f[24]*vmap_vx3_sq+f[5]*vmap_vx3_sq+0.6388765649999399*f[24]*vmap_vx2_sq+f[5]*vmap_vx2_sq+0.8944271909999159*f[24]*vmap_vx1_sq+f[5]*vmap_vx1_sq+f[5]*vmap_vx0_sq+1.7566201313073593*vmap_vx[1]*vmap_vx[3]*f[24]+2.0*vmap_vx[0]*vmap_vx[2]*f[24]+1.7566201313073593*vmap_vx[2]*vmap_vx[3]*f[13]+1.7888543819998317*vmap_vx[1]*vmap_vx[2]*f[13]+2.0*vmap_vx[0]*vmap_vx[1]*f[13])*volFact; 
  out[4] += (vmap_vx[2]*vmap_vy[2]*f[30]+1.0000000000000002*vmap_vx[1]*vmap_vy[2]*f[22]+1.0000000000000002*vmap_vy[1]*vmap_vx[2]*f[19]+vmap_vx[0]*vmap_vy[2]*f[12]+vmap_vy[0]*vmap_vx[2]*f[11]+vmap_vx[1]*vmap_vy[1]*f[10]+vmap_vx[0]*vmap_vy[1]*f[4]+vmap_vy[0]*vmap_vx[1]*f[3]+f[0]*vmap_vx[0]*vmap_vy[0])*volFact; 
  out[5] += (vmap_vx[2]*vmap_vy[2]*f[33]+vmap_vx[1]*vmap_vy[2]*f[28]+vmap_vy[1]*vmap_vx[2]*f[25]+1.0000000000000002*vmap_vx[0]*vmap_vy[2]*f[20]+1.0000000000000002*vmap_vy[0]*vmap_vx[2]*f[17]+vmap_vx[1]*vmap_vy[1]*f[15]+vmap_vx[0]*vmap_vy[1]*f[8]+vmap_vy[0]*vmap_vx[1]*f[6]+vmap_vx[0]*vmap_vy[0]*f[1])*volFact; 
  out[6] += (vmap_vx[2]*vmap_vy[2]*f[34]+vmap_vx[1]*vmap_vy[2]*f[29]+vmap_vy[1]*vmap_vx[2]*f[26]+1.0000000000000002*vmap_vx[0]*vmap_vy[2]*f[21]+1.0000000000000002*vmap_vy[0]*vmap_vx[2]*f[18]+vmap_vx[1]*vmap_vy[1]*f[16]+vmap_vx[0]*vmap_vy[1]*f[9]+vmap_vy[0]*vmap_vx[1]*f[7]+vmap_vx[0]*vmap_vy[0]*f[2])*volFact; 
  out[7] += (vmap_vx[2]*vmap_vy[2]*f[35]+1.0000000000000002*vmap_vx[1]*vmap_vy[2]*f[32]+1.0000000000000002*vmap_vy[1]*vmap_vx[2]*f[31]+vmap_vx[0]*vmap_vy[2]*f[27]+vmap_vy[0]*vmap_vx[2]*f[24]+vmap_vx[1]*vmap_vy[1]*f[23]+vmap_vx[0]*vmap_vy[1]*f[14]+vmap_vy[0]*vmap_vx[1]*f[13]+vmap_vx[0]*vmap_vy[0]*f[5])*volFact; 
  out[8] += (0.5962847939999438*f[12]*vmap_vy3_sq+f[0]*vmap_vy3_sq+0.6388765649999399*f[12]*vmap_vy2_sq+f[0]*vmap_vy2_sq+0.8944271909999159*f[12]*vmap_vy1_sq+f[0]*vmap_vy1_sq+f[0]*vmap_vy0_sq+1.7566201313073593*vmap_vy[1]*vmap_vy[3]*f[12]+2.0*vmap_vy[0]*vmap_vy[2]*f[12]+1.7566201313073593*vmap_vy[2]*vmap_vy[3]*f[4]+1.7888543819998317*vmap_vy[1]*vmap_vy[2]*f[4]+2.0*vmap_vy[0]*vmap_vy[1]*f[4])*volFact; 
  out[9] += (0.5962847939999442*f[20]*vmap_vy3_sq+f[1]*vmap_vy3_sq+0.63887656499994*f[20]*vmap_vy2_sq+f[1]*vmap_vy2_sq+0.8944271909999161*f[20]*vmap_vy1_sq+f[1]*vmap_vy1_sq+f[1]*vmap_vy0_sq+1.7566201313073595*vmap_vy[1]*vmap_vy[3]*f[20]+2.0000000000000004*vmap_vy[0]*vmap_vy[2]*f[20]+1.7566201313073593*vmap_vy[2]*vmap_vy[3]*f[8]+1.7888543819998317*vmap_vy[1]*vmap_vy[2]*f[8]+2.0*vmap_vy[0]*vmap_vy[1]*f[8])*volFact; 
  out[10] += (0.5962847939999442*f[21]*vmap_vy3_sq+f[2]*vmap_vy3_sq+0.63887656499994*f[21]*vmap_vy2_sq+f[2]*vmap_vy2_sq+0.8944271909999161*f[21]*vmap_vy1_sq+f[2]*vmap_vy1_sq+f[2]*vmap_vy0_sq+1.7566201313073595*vmap_vy[1]*vmap_vy[3]*f[21]+2.0000000000000004*vmap_vy[0]*vmap_vy[2]*f[21]+1.7566201313073593*vmap_vy[2]*vmap_vy[3]*f[9]+1.7888543819998317*vmap_vy[1]*vmap_vy[2]*f[9]+2.0*vmap_vy[0]*vmap_vy[1]*f[9])*volFact; 
  out[11] += (0.5962847939999438*f[27]*vmap_vy3_sq+f[5]*vmap_vy3_sq+0.6388765649999399*f[27]*vmap_vy2_sq+f[5]*vmap_vy2_sq+0.8944271909999159*f[27]*vmap_vy1_sq+f[5]*vmap_vy1_sq+f[5]*vmap_vy0_sq+1.7566201313073593*vmap_vy[1]*vmap_vy[3]*f[27]+2.0*vmap_vy[0]*vmap_vy[2]*f[27]+1.7566201313073593*vmap_vy[2]*vmap_vy[3]*f[14]+1.7888543819998317*vmap_vy[1]*vmap_vy[2]*f[14]+2.0*vmap_vy[0]*vmap_vy[1]*f[14])*volFact; 
} 
GKYL_CU_DH void mom_vlasov_M3ijk_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
  const double *vmap, const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[2]*dxv[3]/4; 
  const double *vmap_vx = &vmap[0]; 
  const double *vmap_vy = &vmap[4]; 
  const double vmap_vx0_sq = vmap_vx[0]*vmap_vx[0]; 
  const double vmap_vx0_cu = vmap_vx[0]*vmap_vx[0]*vmap_vx[0]; 
  const double vmap_vx1_sq = vmap_vx[1]*vmap_vx[1]; 
  const double vmap_vx1_cu = vmap_vx[1]*vmap_vx[1]*vmap_vx[1]; 
  const double vmap_vx2_sq = vmap_vx[2]*vmap_vx[2]; 
  const double vmap_vx2_cu = vmap_vx[2]*vmap_vx[2]*vmap_vx[2]; 
  const double vmap_vx3_sq = vmap_vx[3]*vmap_vx[3]; 
  const double vmap_vx3_cu = vmap_vx[3]*vmap_vx[3]*vmap_vx[3]; 
  const double vmap_vy0_sq = vmap_vy[0]*vmap_vy[0]; 
  const double vmap_vy0_cu = vmap_vy[0]*vmap_vy[0]*vmap_vy[0]; 
  const double vmap_vy1_sq = vmap_vy[1]*vmap_vy[1]; 
  const double vmap_vy1_cu = vmap_vy[1]*vmap_vy[1]*vmap_vy[1]; 
  const double vmap_vy2_sq = vmap_vy[2]*vmap_vy[2]; 
  const double vmap_vy2_cu = vmap_vy[2]*vmap_vy[2]*vmap_vy[2]; 
  const double vmap_vy3_sq = vmap_vy[3]*vmap_vy[3]; 
  const double vmap_vy3_cu = vmap_vy[3]*vmap_vy[3]*vmap_vy[3]; 
  out[0] += (3.9212285138526726*vmap_vx[2]*f[11]*vmap_vx3_sq+1.264911064067352*vmap_vx[0]*f[11]*vmap_vx3_sq+3.252691193458118*vmap_vx[1]*f[3]*vmap_vx3_sq+1.264911064067352*f[0]*vmap_vx[2]*vmap_vx3_sq+2.1213203435596424*f[0]*vmap_vx[0]*vmap_vx3_sq+0.7069898943717666*f[3]*vmap_vx3_cu+1.355261854357877*vmap_vx[0]*f[11]*vmap_vx2_sq+2.777460299317654*f[3]*vmap_vx[3]*vmap_vx2_sq+3.3335033970222954*vmap_vx[1]*f[3]*vmap_vx2_sq+2.1213203435596424*f[0]*vmap_vx[0]*vmap_vx2_sq+1.515228816828316*f[11]*vmap_vx2_cu+0.45175395145262565*f[0]*vmap_vx2_cu+3.3335033970222954*vmap_vx[2]*f[11]*vmap_vx1_sq+1.8973665961010278*vmap_vx[0]*f[11]*vmap_vx1_sq+1.6664761795905922*f[3]*vmap_vx[3]*vmap_vx1_sq+1.8973665961010278*f[0]*vmap_vx[2]*vmap_vx1_sq+2.1213203435596424*f[0]*vmap_vx[0]*vmap_vx1_sq+1.2727922061357855*f[3]*vmap_vx1_cu+2.1213203435596424*vmap_vx[2]*f[11]*vmap_vx0_sq+2.1213203435596424*vmap_vx[1]*f[3]*vmap_vx0_sq+0.7071067811865475*f[0]*vmap_vx0_cu+5.5549205986353085*vmap_vx[1]*vmap_vx[2]*vmap_vx[3]*f[11]+3.7263540204487113*vmap_vx[0]*vmap_vx[1]*vmap_vx[3]*f[11]+3.7263540204487113*vmap_vx[0]*vmap_vx[2]*f[3]*vmap_vx[3]+3.7263540204487113*f[0]*vmap_vx[1]*vmap_vx[2]*vmap_vx[3]+3.7947331922020555*vmap_vx[0]*vmap_vx[1]*vmap_vx[2]*f[3])*volFact; 
  out[1] += (3.921228513852674*vmap_vx[2]*f[17]*vmap_vx3_sq+1.264911064067352*vmap_vx[0]*f[17]*vmap_vx3_sq+3.252691193458118*vmap_vx[1]*f[6]*vmap_vx3_sq+1.264911064067352*f[1]*vmap_vx[2]*vmap_vx3_sq+2.1213203435596424*vmap_vx[0]*f[1]*vmap_vx3_sq+0.7069898943717666*f[6]*vmap_vx3_cu+1.355261854357877*vmap_vx[0]*f[17]*vmap_vx2_sq+2.777460299317654*vmap_vx[3]*f[6]*vmap_vx2_sq+3.3335033970222954*vmap_vx[1]*f[6]*vmap_vx2_sq+2.1213203435596424*vmap_vx[0]*f[1]*vmap_vx2_sq+1.515228816828316*f[17]*vmap_vx2_cu+0.45175395145262565*f[1]*vmap_vx2_cu+3.3335033970222954*vmap_vx[2]*f[17]*vmap_vx1_sq+1.897366596101028*vmap_vx[0]*f[17]*vmap_vx1_sq+1.6664761795905922*vmap_vx[3]*f[6]*vmap_vx1_sq+1.8973665961010278*f[1]*vmap_vx[2]*vmap_vx1_sq+2.1213203435596424*vmap_vx[0]*f[1]*vmap_vx1_sq+1.2727922061357855*f[6]*vmap_vx1_cu+2.1213203435596424*vmap_vx[2]*f[17]*vmap_vx0_sq+2.1213203435596424*vmap_vx[1]*f[6]*vmap_vx0_sq+0.7071067811865475*f[1]*vmap_vx0_cu+5.554920598635309*vmap_vx[1]*vmap_vx[2]*vmap_vx[3]*f[17]+3.726354020448713*vmap_vx[0]*vmap_vx[1]*vmap_vx[3]*f[17]+3.7263540204487113*vmap_vx[0]*vmap_vx[2]*vmap_vx[3]*f[6]+3.7947331922020555*vmap_vx[0]*vmap_vx[1]*vmap_vx[2]*f[6]+3.7263540204487113*f[1]*vmap_vx[1]*vmap_vx[2]*vmap_vx[3])*volFact; 
  out[2] += (3.921228513852674*vmap_vx[2]*f[18]*vmap_vx3_sq+1.264911064067352*vmap_vx[0]*f[18]*vmap_vx3_sq+3.252691193458118*vmap_vx[1]*f[7]*vmap_vx3_sq+1.264911064067352*f[2]*vmap_vx[2]*vmap_vx3_sq+2.1213203435596424*vmap_vx[0]*f[2]*vmap_vx3_sq+0.7069898943717666*f[7]*vmap_vx3_cu+1.355261854357877*vmap_vx[0]*f[18]*vmap_vx2_sq+2.777460299317654*vmap_vx[3]*f[7]*vmap_vx2_sq+3.3335033970222954*vmap_vx[1]*f[7]*vmap_vx2_sq+2.1213203435596424*vmap_vx[0]*f[2]*vmap_vx2_sq+1.515228816828316*f[18]*vmap_vx2_cu+0.45175395145262565*f[2]*vmap_vx2_cu+3.3335033970222954*vmap_vx[2]*f[18]*vmap_vx1_sq+1.897366596101028*vmap_vx[0]*f[18]*vmap_vx1_sq+1.6664761795905922*vmap_vx[3]*f[7]*vmap_vx1_sq+1.8973665961010278*f[2]*vmap_vx[2]*vmap_vx1_sq+2.1213203435596424*vmap_vx[0]*f[2]*vmap_vx1_sq+1.2727922061357855*f[7]*vmap_vx1_cu+2.1213203435596424*vmap_vx[2]*f[18]*vmap_vx0_sq+2.1213203435596424*vmap_vx[1]*f[7]*vmap_vx0_sq+0.7071067811865475*f[2]*vmap_vx0_cu+5.554920598635309*vmap_vx[1]*vmap_vx[2]*vmap_vx[3]*f[18]+3.726354020448713*vmap_vx[0]*vmap_vx[1]*vmap_vx[3]*f[18]+3.7263540204487113*vmap_vx[0]*vmap_vx[2]*vmap_vx[3]*f[7]+3.7947331922020555*vmap_vx[0]*vmap_vx[1]*vmap_vx[2]*f[7]+3.7263540204487113*vmap_vx[1]*f[2]*vmap_vx[2]*vmap_vx[3])*volFact; 
  out[3] += (3.9212285138526726*vmap_vx[2]*f[24]*vmap_vx3_sq+1.264911064067352*vmap_vx[0]*f[24]*vmap_vx3_sq+3.252691193458118*vmap_vx[1]*f[13]*vmap_vx3_sq+1.264911064067352*vmap_vx[2]*f[5]*vmap_vx3_sq+2.1213203435596424*vmap_vx[0]*f[5]*vmap_vx3_sq+0.7069898943717666*f[13]*vmap_vx3_cu+1.355261854357877*vmap_vx[0]*f[24]*vmap_vx2_sq+2.777460299317654*vmap_vx[3]*f[13]*vmap_vx2_sq+3.3335033970222954*vmap_vx[1]*f[13]*vmap_vx2_sq+2.1213203435596424*vmap_vx[0]*f[5]*vmap_vx2_sq+1.515228816828316*f[24]*vmap_vx2_cu+0.45175395145262565*f[5]*vmap_vx2_cu+3.3335033970222954*vmap_vx[2]*f[24]*vmap_vx1_sq+1.8973665961010278*vmap_vx[0]*f[24]*vmap_vx1_sq+1.6664761795905922*vmap_vx[3]*f[13]*vmap_vx1_sq+1.8973665961010278*vmap_vx[2]*f[5]*vmap_vx1_sq+2.1213203435596424*vmap_vx[0]*f[5]*vmap_vx1_sq+1.2727922061357855*f[13]*vmap_vx1_cu+2.1213203435596424*vmap_vx[2]*f[24]*vmap_vx0_sq+2.1213203435596424*vmap_vx[1]*f[13]*vmap_vx0_sq+0.7071067811865475*f[5]*vmap_vx0_cu+5.5549205986353085*vmap_vx[1]*vmap_vx[2]*vmap_vx[3]*f[24]+3.7263540204487113*vmap_vx[0]*vmap_vx[1]*vmap_vx[3]*f[24]+3.7263540204487113*vmap_vx[0]*vmap_vx[2]*vmap_vx[3]*f[13]+3.7947331922020555*vmap_vx[0]*vmap_vx[1]*vmap_vx[2]*f[13]+3.7263540204487113*vmap_vx[1]*vmap_vx[2]*vmap_vx[3]*f[5])*volFact; 
  out[4] += (0.421637021355784*vmap_vy[2]*f[30]*vmap_vx3_sq+0.4216370213557841*vmap_vy[1]*f[19]*vmap_vx3_sq+0.7071067811865475*vmap_vy[2]*f[12]*vmap_vx3_sq+0.421637021355784*vmap_vy[0]*f[11]*vmap_vx3_sq+0.7071067811865475*vmap_vy[1]*f[4]*vmap_vx3_sq+0.7071067811865475*f[0]*vmap_vy[0]*vmap_vx3_sq+0.45175395145262565*vmap_vy[2]*f[30]*vmap_vx2_sq+0.4517539514526257*vmap_vy[1]*f[19]*vmap_vx2_sq+0.7071067811865475*vmap_vy[2]*f[12]*vmap_vx2_sq+0.45175395145262565*vmap_vy[0]*f[11]*vmap_vx2_sq+0.7071067811865475*vmap_vy[1]*f[4]*vmap_vx2_sq+0.7071067811865475*f[0]*vmap_vy[0]*vmap_vx2_sq+0.6324555320336759*vmap_vy[2]*f[30]*vmap_vx1_sq+0.632455532033676*vmap_vy[1]*f[19]*vmap_vx1_sq+0.7071067811865475*vmap_vy[2]*f[12]*vmap_vx1_sq+0.6324555320336759*vmap_vy[0]*f[11]*vmap_vx1_sq+0.7071067811865475*vmap_vy[1]*f[4]*vmap_vx1_sq+0.7071067811865475*f[0]*vmap_vy[0]*vmap_vx1_sq+0.7071067811865475*vmap_vy[2]*f[12]*vmap_vx0_sq+0.7071067811865475*vmap_vy[1]*f[4]*vmap_vx0_sq+0.7071067811865475*f[0]*vmap_vy[0]*vmap_vx0_sq+1.2421180068162374*vmap_vx[1]*vmap_vy[2]*vmap_vx[3]*f[30]+1.4142135623730951*vmap_vx[0]*vmap_vx[2]*vmap_vy[2]*f[30]+1.2421180068162376*vmap_vx[2]*vmap_vy[2]*vmap_vx[3]*f[22]+1.264911064067352*vmap_vx[1]*vmap_vx[2]*vmap_vy[2]*f[22]+1.4142135623730951*vmap_vx[0]*vmap_vx[1]*vmap_vy[2]*f[22]+1.2421180068162376*vmap_vx[1]*vmap_vy[1]*vmap_vx[3]*f[19]+1.4142135623730951*vmap_vx[0]*vmap_vy[1]*vmap_vx[2]*f[19]+1.2421180068162374*vmap_vy[0]*vmap_vx[1]*vmap_vx[3]*f[11]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vx[2]*f[11]+1.2421180068162374*vmap_vy[1]*vmap_vx[2]*vmap_vx[3]*f[10]+1.264911064067352*vmap_vx[1]*vmap_vy[1]*vmap_vx[2]*f[10]+1.4142135623730951*vmap_vx[0]*vmap_vx[1]*vmap_vy[1]*f[10]+1.2421180068162374*vmap_vy[0]*vmap_vx[2]*f[3]*vmap_vx[3]+1.264911064067352*vmap_vy[0]*vmap_vx[1]*vmap_vx[2]*f[3]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vx[1]*f[3])*volFact; 
  out[5] += (0.421637021355784*vmap_vy[2]*f[33]*vmap_vx3_sq+0.421637021355784*vmap_vy[1]*f[25]*vmap_vx3_sq+0.7071067811865475*vmap_vy[2]*f[20]*vmap_vx3_sq+0.4216370213557841*vmap_vy[0]*f[17]*vmap_vx3_sq+0.7071067811865475*vmap_vy[1]*f[8]*vmap_vx3_sq+0.7071067811865475*vmap_vy[0]*f[1]*vmap_vx3_sq+0.45175395145262565*vmap_vy[2]*f[33]*vmap_vx2_sq+0.45175395145262565*vmap_vy[1]*f[25]*vmap_vx2_sq+0.7071067811865475*vmap_vy[2]*f[20]*vmap_vx2_sq+0.4517539514526257*vmap_vy[0]*f[17]*vmap_vx2_sq+0.7071067811865475*vmap_vy[1]*f[8]*vmap_vx2_sq+0.7071067811865475*vmap_vy[0]*f[1]*vmap_vx2_sq+0.6324555320336759*vmap_vy[2]*f[33]*vmap_vx1_sq+0.6324555320336759*vmap_vy[1]*f[25]*vmap_vx1_sq+0.7071067811865475*vmap_vy[2]*f[20]*vmap_vx1_sq+0.632455532033676*vmap_vy[0]*f[17]*vmap_vx1_sq+0.7071067811865475*vmap_vy[1]*f[8]*vmap_vx1_sq+0.7071067811865475*vmap_vy[0]*f[1]*vmap_vx1_sq+0.7071067811865475*vmap_vy[2]*f[20]*vmap_vx0_sq+0.7071067811865475*vmap_vy[1]*f[8]*vmap_vx0_sq+0.7071067811865475*vmap_vy[0]*f[1]*vmap_vx0_sq+1.2421180068162374*vmap_vx[1]*vmap_vy[2]*vmap_vx[3]*f[33]+1.4142135623730951*vmap_vx[0]*vmap_vx[2]*vmap_vy[2]*f[33]+1.2421180068162374*vmap_vx[2]*vmap_vy[2]*vmap_vx[3]*f[28]+1.264911064067352*vmap_vx[1]*vmap_vx[2]*vmap_vy[2]*f[28]+1.4142135623730951*vmap_vx[0]*vmap_vx[1]*vmap_vy[2]*f[28]+1.2421180068162374*vmap_vx[1]*vmap_vy[1]*vmap_vx[3]*f[25]+1.4142135623730951*vmap_vx[0]*vmap_vy[1]*vmap_vx[2]*f[25]+1.2421180068162376*vmap_vy[0]*vmap_vx[1]*vmap_vx[3]*f[17]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vx[2]*f[17]+1.2421180068162374*vmap_vy[1]*vmap_vx[2]*vmap_vx[3]*f[15]+1.264911064067352*vmap_vx[1]*vmap_vy[1]*vmap_vx[2]*f[15]+1.4142135623730951*vmap_vx[0]*vmap_vx[1]*vmap_vy[1]*f[15]+1.2421180068162374*vmap_vy[0]*vmap_vx[2]*vmap_vx[3]*f[6]+1.264911064067352*vmap_vy[0]*vmap_vx[1]*vmap_vx[2]*f[6]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vx[1]*f[6])*volFact; 
  out[6] += (0.421637021355784*vmap_vy[2]*f[34]*vmap_vx3_sq+0.421637021355784*vmap_vy[1]*f[26]*vmap_vx3_sq+0.7071067811865475*vmap_vy[2]*f[21]*vmap_vx3_sq+0.4216370213557841*vmap_vy[0]*f[18]*vmap_vx3_sq+0.7071067811865475*vmap_vy[1]*f[9]*vmap_vx3_sq+0.7071067811865475*vmap_vy[0]*f[2]*vmap_vx3_sq+0.45175395145262565*vmap_vy[2]*f[34]*vmap_vx2_sq+0.45175395145262565*vmap_vy[1]*f[26]*vmap_vx2_sq+0.7071067811865475*vmap_vy[2]*f[21]*vmap_vx2_sq+0.4517539514526257*vmap_vy[0]*f[18]*vmap_vx2_sq+0.7071067811865475*vmap_vy[1]*f[9]*vmap_vx2_sq+0.7071067811865475*vmap_vy[0]*f[2]*vmap_vx2_sq+0.6324555320336759*vmap_vy[2]*f[34]*vmap_vx1_sq+0.6324555320336759*vmap_vy[1]*f[26]*vmap_vx1_sq+0.7071067811865475*vmap_vy[2]*f[21]*vmap_vx1_sq+0.632455532033676*vmap_vy[0]*f[18]*vmap_vx1_sq+0.7071067811865475*vmap_vy[1]*f[9]*vmap_vx1_sq+0.7071067811865475*vmap_vy[0]*f[2]*vmap_vx1_sq+0.7071067811865475*vmap_vy[2]*f[21]*vmap_vx0_sq+0.7071067811865475*vmap_vy[1]*f[9]*vmap_vx0_sq+0.7071067811865475*vmap_vy[0]*f[2]*vmap_vx0_sq+1.2421180068162374*vmap_vx[1]*vmap_vy[2]*vmap_vx[3]*f[34]+1.4142135623730951*vmap_vx[0]*vmap_vx[2]*vmap_vy[2]*f[34]+1.2421180068162374*vmap_vx[2]*vmap_vy[2]*vmap_vx[3]*f[29]+1.264911064067352*vmap_vx[1]*vmap_vx[2]*vmap_vy[2]*f[29]+1.4142135623730951*vmap_vx[0]*vmap_vx[1]*vmap_vy[2]*f[29]+1.2421180068162374*vmap_vx[1]*vmap_vy[1]*vmap_vx[3]*f[26]+1.4142135623730951*vmap_vx[0]*vmap_vy[1]*vmap_vx[2]*f[26]+1.2421180068162376*vmap_vy[0]*vmap_vx[1]*vmap_vx[3]*f[18]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vx[2]*f[18]+1.2421180068162374*vmap_vy[1]*vmap_vx[2]*vmap_vx[3]*f[16]+1.264911064067352*vmap_vx[1]*vmap_vy[1]*vmap_vx[2]*f[16]+1.4142135623730951*vmap_vx[0]*vmap_vx[1]*vmap_vy[1]*f[16]+1.2421180068162374*vmap_vy[0]*vmap_vx[2]*vmap_vx[3]*f[7]+1.264911064067352*vmap_vy[0]*vmap_vx[1]*vmap_vx[2]*f[7]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vx[1]*f[7])*volFact; 
  out[7] += (0.421637021355784*vmap_vy[2]*f[35]*vmap_vx3_sq+0.4216370213557841*vmap_vy[1]*f[31]*vmap_vx3_sq+0.7071067811865475*vmap_vy[2]*f[27]*vmap_vx3_sq+0.421637021355784*vmap_vy[0]*f[24]*vmap_vx3_sq+0.7071067811865475*vmap_vy[1]*f[14]*vmap_vx3_sq+0.7071067811865475*vmap_vy[0]*f[5]*vmap_vx3_sq+0.45175395145262565*vmap_vy[2]*f[35]*vmap_vx2_sq+0.4517539514526257*vmap_vy[1]*f[31]*vmap_vx2_sq+0.7071067811865475*vmap_vy[2]*f[27]*vmap_vx2_sq+0.45175395145262565*vmap_vy[0]*f[24]*vmap_vx2_sq+0.7071067811865475*vmap_vy[1]*f[14]*vmap_vx2_sq+0.7071067811865475*vmap_vy[0]*f[5]*vmap_vx2_sq+0.6324555320336759*vmap_vy[2]*f[35]*vmap_vx1_sq+0.632455532033676*vmap_vy[1]*f[31]*vmap_vx1_sq+0.7071067811865475*vmap_vy[2]*f[27]*vmap_vx1_sq+0.6324555320336759*vmap_vy[0]*f[24]*vmap_vx1_sq+0.7071067811865475*vmap_vy[1]*f[14]*vmap_vx1_sq+0.7071067811865475*vmap_vy[0]*f[5]*vmap_vx1_sq+0.7071067811865475*vmap_vy[2]*f[27]*vmap_vx0_sq+0.7071067811865475*vmap_vy[1]*f[14]*vmap_vx0_sq+0.7071067811865475*vmap_vy[0]*f[5]*vmap_vx0_sq+1.2421180068162374*vmap_vx[1]*vmap_vy[2]*vmap_vx[3]*f[35]+1.4142135623730951*vmap_vx[0]*vmap_vx[2]*vmap_vy[2]*f[35]+1.2421180068162376*vmap_vx[2]*vmap_vy[2]*vmap_vx[3]*f[32]+1.264911064067352*vmap_vx[1]*vmap_vx[2]*vmap_vy[2]*f[32]+1.4142135623730951*vmap_vx[0]*vmap_vx[1]*vmap_vy[2]*f[32]+1.2421180068162376*vmap_vx[1]*vmap_vy[1]*vmap_vx[3]*f[31]+1.4142135623730951*vmap_vx[0]*vmap_vy[1]*vmap_vx[2]*f[31]+1.2421180068162374*vmap_vy[0]*vmap_vx[1]*vmap_vx[3]*f[24]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vx[2]*f[24]+1.2421180068162374*vmap_vy[1]*vmap_vx[2]*vmap_vx[3]*f[23]+1.264911064067352*vmap_vx[1]*vmap_vy[1]*vmap_vx[2]*f[23]+1.4142135623730951*vmap_vx[0]*vmap_vx[1]*vmap_vy[1]*f[23]+1.2421180068162374*vmap_vy[0]*vmap_vx[2]*vmap_vx[3]*f[13]+1.264911064067352*vmap_vy[0]*vmap_vx[1]*vmap_vx[2]*f[13]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vx[1]*f[13])*volFact; 
  out[8] += (0.421637021355784*vmap_vx[2]*f[30]*vmap_vy3_sq+0.4216370213557841*vmap_vx[1]*f[22]*vmap_vy3_sq+0.421637021355784*vmap_vx[0]*f[12]*vmap_vy3_sq+0.7071067811865475*vmap_vx[2]*f[11]*vmap_vy3_sq+0.7071067811865475*vmap_vx[1]*f[3]*vmap_vy3_sq+0.7071067811865475*f[0]*vmap_vx[0]*vmap_vy3_sq+0.45175395145262565*vmap_vx[2]*f[30]*vmap_vy2_sq+0.4517539514526257*vmap_vx[1]*f[22]*vmap_vy2_sq+0.45175395145262565*vmap_vx[0]*f[12]*vmap_vy2_sq+0.7071067811865475*vmap_vx[2]*f[11]*vmap_vy2_sq+0.7071067811865475*vmap_vx[1]*f[3]*vmap_vy2_sq+0.7071067811865475*f[0]*vmap_vx[0]*vmap_vy2_sq+0.6324555320336759*vmap_vx[2]*f[30]*vmap_vy1_sq+0.632455532033676*vmap_vx[1]*f[22]*vmap_vy1_sq+0.6324555320336759*vmap_vx[0]*f[12]*vmap_vy1_sq+0.7071067811865475*vmap_vx[2]*f[11]*vmap_vy1_sq+0.7071067811865475*vmap_vx[1]*f[3]*vmap_vy1_sq+0.7071067811865475*f[0]*vmap_vx[0]*vmap_vy1_sq+0.7071067811865475*vmap_vx[2]*f[11]*vmap_vy0_sq+0.7071067811865475*vmap_vx[1]*f[3]*vmap_vy0_sq+0.7071067811865475*f[0]*vmap_vx[0]*vmap_vy0_sq+1.2421180068162374*vmap_vy[1]*vmap_vx[2]*vmap_vy[3]*f[30]+1.4142135623730951*vmap_vy[0]*vmap_vx[2]*vmap_vy[2]*f[30]+1.2421180068162376*vmap_vx[1]*vmap_vy[1]*vmap_vy[3]*f[22]+1.4142135623730951*vmap_vy[0]*vmap_vx[1]*vmap_vy[2]*f[22]+1.2421180068162376*vmap_vx[2]*vmap_vy[2]*vmap_vy[3]*f[19]+1.264911064067352*vmap_vy[1]*vmap_vx[2]*vmap_vy[2]*f[19]+1.4142135623730951*vmap_vy[0]*vmap_vy[1]*vmap_vx[2]*f[19]+1.2421180068162374*vmap_vx[0]*vmap_vy[1]*vmap_vy[3]*f[12]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vy[2]*f[12]+1.2421180068162374*vmap_vx[1]*vmap_vy[2]*vmap_vy[3]*f[10]+1.264911064067352*vmap_vx[1]*vmap_vy[1]*vmap_vy[2]*f[10]+1.4142135623730951*vmap_vy[0]*vmap_vx[1]*vmap_vy[1]*f[10]+1.2421180068162374*vmap_vx[0]*vmap_vy[2]*vmap_vy[3]*f[4]+1.264911064067352*vmap_vx[0]*vmap_vy[1]*vmap_vy[2]*f[4]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vy[1]*f[4])*volFact; 
  out[9] += (0.421637021355784*vmap_vx[2]*f[33]*vmap_vy3_sq+0.421637021355784*vmap_vx[1]*f[28]*vmap_vy3_sq+0.4216370213557841*vmap_vx[0]*f[20]*vmap_vy3_sq+0.7071067811865475*vmap_vx[2]*f[17]*vmap_vy3_sq+0.7071067811865475*vmap_vx[1]*f[6]*vmap_vy3_sq+0.7071067811865475*vmap_vx[0]*f[1]*vmap_vy3_sq+0.45175395145262565*vmap_vx[2]*f[33]*vmap_vy2_sq+0.45175395145262565*vmap_vx[1]*f[28]*vmap_vy2_sq+0.4517539514526257*vmap_vx[0]*f[20]*vmap_vy2_sq+0.7071067811865475*vmap_vx[2]*f[17]*vmap_vy2_sq+0.7071067811865475*vmap_vx[1]*f[6]*vmap_vy2_sq+0.7071067811865475*vmap_vx[0]*f[1]*vmap_vy2_sq+0.6324555320336759*vmap_vx[2]*f[33]*vmap_vy1_sq+0.6324555320336759*vmap_vx[1]*f[28]*vmap_vy1_sq+0.632455532033676*vmap_vx[0]*f[20]*vmap_vy1_sq+0.7071067811865475*vmap_vx[2]*f[17]*vmap_vy1_sq+0.7071067811865475*vmap_vx[1]*f[6]*vmap_vy1_sq+0.7071067811865475*vmap_vx[0]*f[1]*vmap_vy1_sq+0.7071067811865475*vmap_vx[2]*f[17]*vmap_vy0_sq+0.7071067811865475*vmap_vx[1]*f[6]*vmap_vy0_sq+0.7071067811865475*vmap_vx[0]*f[1]*vmap_vy0_sq+1.2421180068162374*vmap_vy[1]*vmap_vx[2]*vmap_vy[3]*f[33]+1.4142135623730951*vmap_vy[0]*vmap_vx[2]*vmap_vy[2]*f[33]+1.2421180068162374*vmap_vx[1]*vmap_vy[1]*vmap_vy[3]*f[28]+1.4142135623730951*vmap_vy[0]*vmap_vx[1]*vmap_vy[2]*f[28]+1.2421180068162374*vmap_vx[2]*vmap_vy[2]*vmap_vy[3]*f[25]+1.264911064067352*vmap_vy[1]*vmap_vx[2]*vmap_vy[2]*f[25]+1.4142135623730951*vmap_vy[0]*vmap_vy[1]*vmap_vx[2]*f[25]+1.2421180068162376*vmap_vx[0]*vmap_vy[1]*vmap_vy[3]*f[20]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vy[2]*f[20]+1.2421180068162374*vmap_vx[1]*vmap_vy[2]*vmap_vy[3]*f[15]+1.264911064067352*vmap_vx[1]*vmap_vy[1]*vmap_vy[2]*f[15]+1.4142135623730951*vmap_vy[0]*vmap_vx[1]*vmap_vy[1]*f[15]+1.2421180068162374*vmap_vx[0]*vmap_vy[2]*vmap_vy[3]*f[8]+1.264911064067352*vmap_vx[0]*vmap_vy[1]*vmap_vy[2]*f[8]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vy[1]*f[8])*volFact; 
  out[10] += (0.421637021355784*vmap_vx[2]*f[34]*vmap_vy3_sq+0.421637021355784*vmap_vx[1]*f[29]*vmap_vy3_sq+0.4216370213557841*vmap_vx[0]*f[21]*vmap_vy3_sq+0.7071067811865475*vmap_vx[2]*f[18]*vmap_vy3_sq+0.7071067811865475*vmap_vx[1]*f[7]*vmap_vy3_sq+0.7071067811865475*vmap_vx[0]*f[2]*vmap_vy3_sq+0.45175395145262565*vmap_vx[2]*f[34]*vmap_vy2_sq+0.45175395145262565*vmap_vx[1]*f[29]*vmap_vy2_sq+0.4517539514526257*vmap_vx[0]*f[21]*vmap_vy2_sq+0.7071067811865475*vmap_vx[2]*f[18]*vmap_vy2_sq+0.7071067811865475*vmap_vx[1]*f[7]*vmap_vy2_sq+0.7071067811865475*vmap_vx[0]*f[2]*vmap_vy2_sq+0.6324555320336759*vmap_vx[2]*f[34]*vmap_vy1_sq+0.6324555320336759*vmap_vx[1]*f[29]*vmap_vy1_sq+0.632455532033676*vmap_vx[0]*f[21]*vmap_vy1_sq+0.7071067811865475*vmap_vx[2]*f[18]*vmap_vy1_sq+0.7071067811865475*vmap_vx[1]*f[7]*vmap_vy1_sq+0.7071067811865475*vmap_vx[0]*f[2]*vmap_vy1_sq+0.7071067811865475*vmap_vx[2]*f[18]*vmap_vy0_sq+0.7071067811865475*vmap_vx[1]*f[7]*vmap_vy0_sq+0.7071067811865475*vmap_vx[0]*f[2]*vmap_vy0_sq+1.2421180068162374*vmap_vy[1]*vmap_vx[2]*vmap_vy[3]*f[34]+1.4142135623730951*vmap_vy[0]*vmap_vx[2]*vmap_vy[2]*f[34]+1.2421180068162374*vmap_vx[1]*vmap_vy[1]*vmap_vy[3]*f[29]+1.4142135623730951*vmap_vy[0]*vmap_vx[1]*vmap_vy[2]*f[29]+1.2421180068162374*vmap_vx[2]*vmap_vy[2]*vmap_vy[3]*f[26]+1.264911064067352*vmap_vy[1]*vmap_vx[2]*vmap_vy[2]*f[26]+1.4142135623730951*vmap_vy[0]*vmap_vy[1]*vmap_vx[2]*f[26]+1.2421180068162376*vmap_vx[0]*vmap_vy[1]*vmap_vy[3]*f[21]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vy[2]*f[21]+1.2421180068162374*vmap_vx[1]*vmap_vy[2]*vmap_vy[3]*f[16]+1.264911064067352*vmap_vx[1]*vmap_vy[1]*vmap_vy[2]*f[16]+1.4142135623730951*vmap_vy[0]*vmap_vx[1]*vmap_vy[1]*f[16]+1.2421180068162374*vmap_vx[0]*vmap_vy[2]*vmap_vy[3]*f[9]+1.264911064067352*vmap_vx[0]*vmap_vy[1]*vmap_vy[2]*f[9]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vy[1]*f[9])*volFact; 
  out[11] += (0.421637021355784*vmap_vx[2]*f[35]*vmap_vy3_sq+0.4216370213557841*vmap_vx[1]*f[32]*vmap_vy3_sq+0.421637021355784*vmap_vx[0]*f[27]*vmap_vy3_sq+0.7071067811865475*vmap_vx[2]*f[24]*vmap_vy3_sq+0.7071067811865475*vmap_vx[1]*f[13]*vmap_vy3_sq+0.7071067811865475*vmap_vx[0]*f[5]*vmap_vy3_sq+0.45175395145262565*vmap_vx[2]*f[35]*vmap_vy2_sq+0.4517539514526257*vmap_vx[1]*f[32]*vmap_vy2_sq+0.45175395145262565*vmap_vx[0]*f[27]*vmap_vy2_sq+0.7071067811865475*vmap_vx[2]*f[24]*vmap_vy2_sq+0.7071067811865475*vmap_vx[1]*f[13]*vmap_vy2_sq+0.7071067811865475*vmap_vx[0]*f[5]*vmap_vy2_sq+0.6324555320336759*vmap_vx[2]*f[35]*vmap_vy1_sq+0.632455532033676*vmap_vx[1]*f[32]*vmap_vy1_sq+0.6324555320336759*vmap_vx[0]*f[27]*vmap_vy1_sq+0.7071067811865475*vmap_vx[2]*f[24]*vmap_vy1_sq+0.7071067811865475*vmap_vx[1]*f[13]*vmap_vy1_sq+0.7071067811865475*vmap_vx[0]*f[5]*vmap_vy1_sq+0.7071067811865475*vmap_vx[2]*f[24]*vmap_vy0_sq+0.7071067811865475*vmap_vx[1]*f[13]*vmap_vy0_sq+0.7071067811865475*vmap_vx[0]*f[5]*vmap_vy0_sq+1.2421180068162374*vmap_vy[1]*vmap_vx[2]*vmap_vy[3]*f[35]+1.4142135623730951*vmap_vy[0]*vmap_vx[2]*vmap_vy[2]*f[35]+1.2421180068162376*vmap_vx[1]*vmap_vy[1]*vmap_vy[3]*f[32]+1.4142135623730951*vmap_vy[0]*vmap_vx[1]*vmap_vy[2]*f[32]+1.2421180068162376*vmap_vx[2]*vmap_vy[2]*vmap_vy[3]*f[31]+1.264911064067352*vmap_vy[1]*vmap_vx[2]*vmap_vy[2]*f[31]+1.4142135623730951*vmap_vy[0]*vmap_vy[1]*vmap_vx[2]*f[31]+1.2421180068162374*vmap_vx[0]*vmap_vy[1]*vmap_vy[3]*f[27]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vy[2]*f[27]+1.2421180068162374*vmap_vx[1]*vmap_vy[2]*vmap_vy[3]*f[23]+1.264911064067352*vmap_vx[1]*vmap_vy[1]*vmap_vy[2]*f[23]+1.4142135623730951*vmap_vy[0]*vmap_vx[1]*vmap_vy[1]*f[23]+1.2421180068162374*vmap_vx[0]*vmap_vy[2]*vmap_vy[3]*f[14]+1.264911064067352*vmap_vx[0]*vmap_vy[1]*vmap_vy[2]*f[14]+1.4142135623730951*vmap_vx[0]*vmap_vy[0]*vmap_vy[1]*f[14])*volFact; 
  out[12] += (3.9212285138526726*vmap_vy[2]*f[12]*vmap_vy3_sq+1.264911064067352*vmap_vy[0]*f[12]*vmap_vy3_sq+3.252691193458118*vmap_vy[1]*f[4]*vmap_vy3_sq+1.264911064067352*f[0]*vmap_vy[2]*vmap_vy3_sq+2.1213203435596424*f[0]*vmap_vy[0]*vmap_vy3_sq+0.7069898943717666*f[4]*vmap_vy3_cu+1.355261854357877*vmap_vy[0]*f[12]*vmap_vy2_sq+2.777460299317654*vmap_vy[3]*f[4]*vmap_vy2_sq+3.3335033970222954*vmap_vy[1]*f[4]*vmap_vy2_sq+2.1213203435596424*f[0]*vmap_vy[0]*vmap_vy2_sq+1.515228816828316*f[12]*vmap_vy2_cu+0.45175395145262565*f[0]*vmap_vy2_cu+3.3335033970222954*vmap_vy[2]*f[12]*vmap_vy1_sq+1.8973665961010278*vmap_vy[0]*f[12]*vmap_vy1_sq+1.6664761795905922*vmap_vy[3]*f[4]*vmap_vy1_sq+1.8973665961010278*f[0]*vmap_vy[2]*vmap_vy1_sq+2.1213203435596424*f[0]*vmap_vy[0]*vmap_vy1_sq+1.2727922061357855*f[4]*vmap_vy1_cu+2.1213203435596424*vmap_vy[2]*f[12]*vmap_vy0_sq+2.1213203435596424*vmap_vy[1]*f[4]*vmap_vy0_sq+0.7071067811865475*f[0]*vmap_vy0_cu+5.5549205986353085*vmap_vy[1]*vmap_vy[2]*vmap_vy[3]*f[12]+3.7263540204487113*vmap_vy[0]*vmap_vy[1]*vmap_vy[3]*f[12]+3.7263540204487113*vmap_vy[0]*vmap_vy[2]*vmap_vy[3]*f[4]+3.7947331922020555*vmap_vy[0]*vmap_vy[1]*vmap_vy[2]*f[4]+3.7263540204487113*f[0]*vmap_vy[1]*vmap_vy[2]*vmap_vy[3])*volFact; 
  out[13] += (3.921228513852674*vmap_vy[2]*f[20]*vmap_vy3_sq+1.264911064067352*vmap_vy[0]*f[20]*vmap_vy3_sq+3.252691193458118*vmap_vy[1]*f[8]*vmap_vy3_sq+1.264911064067352*f[1]*vmap_vy[2]*vmap_vy3_sq+2.1213203435596424*vmap_vy[0]*f[1]*vmap_vy3_sq+0.7069898943717666*f[8]*vmap_vy3_cu+1.355261854357877*vmap_vy[0]*f[20]*vmap_vy2_sq+2.777460299317654*vmap_vy[3]*f[8]*vmap_vy2_sq+3.3335033970222954*vmap_vy[1]*f[8]*vmap_vy2_sq+2.1213203435596424*vmap_vy[0]*f[1]*vmap_vy2_sq+1.515228816828316*f[20]*vmap_vy2_cu+0.45175395145262565*f[1]*vmap_vy2_cu+3.3335033970222954*vmap_vy[2]*f[20]*vmap_vy1_sq+1.897366596101028*vmap_vy[0]*f[20]*vmap_vy1_sq+1.6664761795905922*vmap_vy[3]*f[8]*vmap_vy1_sq+1.8973665961010278*f[1]*vmap_vy[2]*vmap_vy1_sq+2.1213203435596424*vmap_vy[0]*f[1]*vmap_vy1_sq+1.2727922061357855*f[8]*vmap_vy1_cu+2.1213203435596424*vmap_vy[2]*f[20]*vmap_vy0_sq+2.1213203435596424*vmap_vy[1]*f[8]*vmap_vy0_sq+0.7071067811865475*f[1]*vmap_vy0_cu+5.554920598635309*vmap_vy[1]*vmap_vy[2]*vmap_vy[3]*f[20]+3.726354020448713*vmap_vy[0]*vmap_vy[1]*vmap_vy[3]*f[20]+3.7263540204487113*vmap_vy[0]*vmap_vy[2]*vmap_vy[3]*f[8]+3.7947331922020555*vmap_vy[0]*vmap_vy[1]*vmap_vy[2]*f[8]+3.7263540204487113*f[1]*vmap_vy[1]*vmap_vy[2]*vmap_vy[3])*volFact; 
  out[14] += (3.921228513852674*vmap_vy[2]*f[21]*vmap_vy3_sq+1.264911064067352*vmap_vy[0]*f[21]*vmap_vy3_sq+3.252691193458118*vmap_vy[1]*f[9]*vmap_vy3_sq+1.264911064067352*f[2]*vmap_vy[2]*vmap_vy3_sq+2.1213203435596424*vmap_vy[0]*f[2]*vmap_vy3_sq+0.7069898943717666*f[9]*vmap_vy3_cu+1.355261854357877*vmap_vy[0]*f[21]*vmap_vy2_sq+2.777460299317654*vmap_vy[3]*f[9]*vmap_vy2_sq+3.3335033970222954*vmap_vy[1]*f[9]*vmap_vy2_sq+2.1213203435596424*vmap_vy[0]*f[2]*vmap_vy2_sq+1.515228816828316*f[21]*vmap_vy2_cu+0.45175395145262565*f[2]*vmap_vy2_cu+3.3335033970222954*vmap_vy[2]*f[21]*vmap_vy1_sq+1.897366596101028*vmap_vy[0]*f[21]*vmap_vy1_sq+1.6664761795905922*vmap_vy[3]*f[9]*vmap_vy1_sq+1.8973665961010278*f[2]*vmap_vy[2]*vmap_vy1_sq+2.1213203435596424*vmap_vy[0]*f[2]*vmap_vy1_sq+1.2727922061357855*f[9]*vmap_vy1_cu+2.1213203435596424*vmap_vy[2]*f[21]*vmap_vy0_sq+2.1213203435596424*vmap_vy[1]*f[9]*vmap_vy0_sq+0.7071067811865475*f[2]*vmap_vy0_cu+5.554920598635309*vmap_vy[1]*vmap_vy[2]*vmap_vy[3]*f[21]+3.726354020448713*vmap_vy[0]*vmap_vy[1]*vmap_vy[3]*f[21]+3.7263540204487113*vmap_vy[0]*vmap_vy[2]*vmap_vy[3]*f[9]+3.7947331922020555*vmap_vy[0]*vmap_vy[1]*vmap_vy[2]*f[9]+3.7263540204487113*vmap_vy[1]*f[2]*vmap_vy[2]*vmap_vy[3])*volFact; 
  out[15] += (3.9212285138526726*vmap_vy[2]*f[27]*vmap_vy3_sq+1.264911064067352*vmap_vy[0]*f[27]*vmap_vy3_sq+3.252691193458118*vmap_vy[1]*f[14]*vmap_vy3_sq+1.264911064067352*vmap_vy[2]*f[5]*vmap_vy3_sq+2.1213203435596424*vmap_vy[0]*f[5]*vmap_vy3_sq+0.7069898943717666*f[14]*vmap_vy3_cu+1.355261854357877*vmap_vy[0]*f[27]*vmap_vy2_sq+2.777460299317654*vmap_vy[3]*f[14]*vmap_vy2_sq+3.3335033970222954*vmap_vy[1]*f[14]*vmap_vy2_sq+2.1213203435596424*vmap_vy[0]*f[5]*vmap_vy2_sq+1.515228816828316*f[27]*vmap_vy2_cu+0.45175395145262565*f[5]*vmap_vy2_cu+3.3335033970222954*vmap_vy[2]*f[27]*vmap_vy1_sq+1.8973665961010278*vmap_vy[0]*f[27]*vmap_vy1_sq+1.6664761795905922*vmap_vy[3]*f[14]*vmap_vy1_sq+1.8973665961010278*vmap_vy[2]*f[5]*vmap_vy1_sq+2.1213203435596424*vmap_vy[0]*f[5]*vmap_vy1_sq+1.2727922061357855*f[14]*vmap_vy1_cu+2.1213203435596424*vmap_vy[2]*f[27]*vmap_vy0_sq+2.1213203435596424*vmap_vy[1]*f[14]*vmap_vy0_sq+0.7071067811865475*f[5]*vmap_vy0_cu+5.5549205986353085*vmap_vy[1]*vmap_vy[2]*vmap_vy[3]*f[27]+3.7263540204487113*vmap_vy[0]*vmap_vy[1]*vmap_vy[3]*f[27]+3.7263540204487113*vmap_vy[0]*vmap_vy[2]*vmap_vy[3]*f[14]+3.7947331922020555*vmap_vy[0]*vmap_vy[1]*vmap_vy[2]*f[14]+3.7263540204487113*vmap_vy[1]*vmap_vy[2]*vmap_vy[3]*f[5])*volFact; 
} 
GKYL_CU_DH void mom_vlasov_hamil_vel_dense_M1i_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
    const double *jacob_vel, const double *hamil, const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[2]*dxv[3]/4; 
  const double dv10 = 2.0/dxv[2]; 
  const double *jacob_vx = &jacob_vel[0]; 
  double bdiv_vx[9]; 
  bdiv_vx[0] = 0.2777777777777778/jacob_vx[2]+0.4444444444444444/jacob_vx[1]+0.2777777777777778/jacob_vx[0]; 
  bdiv_vx[1] = 0.37267799624996495/jacob_vx[2]-0.37267799624996495/jacob_vx[0]; 
  bdiv_vx[2] = 0.24845199749997662/jacob_vx[2]-0.49690399499995325/jacob_vx[1]+0.24845199749997662/jacob_vx[0]; 
  bdiv_vx[3] = 0.37267799624996495/jacob_vx[2]-0.37267799624996495/jacob_vx[0]; 
  bdiv_vx[4] = 0.5/jacob_vx[2]+0.5/jacob_vx[0]; 
  bdiv_vx[5] = 0.3333333333333333/jacob_vx[2]-0.3333333333333333/jacob_vx[0]; 
  bdiv_vx[6] = 0.24845199749997662/jacob_vx[2]-0.49690399499995325/jacob_vx[1]+0.24845199749997662/jacob_vx[0]; 
  bdiv_vx[7] = 0.3333333333333333/jacob_vx[2]-0.3333333333333333/jacob_vx[0]; 
  bdiv_vx[8] = 0.2222222222222222/jacob_vx[2]+0.5555555555555556/jacob_vx[1]+0.2222222222222222/jacob_vx[0]; 
  const double dv11 = 2.0/dxv[3]; 
  const double *jacob_vy = &jacob_vel[3]; 
  double bdiv_vy[9]; 
  bdiv_vy[0] = 0.2777777777777778/jacob_vy[2]+0.4444444444444444/jacob_vy[1]+0.2777777777777778/jacob_vy[0]; 
  bdiv_vy[1] = 0.37267799624996495/jacob_vy[2]-0.37267799624996495/jacob_vy[0]; 
  bdiv_vy[2] = 0.24845199749997662/jacob_vy[2]-0.49690399499995325/jacob_vy[1]+0.24845199749997662/jacob_vy[0]; 
  bdiv_vy[3] = 0.37267799624996495/jacob_vy[2]-0.37267799624996495/jacob_vy[0]; 
  bdiv_vy[4] = 0.5/jacob_vy[2]+0.5/jacob_vy[0]; 
  bdiv_vy[5] = 0.3333333333333333/jacob_vy[2]-0.3333333333333333/jacob_vy[0]; 
  bdiv_vy[6] = 0.24845199749997662/jacob_vy[2]-0.49690399499995325/jacob_vy[1]+0.24845199749997662/jacob_vy[0]; 
  bdiv_vy[7] = 0.3333333333333333/jacob_vy[2]-0.3333333333333333/jacob_vy[0]; 
  bdiv_vy[8] = 0.2222222222222222/jacob_vy[2]+0.5555555555555556/jacob_vy[1]+0.2222222222222222/jacob_vy[0]; 
  out[0] += 3.872983346207417*bdiv_vx[5]*hamil[8]*f[30]*dv10*volFact+1.7320508075688772*bdiv_vx[2]*hamil[7]*f[30]*dv10*volFact+3.872983346207417*bdiv_vx[4]*hamil[8]*f[22]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[7]*f[22]*dv10*volFact+3.872983346207417*bdiv_vx[5]*hamil[6]*f[19]*dv10*volFact+1.7320508075688772*bdiv_vx[2]*hamil[3]*f[19]*dv10*volFact+3.872983346207417*bdiv_vx[3]*hamil[8]*f[12]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*hamil[7]*f[12]*dv10*volFact+3.872983346207417*hamil[4]*bdiv_vx[5]*f[11]*dv10*volFact+1.7320508075688772*hamil[1]*bdiv_vx[2]*f[11]*dv10*volFact+3.872983346207417*bdiv_vx[4]*hamil[6]*f[10]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[3]*f[10]*dv10*volFact+3.872983346207417*bdiv_vx[3]*f[4]*hamil[6]*dv10*volFact+3.872983346207417*f[3]*bdiv_vx[4]*hamil[4]*dv10*volFact+3.872983346207417*f[0]*bdiv_vx[3]*hamil[4]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*hamil[3]*f[4]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[1]*f[3]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*f[0]*hamil[1]*dv10*volFact; 
  out[4] += 3.872983346207417*bdiv_vy[5]*hamil[8]*f[30]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[6]*f[30]*dv11*volFact+3.872983346207417*bdiv_vy[5]*hamil[7]*f[22]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[3]*f[22]*dv11*volFact+3.872983346207417*bdiv_vy[4]*hamil[8]*f[19]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[6]*f[19]*dv11*volFact+3.872983346207417*bdiv_vy[5]*hamil[5]*f[12]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[2]*f[12]*dv11*volFact+3.872983346207417*bdiv_vy[3]*hamil[8]*f[11]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*hamil[6]*f[11]*dv11*volFact+3.872983346207417*bdiv_vy[4]*hamil[7]*f[10]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[3]*f[10]*dv11*volFact+3.872983346207417*bdiv_vy[3]*f[3]*hamil[7]*dv11*volFact+3.872983346207417*bdiv_vy[4]*f[4]*hamil[5]*dv11*volFact+3.872983346207417*f[0]*bdiv_vy[3]*hamil[5]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[2]*f[4]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*f[3]*hamil[3]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*f[0]*hamil[2]*dv11*volFact; 
  out[1] += 3.872983346207417*bdiv_vx[5]*hamil[8]*f[33]*dv10*volFact+1.7320508075688772*bdiv_vx[2]*hamil[7]*f[33]*dv10*volFact+3.872983346207417*bdiv_vx[4]*hamil[8]*f[28]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[7]*f[28]*dv10*volFact+3.872983346207417*bdiv_vx[5]*hamil[6]*f[25]*dv10*volFact+1.7320508075688772*bdiv_vx[2]*hamil[3]*f[25]*dv10*volFact+3.872983346207417*bdiv_vx[3]*hamil[8]*f[20]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*hamil[7]*f[20]*dv10*volFact+3.872983346207417*hamil[4]*bdiv_vx[5]*f[17]*dv10*volFact+1.7320508075688772*hamil[1]*bdiv_vx[2]*f[17]*dv10*volFact+3.872983346207417*bdiv_vx[4]*hamil[6]*f[15]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[3]*f[15]*dv10*volFact+3.872983346207417*bdiv_vx[3]*hamil[6]*f[8]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*hamil[3]*f[8]*dv10*volFact+3.872983346207417*bdiv_vx[4]*hamil[4]*f[6]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[1]*f[6]*dv10*volFact+3.872983346207417*f[1]*bdiv_vx[3]*hamil[4]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*f[1]*hamil[1]*dv10*volFact; 
  out[5] += 3.872983346207417*bdiv_vy[5]*hamil[8]*f[33]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[6]*f[33]*dv11*volFact+3.872983346207417*bdiv_vy[5]*hamil[7]*f[28]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[3]*f[28]*dv11*volFact+3.872983346207417*bdiv_vy[4]*hamil[8]*f[25]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[6]*f[25]*dv11*volFact+3.872983346207417*bdiv_vy[5]*hamil[5]*f[20]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[2]*f[20]*dv11*volFact+3.872983346207417*bdiv_vy[3]*hamil[8]*f[17]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*hamil[6]*f[17]*dv11*volFact+3.872983346207417*bdiv_vy[4]*hamil[7]*f[15]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[3]*f[15]*dv11*volFact+3.872983346207417*bdiv_vy[4]*hamil[5]*f[8]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[2]*f[8]*dv11*volFact+3.872983346207417*bdiv_vy[3]*f[6]*hamil[7]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*hamil[3]*f[6]*dv11*volFact+3.872983346207417*f[1]*bdiv_vy[3]*hamil[5]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*f[1]*hamil[2]*dv11*volFact; 
  out[2] += 3.872983346207417*bdiv_vx[5]*hamil[8]*f[34]*dv10*volFact+1.7320508075688772*bdiv_vx[2]*hamil[7]*f[34]*dv10*volFact+3.872983346207417*bdiv_vx[4]*hamil[8]*f[29]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[7]*f[29]*dv10*volFact+3.872983346207417*bdiv_vx[5]*hamil[6]*f[26]*dv10*volFact+1.7320508075688772*bdiv_vx[2]*hamil[3]*f[26]*dv10*volFact+3.872983346207417*bdiv_vx[3]*hamil[8]*f[21]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*hamil[7]*f[21]*dv10*volFact+3.872983346207417*hamil[4]*bdiv_vx[5]*f[18]*dv10*volFact+1.7320508075688772*hamil[1]*bdiv_vx[2]*f[18]*dv10*volFact+3.872983346207417*bdiv_vx[4]*hamil[6]*f[16]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[3]*f[16]*dv10*volFact+3.872983346207417*bdiv_vx[3]*hamil[6]*f[9]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*hamil[3]*f[9]*dv10*volFact+3.872983346207417*bdiv_vx[4]*hamil[4]*f[7]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[1]*f[7]*dv10*volFact+3.872983346207417*f[2]*bdiv_vx[3]*hamil[4]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*hamil[1]*f[2]*dv10*volFact; 
  out[6] += 3.872983346207417*bdiv_vy[5]*hamil[8]*f[34]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[6]*f[34]*dv11*volFact+3.872983346207417*bdiv_vy[5]*hamil[7]*f[29]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[3]*f[29]*dv11*volFact+3.872983346207417*bdiv_vy[4]*hamil[8]*f[26]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[6]*f[26]*dv11*volFact+3.872983346207417*bdiv_vy[5]*hamil[5]*f[21]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[2]*f[21]*dv11*volFact+3.872983346207417*bdiv_vy[3]*hamil[8]*f[18]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*hamil[6]*f[18]*dv11*volFact+3.872983346207417*bdiv_vy[4]*hamil[7]*f[16]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[3]*f[16]*dv11*volFact+3.872983346207417*bdiv_vy[4]*hamil[5]*f[9]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[2]*f[9]*dv11*volFact+3.872983346207417*bdiv_vy[3]*f[7]*hamil[7]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*hamil[3]*f[7]*dv11*volFact+3.872983346207417*f[2]*bdiv_vy[3]*hamil[5]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*f[2]*hamil[2]*dv11*volFact; 
  out[3] += 3.872983346207417*bdiv_vx[5]*hamil[8]*f[35]*dv10*volFact+1.7320508075688772*bdiv_vx[2]*hamil[7]*f[35]*dv10*volFact+3.872983346207417*bdiv_vx[4]*hamil[8]*f[32]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[7]*f[32]*dv10*volFact+3.872983346207417*bdiv_vx[5]*hamil[6]*f[31]*dv10*volFact+1.7320508075688772*bdiv_vx[2]*hamil[3]*f[31]*dv10*volFact+3.872983346207417*bdiv_vx[3]*hamil[8]*f[27]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*hamil[7]*f[27]*dv10*volFact+3.872983346207417*hamil[4]*bdiv_vx[5]*f[24]*dv10*volFact+1.7320508075688772*hamil[1]*bdiv_vx[2]*f[24]*dv10*volFact+3.872983346207417*bdiv_vx[4]*hamil[6]*f[23]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[3]*f[23]*dv10*volFact+3.872983346207417*bdiv_vx[3]*hamil[6]*f[14]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*hamil[3]*f[14]*dv10*volFact+3.872983346207417*bdiv_vx[4]*hamil[4]*f[13]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[1]*f[13]*dv10*volFact+3.872983346207417*bdiv_vx[3]*hamil[4]*f[5]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*hamil[1]*f[5]*dv10*volFact; 
  out[7] += 3.872983346207417*bdiv_vy[5]*hamil[8]*f[35]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[6]*f[35]*dv11*volFact+3.872983346207417*bdiv_vy[5]*hamil[7]*f[32]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[3]*f[32]*dv11*volFact+3.872983346207417*bdiv_vy[4]*hamil[8]*f[31]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[6]*f[31]*dv11*volFact+3.872983346207417*bdiv_vy[5]*hamil[5]*f[27]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[2]*f[27]*dv11*volFact+3.872983346207417*bdiv_vy[3]*hamil[8]*f[24]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*hamil[6]*f[24]*dv11*volFact+3.872983346207417*bdiv_vy[4]*hamil[7]*f[23]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[3]*f[23]*dv11*volFact+3.872983346207417*bdiv_vy[4]*hamil[5]*f[14]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[2]*f[14]*dv11*volFact+3.872983346207417*bdiv_vy[3]*hamil[7]*f[13]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*hamil[3]*f[13]*dv11*volFact+3.872983346207417*bdiv_vy[3]*f[5]*hamil[5]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*hamil[2]*f[5]*dv11*volFact; 
} 
GKYL_CU_DH void mom_vlasov_hamil_vel_dense_M2_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
    const double *hamil, const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[2]*dxv[3]/4; 
  out[0] += (hamil[8]*f[30]+hamil[7]*f[22]+hamil[6]*f[19]+hamil[5]*f[12]+hamil[4]*f[11]+hamil[3]*f[10]+hamil[2]*f[4]+hamil[1]*f[3]+f[0]*hamil[0])*volFact; 
  out[1] += (hamil[8]*f[33]+1.0000000000000002*hamil[7]*f[28]+1.0000000000000002*hamil[6]*f[25]+1.0000000000000002*hamil[5]*f[20]+1.0000000000000002*hamil[4]*f[17]+hamil[3]*f[15]+hamil[2]*f[8]+hamil[1]*f[6]+hamil[0]*f[1])*volFact; 
  out[2] += (hamil[8]*f[34]+1.0000000000000002*hamil[7]*f[29]+1.0000000000000002*hamil[6]*f[26]+1.0000000000000002*hamil[5]*f[21]+1.0000000000000002*hamil[4]*f[18]+hamil[3]*f[16]+hamil[2]*f[9]+hamil[1]*f[7]+hamil[0]*f[2])*volFact; 
  out[3] += (hamil[8]*f[35]+hamil[7]*f[32]+hamil[6]*f[31]+hamil[5]*f[27]+hamil[4]*f[24]+hamil[3]*f[23]+hamil[2]*f[14]+hamil[1]*f[13]+hamil[0]*f[5])*volFact; 
} 
GKYL_CU_DH void mom_vlasov_hamil_vel_dense_five_moments_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
    const double *vmap, const double *hamil, const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[2]*dxv[3]/4; 
  const double *vmap_vx = &vmap[0]; 
  const double *vmap_vy = &vmap[4]; 
  out[0] += 2.0*f[0]*volFact; 
  out[4] += 1.4142135623730951*vmap_vx[2]*f[11]*volFact+1.4142135623730951*vmap_vx[1]*f[3]*volFact+1.4142135623730951*f[0]*vmap_vx[0]*volFact; 
  out[8] += 1.4142135623730951*vmap_vy[2]*f[12]*volFact+1.4142135623730951*vmap_vy[1]*f[4]*volFact+1.4142135623730951*f[0]*vmap_vy[0]*volFact; 
  out[12] += hamil[8]*f[30]*volFact+hamil[7]*f[22]*volFact+hamil[6]*f[19]*volFact+hamil[5]*f[12]*volFact+hamil[4]*f[11]*volFact+hamil[3]*f[10]*volFact+hamil[2]*f[4]*volFact+hamil[1]*f[3]*volFact+f[0]*hamil[0]*volFact; 
  out[1] += 2.0*f[1]*volFact; 
  out[5] += 1.4142135623730951*vmap_vx[2]*f[17]*volFact+1.4142135623730951*vmap_vx[1]*f[6]*volFact+1.4142135623730951*vmap_vx[0]*f[1]*volFact; 
  out[9] += 1.4142135623730951*vmap_vy[2]*f[20]*volFact+1.4142135623730951*vmap_vy[1]*f[8]*volFact+1.4142135623730951*vmap_vy[0]*f[1]*volFact; 
  out[13] += hamil[8]*f[33]*volFact+hamil[7]*f[28]*volFact+hamil[6]*f[25]*volFact+hamil[5]*f[20]*volFact+hamil[4]*f[17]*volFact+hamil[3]*f[15]*volFact+hamil[2]*f[8]*volFact+hamil[1]*f[6]*volFact+hamil[0]*f[1]*volFact; 
  out[2] += 2.0*f[2]*volFact; 
  out[6] += 1.4142135623730951*vmap_vx[2]*f[18]*volFact+1.4142135623730951*vmap_vx[1]*f[7]*volFact+1.4142135623730951*vmap_vx[0]*f[2]*volFact; 
  out[10] += 1.4142135623730951*vmap_vy[2]*f[21]*volFact+1.4142135623730951*vmap_vy[1]*f[9]*volFact+1.4142135623730951*vmap_vy[0]*f[2]*volFact; 
  out[14] += hamil[8]*f[34]*volFact+hamil[7]*f[29]*volFact+hamil[6]*f[26]*volFact+hamil[5]*f[21]*volFact+hamil[4]*f[18]*volFact+hamil[3]*f[16]*volFact+hamil[2]*f[9]*volFact+hamil[1]*f[7]*volFact+hamil[0]*f[2]*volFact; 
  out[3] += 2.0*f[5]*volFact; 
  out[7] += 1.4142135623730951*vmap_vx[2]*f[24]*volFact+1.4142135623730951*vmap_vx[1]*f[13]*volFact+1.4142135623730951*vmap_vx[0]*f[5]*volFact; 
  out[11] += 1.4142135623730951*vmap_vy[2]*f[27]*volFact+1.4142135623730951*vmap_vy[1]*f[14]*volFact+1.4142135623730951*vmap_vy[0]*f[5]*volFact; 
  out[15] += hamil[8]*f[35]*volFact+hamil[7]*f[32]*volFact+hamil[6]*f[31]*volFact+hamil[5]*f[27]*volFact+hamil[4]*f[24]*volFact+hamil[3]*f[23]*volFact+hamil[2]*f[14]*volFact+hamil[1]*f[13]*volFact+hamil[0]*f[5]*volFact; 
} 
GKYL_CU_DH void mom_vlasov_hamil_vel_dense_int_five_moments_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
    const double *vmap, const double *hamil, const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[0]*dxv[1]*dxv[2]*dxv[3]*0.0625; 
  const double *vmap_vx = &vmap[0]; 
  const double *vmap_vy = &vmap[4]; 
  out[0] += 4.0*f[0]*volFact; 
  out[1] += 2.8284271247461907*vmap_vx[2]*f[11]*volFact+2.8284271247461907*vmap_vx[1]*f[3]*volFact+2.8284271247461907*f[0]*vmap_vx[0]*volFact; 
  out[2] += 2.8284271247461907*vmap_vy[2]*f[12]*volFact+2.8284271247461907*vmap_vy[1]*f[4]*volFact+2.8284271247461907*f[0]*vmap_vy[0]*volFact; 
  out[3] += 2.0*hamil[8]*f[30]*volFact+2.0*hamil[7]*f[22]*volFact+2.0*hamil[6]*f[19]*volFact+2.0*hamil[5]*f[12]*volFact+2.0*hamil[4]*f[11]*volFact+2.0*hamil[3]*f[10]*volFact+2.0*hamil[2]*f[4]*volFact+2.0*hamil[1]*f[3]*volFact+2.0*f[0]*hamil[0]*volFact; 
} 
GKYL_CU_DH void mom_vlasov_hamil_vel_sparse_M1i_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
    const double *jacob_vel, const double *hamil, const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[2]*dxv[3]/4; 
  const double dv10 = 2.0/dxv[2]; 
  const double *jacob_vx = &jacob_vel[0]; 
  double bdiv_vx[9]; 
  bdiv_vx[0] = 0.2777777777777778/jacob_vx[2]+0.4444444444444444/jacob_vx[1]+0.2777777777777778/jacob_vx[0]; 
  bdiv_vx[1] = 0.37267799624996495/jacob_vx[2]-0.37267799624996495/jacob_vx[0]; 
  bdiv_vx[2] = 0.24845199749997662/jacob_vx[2]-0.49690399499995325/jacob_vx[1]+0.24845199749997662/jacob_vx[0]; 
  bdiv_vx[3] = 0.37267799624996495/jacob_vx[2]-0.37267799624996495/jacob_vx[0]; 
  bdiv_vx[4] = 0.5/jacob_vx[2]+0.5/jacob_vx[0]; 
  bdiv_vx[5] = 0.3333333333333333/jacob_vx[2]-0.3333333333333333/jacob_vx[0]; 
  bdiv_vx[6] = 0.24845199749997662/jacob_vx[2]-0.49690399499995325/jacob_vx[1]+0.24845199749997662/jacob_vx[0]; 
  bdiv_vx[7] = 0.3333333333333333/jacob_vx[2]-0.3333333333333333/jacob_vx[0]; 
  bdiv_vx[8] = 0.2222222222222222/jacob_vx[2]+0.5555555555555556/jacob_vx[1]+0.2222222222222222/jacob_vx[0]; 
  const double dv11 = 2.0/dxv[3]; 
  const double *jacob_vy = &jacob_vel[3]; 
  double bdiv_vy[9]; 
  bdiv_vy[0] = 0.2777777777777778/jacob_vy[2]+0.4444444444444444/jacob_vy[1]+0.2777777777777778/jacob_vy[0]; 
  bdiv_vy[1] = 0.37267799624996495/jacob_vy[2]-0.37267799624996495/jacob_vy[0]; 
  bdiv_vy[2] = 0.24845199749997662/jacob_vy[2]-0.49690399499995325/jacob_vy[1]+0.24845199749997662/jacob_vy[0]; 
  bdiv_vy[3] = 0.37267799624996495/jacob_vy[2]-0.37267799624996495/jacob_vy[0]; 
  bdiv_vy[4] = 0.5/jacob_vy[2]+0.5/jacob_vy[0]; 
  bdiv_vy[5] = 0.3333333333333333/jacob_vy[2]-0.3333333333333333/jacob_vy[0]; 
  bdiv_vy[6] = 0.24845199749997662/jacob_vy[2]-0.49690399499995325/jacob_vy[1]+0.24845199749997662/jacob_vy[0]; 
  bdiv_vy[7] = 0.3333333333333333/jacob_vy[2]-0.3333333333333333/jacob_vy[0]; 
  bdiv_vy[8] = 0.2222222222222222/jacob_vy[2]+0.5555555555555556/jacob_vy[1]+0.2222222222222222/jacob_vy[0]; 
  out[0] += 3.872983346207417*hamil[4]*bdiv_vx[5]*f[11]*dv10*volFact+1.7320508075688772*hamil[1]*bdiv_vx[2]*f[11]*dv10*volFact+3.872983346207417*f[3]*bdiv_vx[4]*hamil[4]*dv10*volFact+3.872983346207417*f[0]*bdiv_vx[3]*hamil[4]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[1]*f[3]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*f[0]*hamil[1]*dv10*volFact; 
  out[4] += 3.872983346207417*bdiv_vy[5]*hamil[5]*f[12]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[2]*f[12]*dv11*volFact+3.872983346207417*bdiv_vy[4]*f[4]*hamil[5]*dv11*volFact+3.872983346207417*f[0]*bdiv_vy[3]*hamil[5]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[2]*f[4]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*f[0]*hamil[2]*dv11*volFact; 
  out[1] += 3.872983346207417*hamil[4]*bdiv_vx[5]*f[17]*dv10*volFact+1.7320508075688772*hamil[1]*bdiv_vx[2]*f[17]*dv10*volFact+3.872983346207417*bdiv_vx[4]*hamil[4]*f[6]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[1]*f[6]*dv10*volFact+3.872983346207417*f[1]*bdiv_vx[3]*hamil[4]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*f[1]*hamil[1]*dv10*volFact; 
  out[5] += 3.872983346207417*bdiv_vy[5]*hamil[5]*f[20]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[2]*f[20]*dv11*volFact+3.872983346207417*bdiv_vy[4]*hamil[5]*f[8]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[2]*f[8]*dv11*volFact+3.872983346207417*f[1]*bdiv_vy[3]*hamil[5]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*f[1]*hamil[2]*dv11*volFact; 
  out[2] += 3.872983346207417*hamil[4]*bdiv_vx[5]*f[18]*dv10*volFact+1.7320508075688772*hamil[1]*bdiv_vx[2]*f[18]*dv10*volFact+3.872983346207417*bdiv_vx[4]*hamil[4]*f[7]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[1]*f[7]*dv10*volFact+3.872983346207417*f[2]*bdiv_vx[3]*hamil[4]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*hamil[1]*f[2]*dv10*volFact; 
  out[6] += 3.872983346207417*bdiv_vy[5]*hamil[5]*f[21]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[2]*f[21]*dv11*volFact+3.872983346207417*bdiv_vy[4]*hamil[5]*f[9]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[2]*f[9]*dv11*volFact+3.872983346207417*f[2]*bdiv_vy[3]*hamil[5]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*f[2]*hamil[2]*dv11*volFact; 
  out[3] += 3.872983346207417*hamil[4]*bdiv_vx[5]*f[24]*dv10*volFact+1.7320508075688772*hamil[1]*bdiv_vx[2]*f[24]*dv10*volFact+3.872983346207417*bdiv_vx[4]*hamil[4]*f[13]*dv10*volFact+1.7320508075688772*bdiv_vx[1]*hamil[1]*f[13]*dv10*volFact+3.872983346207417*bdiv_vx[3]*hamil[4]*f[5]*dv10*volFact+1.7320508075688772*bdiv_vx[0]*hamil[1]*f[5]*dv10*volFact; 
  out[7] += 3.872983346207417*bdiv_vy[5]*hamil[5]*f[27]*dv11*volFact+1.7320508075688772*bdiv_vy[2]*hamil[2]*f[27]*dv11*volFact+3.872983346207417*bdiv_vy[4]*hamil[5]*f[14]*dv11*volFact+1.7320508075688772*bdiv_vy[1]*hamil[2]*f[14]*dv11*volFact+3.872983346207417*bdiv_vy[3]*f[5]*hamil[5]*dv11*volFact+1.7320508075688772*bdiv_vy[0]*hamil[2]*f[5]*dv11*volFact; 
} 
GKYL_CU_DH void mom_vlasov_hamil_vel_sparse_M2_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
    const double *hamil, const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[2]*dxv[3]/4; 
  out[0] += (hamil[5]*f[12]+hamil[4]*f[11]+hamil[2]*f[4]+hamil[1]*f[3]+f[0]*hamil[0])*volFact; 
  out[1] += (1.0000000000000002*hamil[5]*f[20]+1.0000000000000002*hamil[4]*f[17]+hamil[2]*f[8]+hamil[1]*f[6]+hamil[0]*f[1])*volFact; 
  out[2] += (1.0000000000000002*hamil[5]*f[21]+1.0000000000000002*hamil[4]*f[18]+hamil[2]*f[9]+hamil[1]*f[7]+hamil[0]*f[2])*volFact; 
  out[3] += (hamil[5]*f[27]+hamil[4]*f[24]+hamil[2]*f[14]+hamil[1]*f[13]+hamil[0]*f[5])*volFact; 
} 
GKYL_CU_DH void mom_vlasov_hamil_vel_sparse_five_moments_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
    const double *vmap, const double *hamil, const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[2]*dxv[3]/4; 
  const double *vmap_vx = &vmap[0]; 
  const double *vmap_vy = &vmap[4]; 
  out[0] += 2.0*f[0]*volFact; 
  out[4] += 1.4142135623730951*vmap_vx[2]*f[11]*volFact+1.4142135623730951*vmap_vx[1]*f[3]*volFact+1.4142135623730951*f[0]*vmap_vx[0]*volFact; 
  out[8] += 1.4142135623730951*vmap_vy[2]*f[12]*volFact+1.4142135623730951*vmap_vy[1]*f[4]*volFact+1.4142135623730951*f[0]*vmap_vy[0]*volFact; 
  out[12] += hamil[5]*f[12]*volFact+hamil[4]*f[11]*volFact+hamil[2]*f[4]*volFact+hamil[1]*f[3]*volFact+f[0]*hamil[0]*volFact; 
  out[1] += 2.0*f[1]*volFact; 
  out[5] += 1.4142135623730951*vmap_vx[2]*f[17]*volFact+1.4142135623730951*vmap_vx[1]*f[6]*volFact+1.4142135623730951*vmap_vx[0]*f[1]*volFact; 
  out[9] += 1.4142135623730951*vmap_vy[2]*f[20]*volFact+1.4142135623730951*vmap_vy[1]*f[8]*volFact+1.4142135623730951*vmap_vy[0]*f[1]*volFact; 
  out[13] += hamil[5]*f[20]*volFact+hamil[4]*f[17]*volFact+hamil[2]*f[8]*volFact+hamil[1]*f[6]*volFact+hamil[0]*f[1]*volFact; 
  out[2] += 2.0*f[2]*volFact; 
  out[6] += 1.4142135623730951*vmap_vx[2]*f[18]*volFact+1.4142135623730951*vmap_vx[1]*f[7]*volFact+1.4142135623730951*vmap_vx[0]*f[2]*volFact; 
  out[10] += 1.4142135623730951*vmap_vy[2]*f[21]*volFact+1.4142135623730951*vmap_vy[1]*f[9]*volFact+1.4142135623730951*vmap_vy[0]*f[2]*volFact; 
  out[14] += hamil[5]*f[21]*volFact+hamil[4]*f[18]*volFact+hamil[2]*f[9]*volFact+hamil[1]*f[7]*volFact+hamil[0]*f[2]*volFact; 
  out[3] += 2.0*f[5]*volFact; 
  out[7] += 1.4142135623730951*vmap_vx[2]*f[24]*volFact+1.4142135623730951*vmap_vx[1]*f[13]*volFact+1.4142135623730951*vmap_vx[0]*f[5]*volFact; 
  out[11] += 1.4142135623730951*vmap_vy[2]*f[27]*volFact+1.4142135623730951*vmap_vy[1]*f[14]*volFact+1.4142135623730951*vmap_vy[0]*f[5]*volFact; 
  out[15] += hamil[5]*f[27]*volFact+hamil[4]*f[24]*volFact+hamil[2]*f[14]*volFact+hamil[1]*f[13]*volFact+hamil[0]*f[5]*volFact; 
} 
GKYL_CU_DH void mom_vlasov_hamil_vel_sparse_int_five_moments_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
    const double *vmap, const double *hamil, const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[0]*dxv[1]*dxv[2]*dxv[3]*0.0625; 
  const double *vmap_vx = &vmap[0]; 
  const double *vmap_vy = &vmap[4]; 
  out[0] += 4.0*f[0]*volFact; 
  out[1] += 2.8284271247461907*vmap_vx[2]*f[11]*volFact+2.8284271247461907*vmap_vx[1]*f[3]*volFact+2.8284271247461907*f[0]*vmap_vx[0]*volFact; 
  out[2] += 2.8284271247461907*vmap_vy[2]*f[12]*volFact+2.8284271247461907*vmap_vy[1]*f[4]*volFact+2.8284271247461907*f[0]*vmap_vy[0]*volFact; 
  out[3] += 2.0*hamil[5]*f[12]*volFact+2.0*hamil[4]*f[11]*volFact+2.0*hamil[2]*f[4]*volFact+2.0*hamil[1]*f[3]*volFact+2.0*f[0]*hamil[0]*volFact; 
} 
GKYL_CU_DH void mom_vlasov_hamil_phase_M1i_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
    const double *jacob_vel, const double *hamil, const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[2]*dxv[3]/4; 
  const double dv10 = 2.0/dxv[2]; 
  const double *jacob_vx = &jacob_vel[0]; 
  double bdiv_vx[9]; 
  bdiv_vx[0] = 0.2777777777777778/jacob_vx[2]+0.4444444444444444/jacob_vx[1]+0.2777777777777778/jacob_vx[0]; 
  bdiv_vx[1] = 0.37267799624996495/jacob_vx[2]-0.37267799624996495/jacob_vx[0]; 
  bdiv_vx[2] = 0.24845199749997662/jacob_vx[2]-0.49690399499995325/jacob_vx[1]+0.24845199749997662/jacob_vx[0]; 
  bdiv_vx[3] = 0.37267799624996495/jacob_vx[2]-0.37267799624996495/jacob_vx[0]; 
  bdiv_vx[4] = 0.5/jacob_vx[2]+0.5/jacob_vx[0]; 
  bdiv_vx[5] = 0.3333333333333333/jacob_vx[2]-0.3333333333333333/jacob_vx[0]; 
  bdiv_vx[6] = 0.24845199749997662/jacob_vx[2]-0.49690399499995325/jacob_vx[1]+0.24845199749997662/jacob_vx[0]; 
  bdiv_vx[7] = 0.3333333333333333/jacob_vx[2]-0.3333333333333333/jacob_vx[0]; 
  bdiv_vx[8] = 0.2222222222222222/jacob_vx[2]+0.5555555555555556/jacob_vx[1]+0.2222222222222222/jacob_vx[0]; 
  const double dv11 = 2.0/dxv[3]; 
  const double *jacob_vy = &jacob_vel[3]; 
  double bdiv_vy[9]; 
  bdiv_vy[0] = 0.2777777777777778/jacob_vy[2]+0.4444444444444444/jacob_vy[1]+0.2777777777777778/jacob_vy[0]; 
  bdiv_vy[1] = 0.37267799624996495/jacob_vy[2]-0.37267799624996495/jacob_vy[0]; 
  bdiv_vy[2] = 0.24845199749997662/jacob_vy[2]-0.49690399499995325/jacob_vy[1]+0.24845199749997662/jacob_vy[0]; 
  bdiv_vy[3] = 0.37267799624996495/jacob_vy[2]-0.37267799624996495/jacob_vy[0]; 
  bdiv_vy[4] = 0.5/jacob_vy[2]+0.5/jacob_vy[0]; 
  bdiv_vy[5] = 0.3333333333333333/jacob_vy[2]-0.3333333333333333/jacob_vy[0]; 
  bdiv_vy[6] = 0.24845199749997662/jacob_vy[2]-0.49690399499995325/jacob_vy[1]+0.24845199749997662/jacob_vy[0]; 
  bdiv_vy[7] = 0.3333333333333333/jacob_vy[2]-0.3333333333333333/jacob_vy[0]; 
  bdiv_vy[8] = 0.2222222222222222/jacob_vy[2]+0.5555555555555556/jacob_vy[1]+0.2222222222222222/jacob_vy[0]; 
  for (int q = 0; q < 4; ++q) { 
  const double s0 = ((q >> 1) & 1) ? 1.0 : -1.0; 
  const double s1 = ((q >> 0) & 1) ? 1.0 : -1.0; 
  double f_node[9], h_node[9]; 
  f_node[0] = 0.5*f[5]*s0*s1+0.5*f[2]*s1+0.5*f[1]*s0+0.5*f[0]; 
  f_node[1] = 0.5*f[14]*s0*s1+0.5*f[9]*s1+0.5*f[8]*s0+0.5*f[4]; 
  f_node[2] = 0.5*f[27]*s0*s1+0.5*f[21]*s1+0.5*f[20]*s0+0.5*f[12]; 
  f_node[3] = 0.5*f[13]*s0*s1+0.5*f[7]*s1+0.5*f[6]*s0+0.5*f[3]; 
  f_node[4] = 0.5*f[23]*s0*s1+0.5*f[16]*s1+0.5*f[15]*s0+0.5*f[10]; 
  f_node[5] = 0.5*f[32]*s0*s1+0.5*f[29]*s1+0.5*f[28]*s0+0.5*f[22]; 
  f_node[6] = 0.5*f[24]*s0*s1+0.5*f[18]*s1+0.5*f[17]*s0+0.5*f[11]; 
  f_node[7] = 0.5*f[31]*s0*s1+0.5*f[26]*s1+0.5*f[25]*s0+0.5*f[19]; 
  f_node[8] = 0.5*f[35]*s0*s1+0.5*f[34]*s1+0.5*f[33]*s0+0.5*f[30]; 
  h_node[0] = 0.5*hamil[5]*s0*s1+0.5*hamil[2]*s1+0.5*hamil[1]*s0+0.5*hamil[0]; 
  h_node[1] = 0.5*hamil[14]*s0*s1+0.5*hamil[9]*s1+0.5*hamil[8]*s0+0.5*hamil[4]; 
  h_node[2] = 0.5*hamil[27]*s0*s1+0.5*hamil[21]*s1+0.5*hamil[20]*s0+0.5*hamil[12]; 
  h_node[3] = 0.5*hamil[13]*s0*s1+0.5*hamil[7]*s1+0.5*hamil[6]*s0+0.5*hamil[3]; 
  h_node[4] = 0.5*hamil[23]*s0*s1+0.5*hamil[16]*s1+0.5*hamil[15]*s0+0.5*hamil[10]; 
  h_node[5] = 0.5*hamil[32]*s0*s1+0.5*hamil[29]*s1+0.5*hamil[28]*s0+0.5*hamil[22]; 
  h_node[6] = 0.5*hamil[24]*s0*s1+0.5*hamil[18]*s1+0.5*hamil[17]*s0+0.5*hamil[11]; 
  h_node[7] = 0.5*hamil[31]*s0*s1+0.5*hamil[26]*s1+0.5*hamil[25]*s0+0.5*hamil[19]; 
  h_node[8] = 0.5*hamil[35]*s0*s1+0.5*hamil[34]*s1+0.5*hamil[33]*s0+0.5*hamil[30]; 
  const double m1_x = 3.872983346207417*bdiv_vx[5]*f_node[8]*h_node[8]*dv10+3.872983346207417*bdiv_vx[4]*f_node[5]*h_node[8]*dv10+3.872983346207417*f_node[2]*bdiv_vx[3]*h_node[8]*dv10+1.7320508075688772*bdiv_vx[2]*h_node[5]*f_node[8]*dv10+3.872983346207417*bdiv_vx[5]*f_node[7]*h_node[7]*dv10+3.872983346207417*bdiv_vx[4]*f_node[4]*h_node[7]*dv10+3.872983346207417*f_node[1]*bdiv_vx[3]*h_node[7]*dv10+1.7320508075688772*bdiv_vx[2]*h_node[4]*f_node[7]*dv10+3.872983346207417*bdiv_vx[5]*f_node[6]*h_node[6]*dv10+3.872983346207417*f_node[3]*bdiv_vx[4]*h_node[6]*dv10+3.872983346207417*f_node[0]*bdiv_vx[3]*h_node[6]*dv10+1.7320508075688772*bdiv_vx[2]*h_node[3]*f_node[6]*dv10+1.7320508075688772*bdiv_vx[1]*f_node[5]*h_node[5]*dv10+1.7320508075688772*bdiv_vx[0]*f_node[2]*h_node[5]*dv10+1.7320508075688772*bdiv_vx[1]*f_node[4]*h_node[4]*dv10+1.7320508075688772*bdiv_vx[0]*f_node[1]*h_node[4]*dv10+1.7320508075688772*bdiv_vx[1]*f_node[3]*h_node[3]*dv10+1.7320508075688772*bdiv_vx[0]*f_node[0]*h_node[3]*dv10; 
  const double m1_y = 3.872983346207417*bdiv_vy[5]*f_node[8]*h_node[8]*dv11+3.872983346207417*bdiv_vy[4]*f_node[7]*h_node[8]*dv11+3.872983346207417*bdiv_vy[3]*f_node[6]*h_node[8]*dv11+1.7320508075688772*bdiv_vy[2]*h_node[7]*f_node[8]*dv11+1.7320508075688772*bdiv_vy[1]*f_node[7]*h_node[7]*dv11+1.7320508075688772*bdiv_vy[0]*f_node[6]*h_node[7]*dv11+3.872983346207417*bdiv_vy[5]*f_node[5]*h_node[5]*dv11+3.872983346207417*bdiv_vy[4]*f_node[4]*h_node[5]*dv11+3.872983346207417*bdiv_vy[3]*f_node[3]*h_node[5]*dv11+1.7320508075688772*bdiv_vy[2]*h_node[4]*f_node[5]*dv11+3.872983346207417*f_node[2]*h_node[2]*bdiv_vy[5]*dv11+1.7320508075688772*bdiv_vy[1]*f_node[4]*h_node[4]*dv11+1.7320508075688772*bdiv_vy[0]*f_node[3]*h_node[4]*dv11+3.872983346207417*f_node[1]*h_node[2]*bdiv_vy[4]*dv11+3.872983346207417*f_node[0]*h_node[2]*bdiv_vy[3]*dv11+1.7320508075688772*h_node[1]*bdiv_vy[2]*f_node[2]*dv11+1.7320508075688772*bdiv_vy[1]*f_node[1]*h_node[1]*dv11+1.7320508075688772*bdiv_vy[0]*f_node[0]*h_node[1]*dv11; 
  out[0] += 0.5*m1_x*volFact; 
  out[4] += 0.5*m1_y*volFact; 
  out[1] += 0.5*m1_x*s0*volFact; 
  out[5] += 0.5*m1_y*s0*volFact; 
  out[2] += 0.5*m1_x*s1*volFact; 
  out[6] += 0.5*m1_y*s1*volFact; 
  out[3] += 0.5*m1_x*s0*s1*volFact; 
  out[7] += 0.5*m1_y*s0*s1*volFact; 
  } 
} 
GKYL_CU_DH void mom_vlasov_hamil_phase_M2_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
    const double *hamil, const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[2]*dxv[3]/4; 
  out[0] += (0.5*f[35]*hamil[35]+0.5*f[34]*hamil[34]+0.5*f[33]*hamil[33]+0.5*f[32]*hamil[32]+0.5*f[31]*hamil[31]+0.5*f[30]*hamil[30]+0.5*f[29]*hamil[29]+0.5*f[28]*hamil[28]+0.5*f[27]*hamil[27]+0.5*f[26]*hamil[26]+0.5*f[25]*hamil[25]+0.5*f[24]*hamil[24]+0.5*f[23]*hamil[23]+0.5*f[22]*hamil[22]+0.5*f[21]*hamil[21]+0.5*f[20]*hamil[20]+0.5*f[19]*hamil[19]+0.5*f[18]*hamil[18]+0.5*f[17]*hamil[17]+0.5*f[16]*hamil[16]+0.5*f[15]*hamil[15]+0.5*f[14]*hamil[14]+0.5*f[13]*hamil[13]+0.5*f[12]*hamil[12]+0.5*f[11]*hamil[11]+0.5*f[10]*hamil[10]+0.5*f[9]*hamil[9]+0.5*f[8]*hamil[8]+0.5*f[7]*hamil[7]+0.5*f[6]*hamil[6]+0.5*f[5]*hamil[5]+0.5*f[4]*hamil[4]+0.5*f[3]*hamil[3]+0.5*f[2]*hamil[2]+0.5*f[1]*hamil[1]+0.5*f[0]*hamil[0])*volFact; 
  out[1] += (0.5*f[34]*hamil[35]+0.5*hamil[34]*f[35]+0.5*f[30]*hamil[33]+0.5*hamil[30]*f[33]+0.5000000000000001*f[29]*hamil[32]+0.5000000000000001*hamil[29]*f[32]+0.5000000000000001*f[26]*hamil[31]+0.5000000000000001*hamil[26]*f[31]+0.5000000000000001*f[22]*hamil[28]+0.5000000000000001*hamil[22]*f[28]+0.5000000000000001*f[21]*hamil[27]+0.5000000000000001*hamil[21]*f[27]+0.5000000000000001*f[19]*hamil[25]+0.5000000000000001*hamil[19]*f[25]+0.5000000000000001*f[18]*hamil[24]+0.5000000000000001*hamil[18]*f[24]+0.5*f[16]*hamil[23]+0.5*hamil[16]*f[23]+0.5000000000000001*f[12]*hamil[20]+0.5000000000000001*hamil[12]*f[20]+0.5000000000000001*f[11]*hamil[17]+0.5000000000000001*hamil[11]*f[17]+0.5*f[10]*hamil[15]+0.5*hamil[10]*f[15]+0.5*f[9]*hamil[14]+0.5*hamil[9]*f[14]+0.5*f[7]*hamil[13]+0.5*hamil[7]*f[13]+0.5*f[4]*hamil[8]+0.5*hamil[4]*f[8]+0.5*f[3]*hamil[6]+0.5*hamil[3]*f[6]+0.5*f[2]*hamil[5]+0.5*hamil[2]*f[5]+0.5*f[0]*hamil[1]+0.5*hamil[0]*f[1])*volFact; 
  out[2] += (0.5*f[33]*hamil[35]+0.5*hamil[33]*f[35]+0.5*f[30]*hamil[34]+0.5*hamil[30]*f[34]+0.5000000000000001*f[28]*hamil[32]+0.5000000000000001*hamil[28]*f[32]+0.5000000000000001*f[25]*hamil[31]+0.5000000000000001*hamil[25]*f[31]+0.5000000000000001*f[22]*hamil[29]+0.5000000000000001*hamil[22]*f[29]+0.5000000000000001*f[20]*hamil[27]+0.5000000000000001*hamil[20]*f[27]+0.5000000000000001*f[19]*hamil[26]+0.5000000000000001*hamil[19]*f[26]+0.5000000000000001*f[17]*hamil[24]+0.5000000000000001*hamil[17]*f[24]+0.5*f[15]*hamil[23]+0.5*hamil[15]*f[23]+0.5000000000000001*f[12]*hamil[21]+0.5000000000000001*hamil[12]*f[21]+0.5000000000000001*f[11]*hamil[18]+0.5000000000000001*hamil[11]*f[18]+0.5*f[10]*hamil[16]+0.5*hamil[10]*f[16]+0.5*f[8]*hamil[14]+0.5*hamil[8]*f[14]+0.5*f[6]*hamil[13]+0.5*hamil[6]*f[13]+0.5*f[4]*hamil[9]+0.5*hamil[4]*f[9]+0.5*f[3]*hamil[7]+0.5*hamil[3]*f[7]+0.5*f[1]*hamil[5]+0.5*hamil[1]*f[5]+0.5*f[0]*hamil[2]+0.5*hamil[0]*f[2])*volFact; 
  out[3] += (0.5*f[30]*hamil[35]+0.5*hamil[30]*f[35]+0.5*f[33]*hamil[34]+0.5*hamil[33]*f[34]+0.5*f[22]*hamil[32]+0.5*hamil[22]*f[32]+0.5*f[19]*hamil[31]+0.5*hamil[19]*f[31]+0.5*f[28]*hamil[29]+0.5*hamil[28]*f[29]+0.5*f[12]*hamil[27]+0.5*hamil[12]*f[27]+0.5*f[25]*hamil[26]+0.5*hamil[25]*f[26]+0.5*f[11]*hamil[24]+0.5*hamil[11]*f[24]+0.5*f[10]*hamil[23]+0.5*hamil[10]*f[23]+0.5*f[20]*hamil[21]+0.5*hamil[20]*f[21]+0.5*f[17]*hamil[18]+0.5*hamil[17]*f[18]+0.5*f[15]*hamil[16]+0.5*hamil[15]*f[16]+0.5*f[4]*hamil[14]+0.5*hamil[4]*f[14]+0.5*f[3]*hamil[13]+0.5*hamil[3]*f[13]+0.5*f[8]*hamil[9]+0.5*hamil[8]*f[9]+0.5*f[6]*hamil[7]+0.5*hamil[6]*f[7]+0.5*f[0]*hamil[5]+0.5*hamil[0]*f[5]+0.5*f[1]*hamil[2]+0.5*hamil[1]*f[2])*volFact; 
} 
GKYL_CU_DH void mom_vlasov_hamil_phase_five_moments_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
    const double *vmap, const double *hamil, const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[2]*dxv[3]/4; 
  const double *vmap_vx = &vmap[0]; 
  const double *vmap_vy = &vmap[4]; 
  out[0] += 2.0*f[0]*volFact; 
  out[1] += 2.0*f[1]*volFact; 
  out[2] += 2.0*f[2]*volFact; 
  out[3] += 2.0*f[5]*volFact; 
  out[4] += 1.4142135623730951*vmap_vx[2]*f[11]*volFact+1.4142135623730951*vmap_vx[1]*f[3]*volFact+1.4142135623730951*f[0]*vmap_vx[0]*volFact; 
  out[8] += 1.4142135623730951*vmap_vy[2]*f[12]*volFact+1.4142135623730951*vmap_vy[1]*f[4]*volFact+1.4142135623730951*f[0]*vmap_vy[0]*volFact; 
  out[5] += 1.4142135623730951*vmap_vx[2]*f[17]*volFact+1.4142135623730951*vmap_vx[1]*f[6]*volFact+1.4142135623730951*vmap_vx[0]*f[1]*volFact; 
  out[9] += 1.4142135623730951*vmap_vy[2]*f[20]*volFact+1.4142135623730951*vmap_vy[1]*f[8]*volFact+1.4142135623730951*vmap_vy[0]*f[1]*volFact; 
  out[6] += 1.4142135623730951*vmap_vx[2]*f[18]*volFact+1.4142135623730951*vmap_vx[1]*f[7]*volFact+1.4142135623730951*vmap_vx[0]*f[2]*volFact; 
  out[10] += 1.4142135623730951*vmap_vy[2]*f[21]*volFact+1.4142135623730951*vmap_vy[1]*f[9]*volFact+1.4142135623730951*vmap_vy[0]*f[2]*volFact; 
  out[7] += 1.4142135623730951*vmap_vx[2]*f[24]*volFact+1.4142135623730951*vmap_vx[1]*f[13]*volFact+1.4142135623730951*vmap_vx[0]*f[5]*volFact; 
  out[11] += 1.4142135623730951*vmap_vy[2]*f[27]*volFact+1.4142135623730951*vmap_vy[1]*f[14]*volFact+1.4142135623730951*vmap_vy[0]*f[5]*volFact; 
  for (int q = 0; q < 4; ++q) { 
  const double s0 = ((q >> 1) & 1) ? 1.0 : -1.0; 
  const double s1 = ((q >> 0) & 1) ? 1.0 : -1.0; 
  double f_node[9], h_node[9]; 
  f_node[0] = 0.5*f[5]*s0*s1+0.5*f[2]*s1+0.5*f[1]*s0+0.5*f[0]; 
  f_node[1] = 0.5*f[14]*s0*s1+0.5*f[9]*s1+0.5*f[8]*s0+0.5*f[4]; 
  f_node[2] = 0.5*f[27]*s0*s1+0.5*f[21]*s1+0.5*f[20]*s0+0.5*f[12]; 
  f_node[3] = 0.5*f[13]*s0*s1+0.5*f[7]*s1+0.5*f[6]*s0+0.5*f[3]; 
  f_node[4] = 0.5*f[23]*s0*s1+0.5*f[16]*s1+0.5*f[15]*s0+0.5*f[10]; 
  f_node[5] = 0.5*f[32]*s0*s1+0.5*f[29]*s1+0.5*f[28]*s0+0.5*f[22]; 
  f_node[6] = 0.5*f[24]*s0*s1+0.5*f[18]*s1+0.5*f[17]*s0+0.5*f[11]; 
  f_node[7] = 0.5*f[31]*s0*s1+0.5*f[26]*s1+0.5*f[25]*s0+0.5*f[19]; 
  f_node[8] = 0.5*f[35]*s0*s1+0.5*f[34]*s1+0.5*f[33]*s0+0.5*f[30]; 
  h_node[0] = 0.5*hamil[5]*s0*s1+0.5*hamil[2]*s1+0.5*hamil[1]*s0+0.5*hamil[0]; 
  h_node[1] = 0.5*hamil[14]*s0*s1+0.5*hamil[9]*s1+0.5*hamil[8]*s0+0.5*hamil[4]; 
  h_node[2] = 0.5*hamil[27]*s0*s1+0.5*hamil[21]*s1+0.5*hamil[20]*s0+0.5*hamil[12]; 
  h_node[3] = 0.5*hamil[13]*s0*s1+0.5*hamil[7]*s1+0.5*hamil[6]*s0+0.5*hamil[3]; 
  h_node[4] = 0.5*hamil[23]*s0*s1+0.5*hamil[16]*s1+0.5*hamil[15]*s0+0.5*hamil[10]; 
  h_node[5] = 0.5*hamil[32]*s0*s1+0.5*hamil[29]*s1+0.5*hamil[28]*s0+0.5*hamil[22]; 
  h_node[6] = 0.5*hamil[24]*s0*s1+0.5*hamil[18]*s1+0.5*hamil[17]*s0+0.5*hamil[11]; 
  h_node[7] = 0.5*hamil[31]*s0*s1+0.5*hamil[26]*s1+0.5*hamil[25]*s0+0.5*hamil[19]; 
  h_node[8] = 0.5*hamil[35]*s0*s1+0.5*hamil[34]*s1+0.5*hamil[33]*s0+0.5*hamil[30]; 
  const double m2q = f_node[8]*h_node[8]+f_node[7]*h_node[7]+f_node[6]*h_node[6]+f_node[5]*h_node[5]+f_node[4]*h_node[4]+f_node[3]*h_node[3]+f_node[2]*h_node[2]+f_node[1]*h_node[1]+f_node[0]*h_node[0]; 
  out[12] += 0.5*m2q*volFact; 
  out[13] += 0.5*m2q*s0*volFact; 
  out[14] += 0.5*m2q*s1*volFact; 
  out[15] += 0.5*m2q*s0*s1*volFact; 
  } 
} 
GKYL_CU_DH void mom_vlasov_hamil_phase_int_five_moments_2x2v_tensor_p1(const double *w, const double *dxv, const int *idx, 
    const double *vmap, const double *hamil, const double *f, double* GKYL_RESTRICT out) 
{ 
  double volFact = dxv[0]*dxv[1]*dxv[2]*dxv[3]*0.0625; 
  const double *vmap_vx = &vmap[0]; 
  const double *vmap_vy = &vmap[4]; 
  out[0] += 4.0*f[0]*volFact; 
  out[1] += 2.8284271247461907*vmap_vx[2]*f[11]*volFact+2.8284271247461907*vmap_vx[1]*f[3]*volFact+2.8284271247461907*f[0]*vmap_vx[0]*volFact; 
  out[2] += 2.8284271247461907*vmap_vy[2]*f[12]*volFact+2.8284271247461907*vmap_vy[1]*f[4]*volFact+2.8284271247461907*f[0]*vmap_vy[0]*volFact; 
  out[3] += f[35]*hamil[35]*volFact+f[34]*hamil[34]*volFact+f[33]*hamil[33]*volFact+f[32]*hamil[32]*volFact+f[31]*hamil[31]*volFact+f[30]*hamil[30]*volFact+f[29]*hamil[29]*volFact+f[28]*hamil[28]*volFact+f[27]*hamil[27]*volFact+f[26]*hamil[26]*volFact+f[25]*hamil[25]*volFact+f[24]*hamil[24]*volFact+f[23]*hamil[23]*volFact+f[22]*hamil[22]*volFact+f[21]*hamil[21]*volFact+f[20]*hamil[20]*volFact+f[19]*hamil[19]*volFact+f[18]*hamil[18]*volFact+f[17]*hamil[17]*volFact+f[16]*hamil[16]*volFact+f[15]*hamil[15]*volFact+f[14]*hamil[14]*volFact+f[13]*hamil[13]*volFact+f[12]*hamil[12]*volFact+f[11]*hamil[11]*volFact+f[10]*hamil[10]*volFact+f[9]*hamil[9]*volFact+f[8]*hamil[8]*volFact+f[7]*hamil[7]*volFact+f[6]*hamil[6]*volFact+f[5]*hamil[5]*volFact+f[4]*hamil[4]*volFact+f[3]*hamil[3]*volFact+f[2]*hamil[2]*volFact+f[1]*hamil[1]*volFact+f[0]*hamil[0]*volFact; 
} 
