----------------
| X86_64 | ARM |
--------|--------
| nnp_sdotxf1__avx2 | nnp_sdotxf1__neon |
| nnp_sdotxf2__avx2 | nnp_sdotxf2__neon |
| nnp_sdotxf3__avx2 | nnp_sdotxf3__neon |
| nnp_sdotxf4__avx2 | nnp_sdotxf4__neon |
| nnp_sdotxf5__avx2 | nnp_sdotxf5__neon |
| nnp_sdotxf6__avx2 | nnp_sdotxf6__neon |
| nnp_sdotxf7__avx2 | nnp_sdotxf7__neon |
| nnp_sdotxf8__avx2 | nnp_sdotxf8__neon |
|nnp_shdotxf1__avx2 | nnp_shdotxf1__psimd|
|nnp_shdotxf2__avx2 | nnp_shdotxf2__psimd|
|nnp_shdotxf3__avx2 | nnp_shdotxf3__psimd|
|nnp_shdotxf4__avx2 | nnp_shdotxf4__psimd|
|nnp_shdotxf5__avx2 | nnp_shdotxf5__psimd|
|nnp_shdotxf6__avx2 | nnp_shdotxf6__psimd|
|nnp_shdotxf7__avx2 | nnp_shdotxf7__psimd|
|nnp_shdotxf8__avx2 | nnp_shdotxf8__psimd|

X86_64
------------------
<pre>
nnp_hwinfo.simd_width = 8;

nnp_hwinfo.transforms.fft8x8_with_offset_and_store = nnp_fft8x8_with_offset_and_store__avx2;
nnp_hwinfo.transforms.fft8x8_with_offset_and_stream = nnp_fft8x8_with_offset_and_stream__avx2;
nnp_hwinfo.transforms.ifft8x8_with_offset = nnp_ifft8x8_with_offset__avx2;
nnp_hwinfo.transforms.ifft8x8_with_bias = nnp_ifft8x8_with_bias__avx2;
nnp_hwinfo.transforms.ifft8x8_with_bias_with_relu = nnp_ifft8x8_with_bias_with_relu__avx2;
nnp_hwinfo.transforms.fft16x16_with_offset_and_store = nnp_fft16x16_with_offset_and_store__avx2;
nnp_hwinfo.transforms.fft16x16_with_offset_and_stream = nnp_fft16x16_with_offset_and_stream__avx2;
nnp_hwinfo.transforms.ifft16x16_with_offset = nnp_ifft16x16_with_offset__avx2;
nnp_hwinfo.transforms.ifft16x16_with_bias = nnp_ifft16x16_with_bias__avx2;
nnp_hwinfo.transforms.ifft16x16_with_bias_with_relu = nnp_ifft16x16_with_bias_with_relu__avx2;
nnp_hwinfo.transforms.iwt_f6x6_3x3_with_offset_and_store = nnp_iwt8x8_3x3_with_offset_and_store__avx2;
nnp_hwinfo.transforms.iwt_f6x6_3x3_with_offset_and_stream = nnp_iwt8x8_3x3_with_offset_and_stream__avx2;
nnp_hwinfo.transforms.kwt_f6x6_3x3 = nnp_kwt8x8_3x3_and_stream__avx2;
nnp_hwinfo.transforms.kwt_f6x6_3Rx3R = nnp_kwt8x8_3Rx3R_and_stream__avx2;
nnp_hwinfo.transforms.owt_f6x6_3x3 = nnp_owt8x8_3x3__avx2;
nnp_hwinfo.transforms.owt_f6x6_3x3_with_bias = nnp_owt8x8_3x3_with_bias__avx2;
nnp_hwinfo.transforms.owt_f6x6_3x3_with_bias_with_relu = nnp_owt8x8_3x3_with_bias_with_relu__avx2;
nnp_hwinfo.blockmac.fourier8x8_mac_with_conj = nnp_ft8x8gemmc__fma3;
nnp_hwinfo.blockmac.fourier16x16_mac_with_conj = nnp_ft16x16gemmc__fma3;
nnp_hwinfo.blockmac.winograd8x8_mac = nnp_s8x8gemm__fma3;
nnp_hwinfo.activations.inplace_relu = nnp_inplace_relu_forward__avx2;
nnp_hwinfo.activations.outplace_relu = nnp_outplace_relu_forward__avx2;
nnp_hwinfo.activations.outplace_grad_relu = nnp_relu_backward__avx2;

nnp_hwinfo.sdotxf = (struct sdotxf) {
	.functions = sdotxf,
	.fusion = NNP_COUNT_OF(sdotxf),
};

nnp_hwinfo.shdotxf = (struct shdotxf) {
.functions = shdotxf,
.fusion = NNP_COUNT_OF(shdotxf),
};

nnp_hwinfo.sgemm = (struct sgemm) {
.mr = 4,
.nr = 24,
.only_mr_x_nr = nnp_sgemm_only_4x24__fma3,
.upto_mr_x_nr = nnp_sgemm_upto_4x24__fma3,
};

nnp_hwinfo.sxgemm = (struct sxgemm) {
.mr = 3,
.nr = 4,
.only_mr_x_nr = nnp_s8gemm_only_3x4__fma3,
.upto_mr_x_nr = nnp_s8gemm_upto_3x4__fma3,
};

nnp_hwinfo.cxgemm = (struct cxgemm) {
.mr = 2,
.nr = 2,
.s4cX_only_mr_x_nr = nnp_s4c6gemm_only_2x2__fma3,
.s4cX_upto_mr_x_nr = nnp_s4c6gemm_upto_2x2__fma3,
.cX_only_mr_x_nr = nnp_c8gemm_only_2x2__fma3,
.cX_upto_mr_x_nr = nnp_c8gemm_upto_2x2__fma3,
.s4cX_conjb_only_mr_x_nr = nnp_s4c6gemm_conjb_only_2x2__fma3,
.s4cX_conjb_upto_mr_x_nr = nnp_s4c6gemm_conjb_upto_2x2__fma3,
.cX_conjb_only_mr_x_nr = nnp_c8gemm_conjb_only_2x2__fma3,
.cX_conjb_upto_mr_x_nr = nnp_c8gemm_conjb_upto_2x2__fma3,
.s4cX_conjb_transc_only_mr_x_nr = nnp_s4c6gemm_conjb_transc_only_2x2__fma3,
.s4cX_conjb_transc_upto_mr_x_nr = nnp_s4c6gemm_conjb_transc_upto_2x2__fma3,
.cX_conjb_transc_only_mr_x_nr = nnp_c8gemm_conjb_transc_only_2x2__fma3,
.cX_conjb_transc_upto_mr_x_nr = nnp_c8gemm_conjb_transc_upto_2x2__fma3,
</pre>

ARM
---------------
<pre>
nnp_hwinfo.simd_width = 4;

nnp_hwinfo.transforms.fft8x8_with_offset_and_store = nnp_fft8x8_with_offset__psimd;
nnp_hwinfo.transforms.fft8x8_with_offset_and_stream = nnp_fft8x8_with_offset__psimd;
nnp_hwinfo.transforms.ifft8x8_with_offset = nnp_ifft8x8_with_offset__psimd;
nnp_hwinfo.transforms.ifft8x8_with_bias = nnp_ifft8x8_with_bias__psimd;
nnp_hwinfo.transforms.ifft8x8_with_bias_with_relu = nnp_ifft8x8_with_bias_with_relu__psimd;
nnp_hwinfo.transforms.fft16x16_with_offset_and_store = nnp_fft16x16_with_offset__psimd;
nnp_hwinfo.transforms.fft16x16_with_offset_and_stream = nnp_fft16x16_with_offset__psimd;
nnp_hwinfo.transforms.ifft16x16_with_offset = nnp_ifft16x16_with_offset__psimd;
nnp_hwinfo.transforms.ifft16x16_with_bias = nnp_ifft16x16_with_bias__psimd;
nnp_hwinfo.transforms.ifft16x16_with_bias_with_relu = nnp_ifft16x16_with_bias_with_relu__psimd;
nnp_hwinfo.transforms.iwt_f6x6_3x3_with_offset_and_store = nnp_iwt8x8_3x3_with_offset__psimd;
nnp_hwinfo.transforms.iwt_f6x6_3x3_with_offset_and_stream = nnp_iwt8x8_3x3_with_offset__psimd;
nnp_hwinfo.transforms.kwt_f6x6_3x3 = nnp_kwt8x8_3x3__psimd;
nnp_hwinfo.transforms.kwt_f6x6_3Rx3R = nnp_kwt8x8_3Rx3R__psimd;
nnp_hwinfo.transforms.owt_f6x6_3x3 = nnp_owt8x8_3x3__psimd;
nnp_hwinfo.transforms.owt_f6x6_3x3_with_bias = nnp_owt8x8_3x3_with_bias__psimd;
nnp_hwinfo.transforms.owt_f6x6_3x3_with_bias_with_relu = nnp_owt8x8_3x3_with_bias_with_relu__psimd;
nnp_hwinfo.blockmac.fourier8x8_mac_with_conj = nnp_ft8x8gemmc__psimd;
nnp_hwinfo.blockmac.fourier16x16_mac_with_conj = nnp_ft16x16gemmc__psimd;
nnp_hwinfo.blockmac.winograd8x8_mac = nnp_s8x8gemm__psimd;
nnp_hwinfo.activations.inplace_relu = nnp_inplace_relu_forward__psimd;
nnp_hwinfo.activations.outplace_relu = nnp_outplace_relu_forward__psimd;
nnp_hwinfo.activations.outplace_grad_relu = nnp_relu_backward__psimd;

nnp_hwinfo.sdotxf = (struct sdotxf) {
.functions = sdotxf,
.fusion = NNP_COUNT_OF(sdotxf),
};

nnp_hwinfo.shdotxf = (struct shdotxf) {
.functions = shdotxf,
.fusion = NNP_COUNT_OF(shdotxf),
};

nnp_hwinfo.sgemm = (struct sgemm) {
.mr = 4,
.nr = 12,
.only_mr_x_nr = nnp_sgemm_only_4x12__neon,
.upto_mr_x_nr = nnp_sgemm_upto_4x12__neon,
};

nnp_hwinfo.sxgemm = (struct sxgemm) {
.mr = 3,
.nr = 4,
.only_mr_x_nr = nnp_s4gemm_only_3x4__neon,
.upto_mr_x_nr = nnp_s4gemm_upto_3x4__neon,
};

nnp_hwinfo.cxgemm = (struct cxgemm) {
.mr = 2,
.nr = 2,
.s4cX_only_mr_x_nr = nnp_s4c2gemm_only_2x2__neon,
.s4cX_upto_mr_x_nr = nnp_s4c2gemm_upto_2x2__neon,
.cX_only_mr_x_nr = nnp_c4gemm_only_2x2__neon,
.cX_upto_mr_x_nr = nnp_c4gemm_upto_2x2__neon,
.s4cX_conjb_only_mr_x_nr = nnp_s4c2gemm_conjb_only_2x2__neon,
.s4cX_conjb_upto_mr_x_nr = nnp_s4c2gemm_conjb_upto_2x2__neon,
.cX_conjb_only_mr_x_nr = nnp_c4gemm_conjb_only_2x2__neon,
.cX_conjb_upto_mr_x_nr = nnp_c4gemm_conjb_upto_2x2__neon,
.s4cX_conjb_transc_only_mr_x_nr = nnp_s4c2gemm_conjb_transc_only_2x2__neon,
.s4cX_conjb_transc_upto_mr_x_nr = nnp_s4c2gemm_conjb_transc_upto_2x2__neon,
.cX_conjb_transc_only_mr_x_nr = nnp_c4gemm_conjb_transc_only_2x2__neon,
.cX_conjb_transc_upto_mr_x_nr = nnp_c4gemm_conjb_transc_upto_2x2__neon,
};

</pre>