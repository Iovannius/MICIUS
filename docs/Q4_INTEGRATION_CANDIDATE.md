# Unreleased Q4 integration candidate

This tree derives from the published v0.7.3 download. The inherited project/API version
is still 0.7.3; this is not a new release and must not replace the frozen release.
The candidate manifest and the numerical build identity distinguish this tree.

Q4_K uses four AVX2 lanes, one output row per lane. F32 dequantization roundings and
column-ordered F64 multiply/add are unchanged. Tail rows use the original scalar loop.
No whole-model expansion, Q4-to-Q8 conversion, or Q6 specialized optimization is added.
`MICIUS_ENABLE_Q4_ROWS4` defaults ON for INT8/F64 and OFF for CUSTOM. When enabled,
the quant archive uses ARCH/AVX2/strict FP and the existing global LTO setting.
The selected Windows Clang64 presets retain quant ThinLTO ON. Other platforms are
not newly qualified by this integration. Private headers are not SDK exports.

The state contract is intentionally regenerated from the changed source/CMake/options.
Snapshots from a different numerical build remain rejected. Same numerical output
does not imply portable snapshot identity. Public headers and state format are unchanged.

Historical release documents under docs/validation describe v0.7.3, not acceptance
of this candidate. Real-model integration performance is pending user-run same-batch
comparison with sealed WP2B q4_lto_on. D1, external-engine full numerical equivalence,
broad language quality, and new CPU/compiler deployment remain outside this unit.
