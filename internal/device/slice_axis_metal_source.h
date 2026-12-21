#ifndef NN_INTERNAL_DEVICE_SLICE_AXIS_METAL_SOURCE_H
#define NN_INTERNAL_DEVICE_SLICE_AXIS_METAL_SOURCE_H

// Strided axis-slicing kernels for 4-byte (Float32) and 2-byte
// (Float16/BFloat16) elements. Copies raw bits without float conversion.
// Compiled lazily with fastMathEnabled = NO.
static const char *nnMetalTensorSliceAxisSource =
	"struct NNMetalSliceAxisParams {\n"
	"    uint outer;\n"
	"    uint inAxis;\n"
	"    uint outAxis;\n"
	"    uint inner;\n"
	"    int start;\n"
	"    int step;\n"
	"};\n"
	"kernel void nn_tensor_slice_axis_u32(\n"
	"    const device uint *input [[buffer(0)]],\n"
	"    device uint *result [[buffer(1)]],\n"
	"    constant NNMetalSliceAxisParams &params [[buffer(2)]],\n"
	"    uint3 gid [[thread_position_in_grid]]\n"
	") {\n"
	"    if (gid.x >= params.inner || gid.y >= params.outAxis || gid.z >= params.outer) {\n"
	"        return;\n"
	"    }\n"
	"    long inCoord = long(params.start) + long(gid.y) * long(params.step);\n"
	"    ulong srcIdx = (ulong(gid.z) * ulong(params.inAxis) + ulong(inCoord)) * ulong(params.inner) + ulong(gid.x);\n"
	"    ulong dstIdx = (ulong(gid.z) * ulong(params.outAxis) + ulong(gid.y)) * ulong(params.inner) + ulong(gid.x);\n"
	"    result[dstIdx] = input[srcIdx];\n"
	"}\n"
	"kernel void nn_tensor_slice_axis_u16(\n"
	"    const device ushort *input [[buffer(0)]],\n"
	"    device ushort *result [[buffer(1)]],\n"
	"    constant NNMetalSliceAxisParams &params [[buffer(2)]],\n"
	"    uint3 gid [[thread_position_in_grid]]\n"
	") {\n"
	"    if (gid.x >= params.inner || gid.y >= params.outAxis || gid.z >= params.outer) {\n"
	"        return;\n"
	"    }\n"
	"    long inCoord = long(params.start) + long(gid.y) * long(params.step);\n"
	"    ulong srcIdx = (ulong(gid.z) * ulong(params.inAxis) + ulong(inCoord)) * ulong(params.inner) + ulong(gid.x);\n"
	"    ulong dstIdx = (ulong(gid.z) * ulong(params.outAxis) + ulong(gid.y)) * ulong(params.inner) + ulong(gid.x);\n"
	"    result[dstIdx] = input[srcIdx];\n"
	"}\n";

#endif
