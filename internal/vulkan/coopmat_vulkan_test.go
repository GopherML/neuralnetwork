//go:build cgo && vulkan && !purego && (linux || darwin)

package vulkan

import (
	"bytes"
	"encoding/binary"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/device"
)

const (
	spvMagicNumber                    uint32 = 0x07230203
	spvOpExtension                    uint16 = 10
	spvOpCapability                   uint16 = 17
	spvOpSpecConstant                 uint16 = 50
	spvOpDecorate                     uint16 = 71
	spvDecorationSpecId               uint32 = 1
	spvCapabilityFloat16              uint32 = 9
	spvCapabilityInt16                uint32 = 22
	spvCapabilityStorageBuffer16Bit   uint32 = 4433
	spvCapabilityVulkanMemoryModel    uint32 = 5345
	spvCapabilityCooperativeMatrixKHR uint32 = 6022
)

func parseSPIRVMeta(t *testing.T, name string, data []byte) (version uint32, caps map[uint32]bool, exts map[string]bool, specIDs map[uint32]uint32) {
	t.Helper()
	if len(data) < 20 || len(data)%4 != 0 {
		t.Fatalf("%s: invalid SPIR-V byte length %d", name, len(data))
	}
	magic := binary.LittleEndian.Uint32(data[0:4])
	if magic != spvMagicNumber {
		t.Fatalf("%s: bad SPIR-V magic 0x%08x, want 0x%08x", name, magic, spvMagicNumber)
	}
	version = binary.LittleEndian.Uint32(data[4:8])
	caps = make(map[uint32]bool)
	exts = make(map[string]bool)
	idToSpecID := make(map[uint32]uint32)
	idToConstVal := make(map[uint32]uint32)

	for off := 20; off < len(data); {
		word := binary.LittleEndian.Uint32(data[off : off+4])
		opcode := uint16(word & 0xffff)
		wordCount := int(word >> 16)
		if wordCount <= 0 || off+wordCount*4 > len(data) {
			t.Fatalf("%s: malformed SPIR-V instruction at byte %d (wordCount=%d)", name, off, wordCount)
		}
		switch opcode {
		case spvOpCapability:
			if wordCount >= 2 {
				capID := binary.LittleEndian.Uint32(data[off+4 : off+8])
				caps[capID] = true
			}
		case spvOpExtension:
			if wordCount >= 2 {
				raw := data[off+4 : off+wordCount*4]
				if nul := bytes.IndexByte(raw, 0); nul >= 0 {
					raw = raw[:nul]
				}
				exts[string(raw)] = true
			}
		case spvOpDecorate:
			if wordCount >= 4 {
				targetID := binary.LittleEndian.Uint32(data[off+4 : off+8])
				decoration := binary.LittleEndian.Uint32(data[off+8 : off+12])
				if decoration == spvDecorationSpecId {
					idToSpecID[targetID] = binary.LittleEndian.Uint32(data[off+12 : off+16])
				}
			}
		case spvOpSpecConstant:
			if wordCount >= 4 {
				resultID := binary.LittleEndian.Uint32(data[off+8 : off+12])
				val := binary.LittleEndian.Uint32(data[off+12 : off+16])
				idToConstVal[resultID] = val
			}
		}
		off += wordCount * 4
	}
	specIDs = make(map[uint32]uint32, len(idToSpecID))
	for resID, specID := range idToSpecID {
		if val, ok := idToConstVal[resID]; ok {
			specIDs[specID] = val
		}
	}
	return version, caps, exts, specIDs
}

func TestTierBCoopMatEmbeddedSPIRV(t *testing.T) {
	tierBOps := []Op{
		OpMatMulCoopMatF16,
		OpMatMulNTCoopMatF16,
		OpMatMulCoopMatF16F32,
		OpMatMulNTCoopMatF16F32,
		OpMatMulCoopMatF32F16F32,
		OpMatMulNTCoopMatF32F16F32,
		OpMatMulCoopMatV4F16,
		OpMatMulNTCoopMatV4F16,
		OpMatMulCoopMatV4F16F32,
		OpMatMulNTCoopMatV4F16F32,
		OpMatMulCoopMatV4F32F16F32,
		OpMatMulNTCoopMatV4F32F16F32,
		OpBatchedMatMulCoopMatF16,
		OpBatchedMatMulCoopMatF16F32,
		OpBatchedMatMulCoopMatF32F16F32,
		OpConv2DGemmCoopMatF16,
		OpConv2DGemmCoopMatF16OutF32,
		OpConv2DGemmCoopMatF32F16F32,
		OpSDPACoopMatD32F16,
		OpSDPACoopMatD64F16,
		OpSDPACoopMatF16,
	}

	spirvValPath, hasSpirvVal := "", false
	if p, err := exec.LookPath("spirv-val"); err == nil {
		spirvValPath = p
		hasSpirvVal = true
	}
	spirvOptPath, hasSpirvOpt := "", false
	if p, err := exec.LookPath("spirv-opt"); err == nil {
		spirvOptPath = p
		hasSpirvOpt = true
	}
	tmpDir := t.TempDir()

	tileConfigs := []struct {
		name string
		spec string
	}{
		{"16x16x16", "0:16 1:16 2:16"},
		{"16x8x16", "0:16 1:8 2:16"},
		{"16x8x8", "0:16 1:8 2:8"},
	}

	for _, op := range tierBOps {
		spec := shaderSpecs[op]
		if !spec.needsCoopMatFP16 {
			t.Fatalf("op %d (%s): expected needsCoopMatFP16=true", op, spec.file)
		}
		raw, err := shaderFS.ReadFile(spec.file)
		if err != nil {
			t.Fatalf("read embedded %s: %v", spec.file, err)
		}
		version, caps, exts, specIDs := parseSPIRVMeta(t, spec.file, raw)
		if version < 0x00010600 {
			t.Fatalf("%s: SPIR-V version 0x%08x < 0x00010600 (Vulkan 1.3)", spec.file, version)
		}
		for _, reqCap := range []struct {
			id   uint32
			name string
		}{
			{spvCapabilityFloat16, "Float16"},
			{spvCapabilityVulkanMemoryModel, "VulkanMemoryModel"},
			{spvCapabilityCooperativeMatrixKHR, "CooperativeMatrixKHR"},
		} {
			if !caps[reqCap.id] {
				t.Fatalf("%s: missing required SPIR-V capability %s (%d)", spec.file, reqCap.name, reqCap.id)
			}
		}
		if spec.needs16Bit && !caps[spvCapabilityStorageBuffer16Bit] {
			t.Fatalf("%s: missing required SPIR-V capability StorageBuffer16BitAccess (%d)", spec.file, spvCapabilityStorageBuffer16Bit)
		}
		if caps[spvCapabilityInt16] {
			t.Fatalf("%s: unexpectedly requires OpCapability Int16 (not enabled in vk_runtime.c)", spec.file)
		}
		if !exts["SPV_KHR_cooperative_matrix"] {
			t.Fatalf("%s: missing SPV_KHR_cooperative_matrix extension", spec.file)
		}
		for _, sid := range []uint32{0, 1, 2} {
			if got, ok := specIDs[sid]; !ok || got != 16 {
				t.Fatalf("%s: SpecId %d = (%d, %v), want (16, true)", spec.file, sid, got, ok)
			}
		}

		if hasSpirvVal {
			spvPath := filepath.Join(tmpDir, filepath.Base(spec.file))
			if err := os.WriteFile(spvPath, raw, 0o600); err != nil {
				t.Fatalf("write temp spv %s: %v", spvPath, err)
			}
			out, err := exec.Command(spirvValPath, "--target-env", "vulkan1.3", spvPath).CombinedOutput()
			if err != nil {
				t.Fatalf("spirv-val --target-env vulkan1.3 %s failed: %v\n%s", spec.file, err, string(out))
			}
			if hasSpirvOpt {
				for _, cfg := range tileConfigs {
					frozenPath := filepath.Join(tmpDir, cfg.name+"_"+filepath.Base(spec.file))
					optOut, err := exec.Command(
						spirvOptPath,
						"--target-env=vulkan1.3",
						"--set-spec-const-default-value="+cfg.spec,
						"--freeze-spec-const",
						spvPath,
						"-o", frozenPath,
					).CombinedOutput()
					if err != nil {
						t.Fatalf("spirv-opt freeze %s (%s) failed: %v\n%s", spec.file, cfg.name, err, string(optOut))
					}
					valOut, err := exec.Command(spirvValPath, "--target-env", "vulkan1.3", frozenPath).CombinedOutput()
					if err != nil {
						t.Fatalf("spirv-val frozen %s (%s) failed: %v\n%s", spec.file, cfg.name, err, string(valOut))
					}
				}
			}
		}
	}
}

func TestTierAShadersNoFloat16OrInt16Capability(t *testing.T) {
	for op := Op(0); op < opCount; op++ {
		spec := shaderSpecs[op]
		if spec.needsCoopMatFP16 {
			continue
		}
		raw, err := shaderFS.ReadFile(spec.file)
		if err != nil {
			t.Fatalf("read embedded %s: %v", spec.file, err)
		}
		_, caps, _, _ := parseSPIRVMeta(t, spec.file, raw)
		if caps[spvCapabilityFloat16] {
			t.Fatalf("Tier-A shader %s unexpectedly requires OpCapability Float16", spec.file)
		}
		if caps[spvCapabilityInt16] {
			t.Fatalf("Tier-A shader %s unexpectedly requires OpCapability Int16", spec.file)
		}
		if caps[spvCapabilityCooperativeMatrixKHR] {
			t.Fatalf("Tier-A shader %s unexpectedly requires OpCapability CooperativeMatrixKHR", spec.file)
		}
	}
}

func TestTierBGuardPreventsShaderModuleLoadWhenUnsupported(t *testing.T) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("Open() failed: %v", err)
	}
	defer func() { _ = rt.Close() }()

	if rt.hasCoopMatFP16 {
		t.Logf("device %q supports Tier-B VK_KHR_cooperative_matrix FP16; skipping unsupported-guard check", rt.DeviceInfo().Name)
		return
	}

	for _, op := range []Op{
		OpMatMulCoopMatF16,
		OpMatMulNTCoopMatF16,
		OpMatMulCoopMatF16F32,
		OpMatMulNTCoopMatF16F32,
		OpMatMulCoopMatF32F16F32,
		OpMatMulNTCoopMatF32F16F32,
		OpMatMulCoopMatV4F16,
		OpMatMulNTCoopMatV4F16,
		OpMatMulCoopMatV4F16F32,
		OpMatMulNTCoopMatV4F16F32,
		OpMatMulCoopMatV4F32F16F32,
		OpMatMulNTCoopMatV4F32F16F32,
		OpBatchedMatMulCoopMatF16,
		OpBatchedMatMulCoopMatF16F32,
		OpBatchedMatMulCoopMatF32F16F32,
		OpConv2DGemmCoopMatF16,
		OpConv2DGemmCoopMatF16OutF32,
		OpConv2DGemmCoopMatF32F16F32,
		OpSDPACoopMatD32F16,
		OpSDPACoopMatD64F16,
		OpSDPACoopMatF16,
	} {
		_, _, err := rt.pipelineFor(op)
		if !errors.Is(err, ErrUnsupported) {
			t.Fatalf("pipelineFor(%d) on non-coopmat device: got err=%v, want ErrUnsupported", op, err)
		}
	}
}

func TestCoopMatW16A32DispatchRouting(t *testing.T) {
	// MatMul NN and NT: (F32, F16 -> F32) routes to Tier-B CoopMat when available, else Tier-A.
	op, tile, err := selectMatMulOp(2501, 1536, false, DTypeFloat32, DTypeFloat16, DTypeFloat32, true)
	if err != nil || op != OpMatMulCoopMatF32F16F32 || tile != 64 {
		t.Fatalf("W16A32 NN CoopMat = (%d, %d, %v), want (%d, 64, nil)", op, tile, err, OpMatMulCoopMatF32F16F32)
	}
	op, tile, err = selectMatMulOp(2501, 1536, true, DTypeFloat32, DTypeFloat16, DTypeFloat32, true)
	if err != nil || op != OpMatMulNTCoopMatF32F16F32 || tile != 64 {
		t.Fatalf("W16A32 NT CoopMat = (%d, %d, %v), want (%d, 64, nil)", op, tile, err, OpMatMulNTCoopMatF32F16F32)
	}
	// Small shape still uses 64x64 CoopMat when hasCoopMatFP16=true, and 32x32 Tier-A when false.
	op, tile, err = selectMatMulOp(128, 256, true, DTypeFloat32, DTypeFloat16, DTypeFloat32, true)
	if err != nil || op != OpMatMulNTCoopMatF32F16F32 || tile != 64 {
		t.Fatalf("W16A32 small NT CoopMat = (%d, %d, %v), want (%d, 64, nil)", op, tile, err, OpMatMulNTCoopMatF32F16F32)
	}
	op, tile, err = selectMatMulOp(128, 256, true, DTypeFloat32, DTypeFloat16, DTypeFloat32, false)
	if err != nil || op != OpMatMulNT32F32F16 || tile != 32 {
		t.Fatalf("W16A32 small NT Tier-A = (%d, %d, %v), want (%d, 32, nil)", op, tile, err, OpMatMulNT32F32F16)
	}
	op, tile, err = selectMatMulOp(2501, 1536, false, DTypeFloat32, DTypeFloat16, DTypeFloat32, false)
	if err != nil || op != OpMatMulF32F16 || tile != 64 {
		t.Fatalf("W16A32 large NN Tier-A = (%d, %d, %v), want (%d, 64, nil)", op, tile, err, OpMatMulF32F16)
	}

	// BatchedMatMul W16A32: (Float16=false, RightDType=DTypeFloat16) -> CoopMat when available, else Tier-A.
	bSpec := device.BatchedMatMulSpec{
		M: 626, N: 1536, K: 384, TotalBatches: 2, BatchRank: 1,
		RightDType: DTypeFloat16, Float16: false,
	}
	op, tile, err = selectBatchedMatMulOp(bSpec, uint64(2*626*1536*4), true)
	if err != nil || op != OpBatchedMatMulCoopMatF32F16F32 || tile != 64 {
		t.Fatalf("Batched W16A32 CoopMat = (%d, %d, %v), want (%d, 64, nil)", op, tile, err, OpBatchedMatMulCoopMatF32F16F32)
	}
	op, tile, err = selectBatchedMatMulOp(bSpec, uint64(2*626*1536*4), false)
	if err != nil || op != OpBatchedMatMulF32F16 || tile != 64 {
		t.Fatalf("Batched W16A32 Tier-A = (%d, %d, %v), want (%d, 64, nil)", op, tile, err, OpBatchedMatMulF32F16)
	}
}
