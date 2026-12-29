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
)

const (
	spvMagicNumber                    uint32 = 0x07230203
	spvOpExtension                    uint16 = 10
	spvOpCapability                   uint16 = 17
	spvCapabilityFloat16              uint32 = 9
	spvCapabilityInt16                uint32 = 22
	spvCapabilityStorageBuffer16Bit   uint32 = 4433
	spvCapabilityVulkanMemoryModel    uint32 = 5345
	spvCapabilityCooperativeMatrixKHR uint32 = 6022
)

func parseSPIRVMeta(t *testing.T, name string, data []byte) (version uint32, caps map[uint32]bool, exts map[string]bool) {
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
		}
		off += wordCount * 4
	}
	return version, caps, exts
}

func TestTierBCoopMatEmbeddedSPIRV(t *testing.T) {
	tierBOps := []Op{
		OpMatMulCoopMatF16,
		OpMatMulNTCoopMatF16,
		OpMatMulCoopMatF16F32,
		OpMatMulNTCoopMatF16F32,
		OpBatchedMatMulCoopMatF16,
		OpBatchedMatMulCoopMatF16F32,
		OpConv2DGemmCoopMatF16,
		OpConv2DGemmCoopMatF16OutF32,
		OpSDPACoopMatF16,
	}

	spirvValPath, hasSpirvVal := "", false
	if p, err := exec.LookPath("spirv-val"); err == nil {
		spirvValPath = p
		hasSpirvVal = true
	}
	tmpDir := t.TempDir()

	for _, op := range tierBOps {
		spec := shaderSpecs[op]
		if !spec.needsCoopMatFP16 || !spec.needs16Bit {
			t.Fatalf("op %d (%s): expected needsCoopMatFP16=true and needs16Bit=true", op, spec.file)
		}
		raw, err := shaderFS.ReadFile(spec.file)
		if err != nil {
			t.Fatalf("read embedded %s: %v", spec.file, err)
		}
		version, caps, exts := parseSPIRVMeta(t, spec.file, raw)
		if version < 0x00010600 {
			t.Fatalf("%s: SPIR-V version 0x%08x < 0x00010600 (Vulkan 1.3)", spec.file, version)
		}
		for _, reqCap := range []struct {
			id   uint32
			name string
		}{
			{spvCapabilityFloat16, "Float16"},
			{spvCapabilityStorageBuffer16Bit, "StorageBuffer16BitAccess"},
			{spvCapabilityVulkanMemoryModel, "VulkanMemoryModel"},
			{spvCapabilityCooperativeMatrixKHR, "CooperativeMatrixKHR"},
		} {
			if !caps[reqCap.id] {
				t.Fatalf("%s: missing required SPIR-V capability %s (%d)", spec.file, reqCap.name, reqCap.id)
			}
		}
		if caps[spvCapabilityInt16] {
			t.Fatalf("%s: unexpectedly requires OpCapability Int16 (not enabled in vk_runtime.c)", spec.file)
		}
		if !exts["SPV_KHR_cooperative_matrix"] {
			t.Fatalf("%s: missing SPV_KHR_cooperative_matrix extension", spec.file)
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
		_, caps, _ := parseSPIRVMeta(t, spec.file, raw)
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
		OpBatchedMatMulCoopMatF16,
		OpBatchedMatMulCoopMatF16F32,
		OpConv2DGemmCoopMatF16,
		OpConv2DGemmCoopMatF16OutF32,
		OpSDPACoopMatF16,
	} {
		_, _, err := rt.pipelineFor(op)
		if !errors.Is(err, ErrUnsupported) {
			t.Fatalf("pipelineFor(%d) on non-coopmat device: got err=%v, want ErrUnsupported", op, err)
		}
	}
}
