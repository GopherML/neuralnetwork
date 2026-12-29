package vulkan

import "testing"

func TestSelectCoopMatFP16Tile(t *testing.T) {
	// Representative VK_KHR_cooperative_matrix property table from NVIDIA Tesla T4
	// (Azure Standard_NC16as_T4_v3, Turing sm_75, 48 KB static shared memory, warp=32).
	turingT4Props := []CooperativeMatrixProperty{
		{
			MSize: 16, NSize: 8, KSize: 16,
			AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
			CType: ComponentTypeFloat16, ResultType: ComponentTypeFloat16,
			Scope: CoopMatScopeSubgroup,
		},
		{
			MSize: 16, NSize: 8, KSize: 16,
			AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
			CType: ComponentTypeFloat32, ResultType: ComponentTypeFloat32,
			Scope: CoopMatScopeSubgroup,
		},
		{
			MSize: 16, NSize: 16, KSize: 16,
			AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
			CType: ComponentTypeFloat16, ResultType: ComponentTypeFloat16,
			Scope: CoopMatScopeSubgroup,
		},
		{
			MSize: 16, NSize: 16, KSize: 16,
			AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
			CType: ComponentTypeFloat32, ResultType: ComponentTypeFloat32,
			Scope: CoopMatScopeSubgroup,
		},
		{
			MSize: 16, NSize: 16, KSize: 16,
			AType: ComponentTypeSInt8, BType: ComponentTypeSInt8,
			CType: ComponentTypeSInt32, ResultType: ComponentTypeSInt32,
			SaturatingAccumulation: true,
			Scope:                  CoopMatScopeSubgroup,
		},
	}

	// Representative Ampere sm_86 property table (includes BF16 + FP16->FP32 16x16x16).
	ampereSM86Props := []CooperativeMatrixProperty{
		{
			MSize: 16, NSize: 16, KSize: 16,
			AType: ComponentTypeBFloat16, BType: ComponentTypeBFloat16,
			CType: ComponentTypeFloat32, ResultType: ComponentTypeFloat32,
			Scope: CoopMatScopeSubgroup,
		},
		{
			MSize: 16, NSize: 16, KSize: 16,
			AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
			CType: ComponentTypeFloat32, ResultType: ComponentTypeFloat32,
			Scope: CoopMatScopeSubgroup,
		},
	}

	cases := []struct {
		name   string
		info   DeviceInfo
		wantM  uint32
		wantN  uint32
		wantK  uint32
		wantOK bool
	}{
		{
			name: "nvidia_turing_sm75_tesla_t4",
			info: DeviceInfo{
				Name:                        "Tesla T4",
				VendorID:                    0x10de,
				DeviceType:                  DeviceTypeDiscreteGPU,
				MaxComputeSharedMemorySize:  49152,
				SubgroupSize:                32,
				HasFloat16:                  true,
				Has16BitStorage:             true,
				HasCooperativeMatrix:        true,
				CooperativeMatrixProperties: turingT4Props,
			},
			wantM: 16, wantN: 16, wantK: 16, wantOK: true,
		},
		{
			name: "nvidia_ampere_sm86",
			info: DeviceInfo{
				Name:                        "NVIDIA RTX A5000",
				VendorID:                    0x10de,
				DeviceType:                  DeviceTypeDiscreteGPU,
				MaxComputeSharedMemorySize:  49152,
				SubgroupSize:                32,
				HasFloat16:                  true,
				Has16BitStorage:             true,
				HasCooperativeMatrix:        true,
				CooperativeMatrixProperties: ampereSM86Props,
			},
			wantM: 16, wantN: 16, wantK: 16, wantOK: true,
		},
		{
			name: "moltenvk_apple_silicon_fallback",
			info: DeviceInfo{
				Name:                        "Apple M3",
				VendorID:                    0x106b,
				DeviceType:                  DeviceTypeIntegratedGPU,
				MaxComputeSharedMemorySize:  32768,
				SubgroupSize:                32,
				HasFloat16:                  true,
				Has16BitStorage:             true,
				HasCooperativeMatrix:        false,
				CooperativeMatrixProperties: nil,
			},
			wantOK: false,
		},
		{
			name: "lavapipe_cpu_fallback",
			info: DeviceInfo{
				Name:                        "llvmpipe",
				DeviceType:                  DeviceTypeCPU,
				MaxComputeSharedMemorySize:  32768,
				SubgroupSize:                8,
				HasFloat16:                  false,
				Has16BitStorage:             false,
				HasCooperativeMatrix:        false,
				CooperativeMatrixProperties: nil,
			},
			wantOK: false,
		},
		{
			name: "reject_wave64_subgroup_size",
			info: DeviceInfo{
				Name:                        "Wave64 GPU",
				MaxComputeSharedMemorySize:  65536,
				SubgroupSize:                64,
				HasFloat16:                  true,
				Has16BitStorage:             true,
				HasCooperativeMatrix:        true,
				CooperativeMatrixProperties: turingT4Props,
			},
			wantOK: false,
		},
		{
			name: "reject_insufficient_shared_memory",
			info: DeviceInfo{
				Name:                        "SmallSharedMem GPU",
				MaxComputeSharedMemorySize:  16384,
				SubgroupSize:                32,
				HasFloat16:                  true,
				Has16BitStorage:             true,
				HasCooperativeMatrix:        true,
				CooperativeMatrixProperties: turingT4Props,
			},
			wantOK: false,
		},
		{
			name: "reject_missing_float16_feature",
			info: DeviceInfo{
				Name:                        "NoFP16",
				MaxComputeSharedMemorySize:  49152,
				SubgroupSize:                32,
				HasFloat16:                  false,
				Has16BitStorage:             true,
				HasCooperativeMatrix:        true,
				CooperativeMatrixProperties: turingT4Props,
			},
			wantOK: false,
		},
		{
			name: "reject_missing_16bit_storage",
			info: DeviceInfo{
				Name:                        "No16BitStorage",
				MaxComputeSharedMemorySize:  49152,
				SubgroupSize:                32,
				HasFloat16:                  true,
				Has16BitStorage:             false,
				HasCooperativeMatrix:        true,
				CooperativeMatrixProperties: turingT4Props,
			},
			wantOK: false,
		},
		{
			name: "turing_t4_16x8x16_only_driver_table",
			info: DeviceInfo{
				Name:                       "Tesla T4 (16x8x16-only)",
				VendorID:                   0x10de,
				DeviceType:                 DeviceTypeDiscreteGPU,
				MaxComputeSharedMemorySize: 49152,
				SubgroupSize:               32,
				HasFloat16:                 true,
				Has16BitStorage:            true,
				HasCooperativeMatrix:       true,
				CooperativeMatrixProperties: []CooperativeMatrixProperty{
					{
						MSize: 16, NSize: 8, KSize: 16,
						AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
						CType: ComponentTypeFloat16, ResultType: ComponentTypeFloat16,
						Scope: CoopMatScopeSubgroup,
					},
					{
						MSize: 16, NSize: 8, KSize: 16,
						AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
						CType: ComponentTypeFloat32, ResultType: ComponentTypeFloat32,
						Scope: CoopMatScopeSubgroup,
					},
				},
			},
			wantM: 16, wantN: 8, wantK: 16, wantOK: true,
		},
		{
			name: "turing_t4_16x8x8_only_driver_table",
			info: DeviceInfo{
				Name:                       "Tesla T4 (16x8x8-only)",
				VendorID:                   0x10de,
				DeviceType:                 DeviceTypeDiscreteGPU,
				MaxComputeSharedMemorySize: 49152,
				SubgroupSize:               32,
				HasFloat16:                 true,
				Has16BitStorage:            true,
				HasCooperativeMatrix:       true,
				CooperativeMatrixProperties: []CooperativeMatrixProperty{
					{
						MSize: 16, NSize: 8, KSize: 8,
						AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
						CType: ComponentTypeFloat32, ResultType: ComponentTypeFloat32,
						Scope: CoopMatScopeSubgroup,
					},
				},
			},
			wantM: 16, wantN: 8, wantK: 8, wantOK: true,
		},
		{
			name: "priority_16x16x16_over_16x8x16_and_16x8x8",
			info: DeviceInfo{
				Name:                       "Tesla T4 (all shapes, reverse order)",
				VendorID:                   0x10de,
				DeviceType:                 DeviceTypeDiscreteGPU,
				MaxComputeSharedMemorySize: 49152,
				SubgroupSize:               32,
				HasFloat16:                 true,
				Has16BitStorage:            true,
				HasCooperativeMatrix:       true,
				CooperativeMatrixProperties: []CooperativeMatrixProperty{
					{
						MSize: 16, NSize: 8, KSize: 8,
						AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
						CType: ComponentTypeFloat32, ResultType: ComponentTypeFloat32,
						Scope: CoopMatScopeSubgroup,
					},
					{
						MSize: 16, NSize: 8, KSize: 16,
						AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
						CType: ComponentTypeFloat32, ResultType: ComponentTypeFloat32,
						Scope: CoopMatScopeSubgroup,
					},
					{
						MSize: 16, NSize: 16, KSize: 16,
						AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
						CType: ComponentTypeFloat32, ResultType: ComponentTypeFloat32,
						Scope: CoopMatScopeSubgroup,
					},
				},
			},
			wantM: 16, wantN: 16, wantK: 16, wantOK: true,
		},
		{
			name: "priority_16x8x16_over_16x8x8",
			info: DeviceInfo{
				Name:                       "Tesla T4 (16x8x8 listed before 16x8x16)",
				VendorID:                   0x10de,
				DeviceType:                 DeviceTypeDiscreteGPU,
				MaxComputeSharedMemorySize: 49152,
				SubgroupSize:               32,
				HasFloat16:                 true,
				Has16BitStorage:            true,
				HasCooperativeMatrix:       true,
				CooperativeMatrixProperties: []CooperativeMatrixProperty{
					{
						MSize: 16, NSize: 8, KSize: 8,
						AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
						CType: ComponentTypeFloat32, ResultType: ComponentTypeFloat32,
						Scope: CoopMatScopeSubgroup,
					},
					{
						MSize: 16, NSize: 8, KSize: 16,
						AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
						CType: ComponentTypeFloat32, ResultType: ComponentTypeFloat32,
						Scope: CoopMatScopeSubgroup,
					},
				},
			},
			wantM: 16, wantN: 8, wantK: 16, wantOK: true,
		},
		{
			name: "reject_unsupported_shape_or_fp16_accum_or_workgroup_scope",
			info: DeviceInfo{
				Name:                       "UnsupportedCoopShapes",
				MaxComputeSharedMemorySize: 49152,
				SubgroupSize:               32,
				HasFloat16:                 true,
				Has16BitStorage:            true,
				HasCooperativeMatrix:       true,
				CooperativeMatrixProperties: []CooperativeMatrixProperty{
					{
						MSize: 8, NSize: 8, KSize: 16,
						AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
						CType: ComponentTypeFloat32, ResultType: ComponentTypeFloat32,
						Scope: CoopMatScopeSubgroup,
					},
					{
						MSize: 16, NSize: 16, KSize: 16,
						AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
						CType: ComponentTypeFloat16, ResultType: ComponentTypeFloat16,
						Scope: CoopMatScopeSubgroup,
					},
					{
						MSize: 16, NSize: 16, KSize: 16,
						AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
						CType: ComponentTypeFloat32, ResultType: ComponentTypeFloat32,
						Scope: CoopMatScopeWorkgroup,
					},
					{
						MSize: 16, NSize: 16, KSize: 16,
						AType: ComponentTypeFloat16, BType: ComponentTypeFloat16,
						CType: ComponentTypeFloat32, ResultType: ComponentTypeFloat32,
						SaturatingAccumulation: true,
						Scope:                  CoopMatScopeSubgroup,
					},
				},
			},
			wantOK: false,
		},
		{
			name: "reject_empty_properties_with_extension_flag",
			info: DeviceInfo{
				Name:                        "EmptyCoopProps",
				MaxComputeSharedMemorySize:  49152,
				SubgroupSize:                32,
				HasFloat16:                  true,
				Has16BitStorage:             true,
				HasCooperativeMatrix:        true,
				CooperativeMatrixProperties: nil,
			},
			wantOK: false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m, n, k, ok := SelectCoopMatFP16Tile(tc.info)
			if ok != tc.wantOK || m != tc.wantM || n != tc.wantN || k != tc.wantK {
				t.Fatalf("SelectCoopMatFP16Tile() = (%d, %d, %d, %v), want (%d, %d, %d, %v)",
					m, n, k, ok, tc.wantM, tc.wantN, tc.wantK, tc.wantOK)
			}
		})
	}
}

func TestUseLargeMatMulTile(t *testing.T) {
	cases := []struct {
		name    string
		m, n, b uint32
		want    bool
	}{
		{"small_128x256", 128, 256, 1, false},
		{"rfdetr_decoder_300x256", 300, 256, 1, false},
		{"rfdetr_batched_1x64x64", 64, 64, 1, false},
		{"minilm_small_m_8x384", 8, 384, 1, false},
		{"small_m_high_batch_16x512_b8", 16, 512, 8, false},
		{"zero_n", 512, 0, 1, false},
		{"zero_batch", 512, 512, 0, false},
		{"large_512x512", 512, 512, 1, true},
		{"dinov2_1297x768", 1297, 768, 1, true},
		{"batched_8x256x256", 256, 256, 8, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := UseLargeMatMulTile(tc.m, tc.n, tc.b); got != tc.want {
				t.Fatalf("UseLargeMatMulTile(%d, %d, %d) = %v, want %v", tc.m, tc.n, tc.b, got, tc.want)
			}
		})
	}
}
