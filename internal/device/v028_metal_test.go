//go:build darwin && cgo && metal && !purego

package device

import (
	"fmt"
	"math"
	"sync"
	"testing"
)

func Test_MetalBufferPoolConcurrentStressAndInFlightRelease(t *testing.T) {
	const (
		workers    = 8
		iterations = 24
	)
	var (
		sizes = []uint64{17, 128, 256, 1020, 4096, 16384, 65536, 131072}
		rt    = requireMetalRuntime(t)
		base  = rt.ResourceSnapshot()
		wg    sync.WaitGroup
		errs  = make(chan error, workers)
	)

	for w := range workers {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			for iter := range iterations {
				var (
					byteLen = sizes[(workerID+iter)%len(sizes)]
					src     *Buffer
					dst     *Buffer
					scope   *Scope
					err     error
				)
				if src, err = rt.NewByteBuffer(byteLen); err != nil {
					errs <- fmt.Errorf("worker %d iter %d NewByteBuffer src: %w", workerID, iter, err)
					return
				}
				if dst, err = rt.NewByteBuffer(byteLen); err != nil {
					src.Release()
					errs <- fmt.Errorf("worker %d iter %d NewByteBuffer dst: %w", workerID, iter, err)
					return
				}
				if src.Bytes() != byteLen || dst.Bytes() != byteLen {
					src.Release()
					dst.Release()
					errs <- fmt.Errorf("worker %d iter %d logical Bytes mismatch: got %d/%d want %d", workerID, iter, src.Bytes(), dst.Bytes(), byteLen)
					return
				}

				var want = make([]byte, int(byteLen))
				for i := range want {
					want[i] = byte((workerID*31 + iter*17 + i) & 0xff)
				}
				if err = src.UploadBytes(want); err != nil {
					src.Release()
					dst.Release()
					errs <- fmt.Errorf("worker %d iter %d UploadBytes: %w", workerID, iter, err)
					return
				}

				if scope, err = rt.NewScope(); err != nil {
					src.Release()
					dst.Release()
					errs <- fmt.Errorf("worker %d iter %d NewScope: %w", workerID, iter, err)
					return
				}
				if err = scope.EncodeCopy(src, dst); err != nil {
					_ = scope.Release()
					src.Release()
					dst.Release()
					errs <- fmt.Errorf("worker %d iter %d EncodeCopy: %w", workerID, iter, err)
					return
				}
				if err = scope.Commit(); err != nil {
					_ = scope.Release()
					src.Release()
					dst.Release()
					errs <- fmt.Errorf("worker %d iter %d Commit: %w", workerID, iter, err)
					return
				}
				// Release src while the command buffer may still be in-flight to verify
				// pooled buffers are not recycled until the scope finishes and releases.
				src.Release()
				if err = scope.Wait(); err != nil {
					_ = scope.Release()
					dst.Release()
					errs <- fmt.Errorf("worker %d iter %d Wait: %w", workerID, iter, err)
					return
				}
				if err = scope.Release(); err != nil {
					dst.Release()
					errs <- fmt.Errorf("worker %d iter %d Release scope: %w", workerID, iter, err)
					return
				}

				var got = make([]byte, int(byteLen))
				if err = dst.DownloadBytes(got); err != nil {
					dst.Release()
					errs <- fmt.Errorf("worker %d iter %d DownloadBytes: %w", workerID, iter, err)
					return
				}
				dst.Release()
				for i := range want {
					if got[i] != want[i] {
						errs <- fmt.Errorf("worker %d iter %d byte[%d] = 0x%02x, want 0x%02x", workerID, iter, i, got[i], want[i])
						return
					}
				}
			}
			errs <- nil
		}(w)
	}

	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}

	var after = rt.ResourceSnapshot()
	if after.LiveBuffers != base.LiveBuffers ||
		after.LiveBufferBytes != base.LiveBufferBytes ||
		after.LiveScopes != base.LiveScopes {
		t.Fatalf("resource leak detected: before=%+v after=%+v", base, after)
	}
}

func Test_MetalComputeCopyGatherRowsAndKVAppendBitExact(t *testing.T) {
	var (
		rt   = requireMetalRuntime(t)
		base = rt.ResourceSnapshot()
	)

	t.Run("copy_u8_u16_u32_and_self", func(t *testing.T) {
		for _, byteLen := range []uint64{1, 2, 3, 4, 6, 15, 16, 18, 34, 64, 1027} {
			var (
				src, err1 = rt.NewByteBuffer(byteLen)
				dst, err2 = rt.NewByteBuffer(byteLen)
				scope     *Scope
				err       error
			)
			if err1 != nil || err2 != nil {
				t.Fatalf("NewByteBuffer(%d): %v / %v", byteLen, err1, err2)
			}
			var want = make([]byte, int(byteLen))
			for i := range want {
				want[i] = byte((i*7 + 13) & 0xff)
			}
			if err = src.UploadBytes(want); err != nil {
				src.Release()
				dst.Release()
				t.Fatalf("UploadBytes(%d): %v", byteLen, err)
			}
			if scope, err = rt.NewScope(); err != nil {
				src.Release()
				dst.Release()
				t.Fatalf("NewScope: %v", err)
			}
			if err = scope.EncodeCopy(src, dst); err != nil {
				_ = scope.Release()
				src.Release()
				dst.Release()
				t.Fatalf("EncodeCopy(%d): %v", byteLen, err)
			}
			if err = scope.Commit(); err != nil {
				_ = scope.Release()
				src.Release()
				dst.Release()
				t.Fatalf("Commit: %v", err)
			}
			if err = scope.Wait(); err != nil {
				_ = scope.Release()
				src.Release()
				dst.Release()
				t.Fatalf("Wait: %v", err)
			}
			_ = scope.Release()

			var got = make([]byte, int(byteLen))
			if err = dst.DownloadBytes(got); err != nil {
				src.Release()
				dst.Release()
				t.Fatalf("DownloadBytes(%d): %v", byteLen, err)
			}
			src.Release()
			dst.Release()
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("copy(%d)[%d] = 0x%02x, want 0x%02x", byteLen, i, got[i], want[i])
				}
			}
		}
	})

	t.Run("gather_rows_u16_and_u32", func(t *testing.T) {
		for _, rowBytes := range []uint64{2, 6, 18, 34, 64, 132} {
			const srcRows uint64 = 11
			var (
				rows      = []int64{10, 0, 5, 5, 3, 9}
				src, err1 = rt.NewByteBuffer(srcRows * rowBytes)
				dst, err2 = rt.NewByteBuffer(uint64(len(rows)) * rowBytes)
				scope     *Scope
				err       error
			)
			if err1 != nil || err2 != nil {
				t.Fatalf("NewByteBuffer(rowBytes=%d): %v / %v", rowBytes, err1, err2)
			}
			var table = make([]byte, int(srcRows*rowBytes))
			for i := range table {
				table[i] = byte((i*11 + 5) & 0xff)
			}
			if err = src.UploadBytes(table); err != nil {
				src.Release()
				dst.Release()
				t.Fatalf("UploadBytes: %v", err)
			}
			if scope, err = rt.NewScope(); err != nil {
				src.Release()
				dst.Release()
				t.Fatalf("NewScope: %v", err)
			}
			if err = scope.EncodeGatherRows(src, dst, rowBytes/2, 2, rows); err != nil {
				_ = scope.Release()
				src.Release()
				dst.Release()
				t.Fatalf("EncodeGatherRows(rowBytes=%d): %v", rowBytes, err)
			}
			if err = scope.Commit(); err != nil {
				_ = scope.Release()
				src.Release()
				dst.Release()
				t.Fatalf("Commit: %v", err)
			}
			if err = scope.Wait(); err != nil {
				_ = scope.Release()
				src.Release()
				dst.Release()
				t.Fatalf("Wait: %v", err)
			}
			_ = scope.Release()

			var got = make([]byte, len(rows)*int(rowBytes))
			if err = dst.DownloadBytes(got); err != nil {
				src.Release()
				dst.Release()
				t.Fatalf("DownloadBytes: %v", err)
			}
			src.Release()
			dst.Release()
			for rIdx, srcRow := range rows {
				for b := range int(rowBytes) {
					var wantByte = table[int(srcRow)*int(rowBytes)+b]
					var gotByte = got[rIdx*int(rowBytes)+b]
					if gotByte != wantByte {
						t.Fatalf("gather(rowBytes=%d) row=%d byte=%d: got 0x%02x want 0x%02x", rowBytes, rIdx, b, gotByte, wantByte)
					}
				}
			}
		}
	})

	t.Run("kv_append_f32_bit_exact_with_compute", func(t *testing.T) {
		const (
			plane  = 64
			prefix = 16
			count  = 16
		)
		var (
			keys, err1   = rt.NewBuffer(count)
			values, err2 = rt.NewBuffer(count)
			target, err3 = rt.NewBuffer(2 * plane)
			scope        *Scope
			err          error
		)
		if err1 != nil || err2 != nil || err3 != nil {
			t.Fatalf("NewBuffer: %v / %v / %v", err1, err2, err3)
		}
		defer keys.Release()
		defer values.Release()
		defer target.Release()

		var (
			kData = make([]float32, count)
			vData = make([]float32, count)
		)
		for i := range count {
			kData[i] = float32(i+1) * 0.25
			vData[i] = -float32(i+1) * 0.5
		}
		kData[0] = float32(math.Copysign(0, -1))
		if err = keys.Upload(kData); err != nil {
			t.Fatalf("Upload keys: %v", err)
		}
		if err = values.Upload(vData); err != nil {
			t.Fatalf("Upload values: %v", err)
		}

		if scope, err = rt.NewScope(); err != nil {
			t.Fatalf("NewScope: %v", err)
		}
		if err = scope.EncodeFill(target, 0); err != nil {
			_ = scope.Release()
			t.Fatalf("EncodeFill: %v", err)
		}
		if err = scope.EncodeKVAppend(keys, values, target, plane, prefix); err != nil {
			_ = scope.Release()
			t.Fatalf("EncodeKVAppend: %v", err)
		}
		if err = scope.Commit(); err != nil {
			_ = scope.Release()
			t.Fatalf("Commit: %v", err)
		}
		if err = scope.Wait(); err != nil {
			_ = scope.Release()
			t.Fatalf("Wait: %v", err)
		}
		_ = scope.Release()

		var got = make([]float32, 2*plane)
		if err = target.Download(got); err != nil {
			t.Fatalf("Download target: %v", err)
		}
		for i := range count {
			if math.Float32bits(got[prefix+i]) != math.Float32bits(kData[i]) {
				t.Fatalf("K[%d] = 0x%08x, want 0x%08x", i, math.Float32bits(got[prefix+i]), math.Float32bits(kData[i]))
			}
			if math.Float32bits(got[plane+prefix+i]) != math.Float32bits(vData[i]) {
				t.Fatalf("V[%d] = 0x%08x, want 0x%08x", i, math.Float32bits(got[plane+prefix+i]), math.Float32bits(vData[i]))
			}
		}
	})

	var after = rt.ResourceSnapshot()
	if after.LiveBuffers != base.LiveBuffers ||
		after.LiveBufferBytes != base.LiveBufferBytes ||
		after.LiveScopes != base.LiveScopes {
		t.Fatalf("resource leak detected: before=%+v after=%+v", base, after)
	}
}
