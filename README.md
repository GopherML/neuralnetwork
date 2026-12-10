# NeuralNetwork &emsp; [![GoDoc][GoDoc Badge]][GoDoc URL] [![Coverage][Coverage Badge]][Coverage URL] [![CI][CI Badge]][CI URL] [![Go Version][Go Version Badge]][Go Version URL] [![MIT licensed][License Badge]][License URL]

[GoDoc Badge]: https://pkg.go.dev/badge/github.com/GopherML/neuralnetwork
[GoDoc URL]: https://pkg.go.dev/github.com/GopherML/neuralnetwork
[Coverage Badge]: https://codecov.io/gh/GopherML/neuralnetwork/branch/main/graph/badge.svg
[Coverage URL]: https://codecov.io/gh/GopherML/neuralnetwork
[CI Badge]: https://github.com/GopherML/neuralnetwork/actions/workflows/ci.yml/badge.svg
[CI URL]: https://github.com/GopherML/neuralnetwork/actions/workflows/ci.yml
[Go Version Badge]: https://img.shields.io/badge/Go-1.27.3+-00ADD8?logo=go&logoColor=white
[Go Version URL]: go.mod
[License Badge]: https://img.shields.io/badge/license-MIT-blue.svg
[License URL]: LICENSE

![NeuralNetwork billboard](billboard.webp)

GopherML's core pure-Go tensor, neural network, ARM64 NEON, and Apple Silicon Metal GPU compute engine.

## Highlights

- **Pure-Go, zero-Python core**: Train, evaluate, and serialize neural networks and n-dimensional `tensor` workloads in pure Go with deterministic initialization and no Python or C++ runtime dependencies.
- **Complete layer & tensor runtime**: Dense feed-forward ANNs, channels-first CNNs (`Conv2D`, pooling, `BatchNormalization2D`), time-major RNNs (`SimpleRNN`, `LastStep`, `GatherLastValid`), and general `tensor` operations (`MatMul`, `Gemm`, `Conv2D`, `Softmax`, `Transpose`, reductions).
- **ARM64 NEON & multi-core CPU acceleration**: Baseline ARMv8.0 NEON register-blocked FMA microkernels, stack-packed cache tiling, and `atomic.Int64` work-stealing dispatch for `MatMul` and `Conv2D`, plus `tphakala/simd` kernels on `arm64` and `amd64`.
- **Apple Silicon Metal GPU engine**: Two distinct opt-in `-tags=metal` tiers—transparent device-resident `Sequential` execution and the explicit `gpu.Scope` runtime featuring compute-encoder coalescing, `simdgroup_float8x8` tiled GEMM/Conv2D, causal attention with KV caching, and `Float32`/`Float16`/`BFloat16`/`Q8_0`/`Q4_0`/`Q4_1` weights.
- **Safe concurrent inference**: `Sequential.NewInferenceSession` shares trained model weights across goroutines while isolating per-session scratch and output buffers.

**Scope & execution boundaries:** `neuralnetwork` is an embedded Go compute and `model.Sequential` training/inference library—not a dynamic tape-based autograd graph, CLI, or model server. Training executes through `model.Sequential` over `matrix.Matrix` and `data.Dataset` (including flattened `CHW` spatial and `TF` sequence rows), while `tensor` provides n-dimensional CPU compute primitives and `gpu` provides explicit Metal command scopes without automatic differentiation. Model JSON serialization persists architecture and trained parameters only (never optimizer state, schedules, callbacks, or scratch buffers).

## Install & Build Modes

Requires **Go 1.27.3+** ([go.mod](go.mod)).

```sh
go get github.com/GopherML/neuralnetwork
```

```sh
# Default build (ARM64 NEON + amd64/arm64 SIMD where supported, pure-Go fallback elsewhere)
go build ./...

# Portable pure-Go build (disables assembly, external SIMD wrappers, and Metal)
CGO_ENABLED=0 go build -tags=purego ./...

# Apple Silicon Metal GPU build (macOS arm64 with cgo)
CGO_ENABLED=1 go build -tags=metal ./...
```

## Quickstart

```go
package main

import (
	"fmt"
	"log"
	"math/rand"

	"github.com/GopherML/neuralnetwork/activation"
	"github.com/GopherML/neuralnetwork/data"
	"github.com/GopherML/neuralnetwork/layer"
	"github.com/GopherML/neuralnetwork/loss"
	"github.com/GopherML/neuralnetwork/matrix"
	"github.com/GopherML/neuralnetwork/model"
	"github.com/GopherML/neuralnetwork/optimizer"
)

func main() {
	predictions, err := train()
	if err != nil {
		log.Fatal(err)
	}

	values, err := predictions.Values()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("predictions:", values)
}

func train() (predictions *matrix.Matrix, err error) {
	random := rand.New(rand.NewSource(1))

	inputs, err := matrix.FromSlice(4, 2, []float32{0, 0, 0, 1, 1, 0, 1, 1})
	if err != nil {
		return nil, err
	}

	targets, err := matrix.FromSlice(4, 1, []float32{0, 1, 1, 0})
	if err != nil {
		return nil, err
	}

	trainingData, err := data.NewDataset(inputs, targets)
	if err != nil {
		return nil, err
	}

	hidden, err := layer.NewDense(2, 4, layer.XavierUniformWeights(random))
	if err != nil {
		return nil, err
	}

	hiddenTanh, err := layer.NewActivation(activation.Tanh{})
	if err != nil {
		return nil, err
	}

	output, err := layer.NewDense(4, 1, layer.XavierUniformWeights(random))
	if err != nil {
		return nil, err
	}

	outputSigmoid, err := layer.NewActivation(activation.Sigmoid{})
	if err != nil {
		return nil, err
	}

	network, err := model.NewSequential(hidden, hiddenTanh, output, outputSigmoid)
	if err != nil {
		return nil, err
	}

	adam, err := optimizer.NewAdam(0.05)
	if err != nil {
		return nil, err
	}

	_, err = network.Fit(trainingData, model.FitConfig{
		Epochs:    5000,
		BatchSize: 4,
		Optimizer: adam,
		Loss:      loss.BinaryCrossEntropy{},
	})
	if err != nil {
		return nil, err
	}

	return network.Predict(inputs)
}
```

## Package & Documentation Map

### Subpackages

| Import Path | Role & Key Surface |
| :--- | :--- |
| `.../model` | `Sequential` network execution, `Fit` / `FitWithViews` / `FitWithLengths`, `NewInferenceSession`, `NewEarlyStopping`, and v1 JSON `Save` / `LoadSequential` |
| `.../matrix` | 2D row-major `float32` `Matrix` used across `Sequential`, `data`, `layer`, `loss`, and `metric` (including flattened `CHW` images and `TF` sequences) |
| `.../tensor` | N-dimensional `float32` / `int64` CPU `Tensor` runtime (`New`, `FromFloat32`, `FromInt64`) and NEON/SIMD compute kernels (`MatMul`, `MatMulInto`, `Gemm`, `Conv2D`, `Conv2DInto`, `Softmax`, `Transpose`, reductions) |
| `.../data` | `Dataset`, `LoadCSV`, `SequenceLengths`, `SequenceDataset`, batching, deterministic train/test splitting, and zero-copy `WithView` / `ViewBatches` |
| `.../layer` | `Dense`, `Activation`, `Dropout`, `BatchNormalization`, `Conv2D`, 2D max/average/adaptive pooling, `BatchNormalization2D`, `Flatten`, `SimpleRNN`, `LastStep`, `GatherLastValid` |
| `.../optimizer` | Optimizers (`NewAdam`, SGD), LR schedules (`NewConstantLearningRate`, `NewStepDecay`, `NewExponentialDecay`), `NewRegularized` (`NewL1`, `NewL2WeightDecay`), `NewGradientClipping` |
| `.../activation` | Elementwise activations (`Tanh`, `Sigmoid`, ReLU, Softmax) and `NewSegmentedSoftmax` for multi-head outputs |
| `.../loss` | Training losses (`BinaryCrossEntropy`, categorical cross entropy, regression) and `NewSegmentedCategoricalCrossEntropy` |
| `.../metric` | Reporting-only evaluation metrics for regression, binary/categorical classification, and confusion matrices |
| `.../gpu` | Experimental `-tags=metal` explicit Apple Silicon tensor allocation (`Float32`, `Float16`, `BFloat16`, `Q8_0`, `Q4_0`, `Q4_1`), transfers, and coalesced `gpu.Scope` kernels |

### Design & Contract Guides

- **Coding agents & conventions**: [AGENTS.md](AGENTS.md) (repository instructions for coding agents) and [STYLEGUIDE.md](STYLEGUIDE.md) (coding conventions for contributors and agents).
- **Scope & API stability**: [docs/v1-scope-and-api.md](docs/v1-scope-and-api.md) (v1 scope and public direction) and [docs/v1-api-review.md](docs/v1-api-review.md) (stable surface review).
- **Data & views**: [docs/data.md](docs/data.md) (CSV loading, batching, train/test split, copy ownership, aligned sequence-data contracts, zero-copy view lifetimes).
- **CNNs & pooling**: [docs/cnn.md](docs/cnn.md) (`CHW` layout formulas, training, serialization, limitations) and [docs/average-pooling.md](docs/average-pooling.md) (exact edge and bin behavior).
- **RNNs & clipping**: [docs/rnn.md](docs/rnn.md) (`TF` layout, recurrence formulas, fixed-length vs. padded `GatherLastValid`, statelessness) and [docs/gradient-clipping-design.md](docs/gradient-clipping-design.md) (clipping arithmetic, wrapper composition, observation lifecycle).
- **Metrics & testing**: [docs/metrics.md](docs/metrics.md) (thresholds, one-hot target rules, confusion-matrix orientation) and [docs/testing.md](docs/testing.md) (testing policy, floating-point helpers, v1 numeric type decision).
- **SIMD & Metal GPU**: [docs/simd.md](docs/simd.md) (hybrid CPU dispatch), [docs/metal.md](docs/metal.md) (Metal coherence, sync, fallback, troubleshooting), [docs/gpu-attention.md](docs/gpu-attention.md) (RMSNorm, RoPE, GQA, resident KV cache), and [docs/gpu-output-projection.md](docs/gpu-output-projection.md) (shared embedding/output weights and `GatherRows`).

## Architecture & Backend Matrix

| Backend | Build Mode | Target | Precision / Capabilities |
| :--- | :--- | :--- | :--- |
| **Portable purego** | `CGO_ENABLED=0 -tags=purego` | Any Go OS/Arch | `float32` / `int64` `tensor` & `matrix` runtime; dense, CNN, and RNN `Sequential` training & inference; zero-CGo portable reference kernels |
| **CPU NEON (ARM64)** | Default (`arm64`, cgo enabled or `CGO_ENABLED=0`) | `darwin/arm64`, `linux/arm64` (`GOARM64=v8.0+`) | ARMv8.0 NEON `4×16` register-blocked FMA `MatMul` & `1×1` `Conv2D`, stack-packed cache tiling, multi-core work-stealing, plus `simd/f32` dot & elementwise kernels (`amd64` uses `simd/f32` + Go fallbacks) |
| **Metal GPU (Apple Silicon)** | `CGO_ENABLED=1 -tags=metal` | `darwin/arm64` (Apple Silicon) | Tier 1: Resident dense ANN `Sequential` (`Predict`/`Backward`/`TrainBatch`/`Fit`); Tier 2: Explicit `gpu.Scope` with encoder coalescing, `simdgroup_float8x8` tiled GEMM/Conv2D, causal attention & KV cache, and `Float32`/`Float16`/`BFloat16`/`Q8_0`/`Q4_0`/`Q4_1` weights (FP32 accumulation) |

## Apple Silicon Benchmarks

Verified measurements captured on **Apple M3** (`darwin/arm64`) from the repository's benchmark logs:

| Workload | Metric / Latency | Speedup / Throughput | Reference |
| :--- | :--- | :--- | :--- |
| **CPU NEON `tensor.MatMulInto`** (`M32_1024x4096`, `GOMAXPROCS=8`, `CGO_ENABLED=0`) | `0.9670 ms/op` | **73.99×** (`277.6 GFLOP/s`) | [docs/gpu-nn-32-cpu-standard-neon.md](docs/gpu-nn-32-cpu-standard-neon.md) |
| **CPU NEON `tensor.Conv2DInto`** (`ResNet50_1x1_Reduce_B16`, `GOMAXPROCS=8`, `CGO_ENABLED=0`) | `1.0617 ms/op` | **8.96×** (`387.2 GFLOP/s`; ResNet-50 Conv2D **6.00×**) | [docs/gpu-nn-35-cpu-conv2d-mt.md](docs/gpu-nn-35-cpu-conv2d-mt.md) |
| **Metal Resident ANN (`Sequential` Large)** (`Predict` / `Backward` / `TrainBatch` / `Fit`) | `4.37` / `2.05` / `7.72` / `6.69 ms/op` | **9.8×** / **51.1×** / **18.6×** / **27.9×** vs CPU | [Benchmarks_gpu.md](Benchmarks_gpu.md) |
| **Metal `Scope` Encoder Coalescing** (`CausalAttention`, 16 dispatches/scope) | `0.345–1.159 ms/op` | **1.92×–2.95×** (`4.3–4.9 µs` encode overhead) | [docs/gpu-nn-29-encoder-coalescing.md](docs/gpu-nn-29-encoder-coalescing.md) |
| **Metal `Float32` GEMV & Tiled GEMM** (`M=1` Classifier / `M=256` `MatMulRT`) | `12.166 ms` / `5.189 ms` | **86.4 GB/s** (`M=1`) / **1.66 TFLOP/s** (`8.28×`) | [docs/gpu-nn-30-fp32-gemv-gemm.md](docs/gpu-nn-30-fp32-gemv-gemm.md) |
| **Metal Quantized Tiled GEMM** (`MatMulRT_M256_K2048_N8192`, `Q8_0` / `Q4_0`) | `2.04 TFLOP/s` (`Q8_0` & `Q4_0`) | **3.76×** (`Q8_0`), **6.40×** (`Q4_1`), **7.11×** (`Q4_0`) smaller | [docs/gpu-nn-22-simdgroup-gemm-quant.md](docs/gpu-nn-22-simdgroup-gemm-quant.md) |
| **Metal `Float16`-Resident ResNet-50 Bottleneck** (11-op single `Scope`) | `4.239 ms/op` | **23.1×** vs CPU (**-50.0%** activation memory) | [docs/gpu-nn-38-conv2d-fp16-activations.md](docs/gpu-nn-38-conv2d-fp16-activations.md) |

Additional subsystem logs: [Benchmarks_cnn.md](Benchmarks_cnn.md), [Benchmarks_rnn.md](Benchmarks_rnn.md), [Benchmarks_allocations.md](Benchmarks_allocations.md), [Benchmarks_matrix_adapters.md](Benchmarks_matrix_adapters.md), [Benchmarks_data_views.md](Benchmarks_data_views.md), and [Benchmarks_v1.md](Benchmarks_v1.md).

## Core Runtime Contracts

### N-Dimensional Tensor Compute (`tensor`)

While `model.Sequential` trains over 2D `matrix.Matrix` batches, the `tensor` package provides owned, contiguous row-major `tensor.Float32` and `tensor.Int64` n-dimensional storage (`[]int64` shapes, including rank-0 scalars) and preallocated `*Into` execution kernels for inference runtimes and graph compilers:

```go
left, err := tensor.FromFloat32([]int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
if err != nil {
	return err
}

right, err := tensor.FromFloat32([]int64{3, 2}, []float32{7, 8, 9, 1, 2, 3})
if err != nil {
	return err
}

dst, err := tensor.New(tensor.Float32, []int64{2, 2})
if err != nil {
	return err
}

if err := tensor.MatMulInto(left, right, dst); err != nil {
	return err
}

values, err := dst.Float32Values()
```

- **Ownership & zero-value traps**: A zero-value `tensor.DataType` (`tensor.Invalid`) is rejected; explicitly specify `tensor.Float32` or `tensor.Int64` (or construct via `tensor.FromFloat32` / `tensor.FromInt64`). Shape and value accessors (`Shape`, `Float32Values`, `Int64Values`) always return defensive copies.
- **Disjoint destination safety**: `*Into` kernels (`MatMulInto`, `Conv2DInto`, `ConcatInto`) require a preallocated, disjoint destination tensor and leave `destination` unchanged if validation fails.

### Concurrent Inference

`Sequential.NewInferenceSession` creates evaluation-only runtime state while sharing trained parameters. A session is single-goroutine, while separate sessions can predict concurrently without sharing outputs or layer scratch:

```go
session, err := network.NewInferenceSession()
if err != nil {
	return err
}
defer session.Close()

predictions, err := session.Predict(inputs)
```

- **Output lifetime**: `Predict` returns session-owned output that is reused on that session's next prediction. Use `PredictInto` with a caller-owned destination when results must be retained.
- **Mutation lock**: While any session is active, model execution, training, and layer addition return `model.ErrInferenceSessionsActive`. Callers must likewise not mutate layer or parameter handles directly until all sessions close.
- **Teardown**: `Close` is idempotent and releases the session's runtime references without affecting other sessions.

### Data Ownership, Sequences & Zero-Copy Views

- **Copy-by-default safety**: `data.NewDataset` (in-memory supervised data) and `data.LoadCSV` with `data.CSVConfig` own copies of their matrices—as do `Batches`, `Split`, `Fit`, and `FitWithLengths`—so callers can mutate source slices or matrices safely. Batching and splitting preserve order when `*rand.Rand` is `nil` and shuffle deterministically when seeded.
- **Padded sequences**: `data.NewSequenceLengths` validates one positive logical length per row, and `data.NewSequenceDataset` keeps inputs, targets, and lengths aligned across batching, shuffling, and splitting.
- **Zero-copy views**: Large read-only datasets can opt into scoped, zero-copy ordered access via `Dataset.WithView`, `ViewBatches`, and `Sequential.FitWithViews` (or `SequenceDatasetView` and `FitWithLengthViews` for aligned sequences). Shuffled view fitting requires the explicit `data.ViewOrCopy` fallback policy:

```go
history, err := network.FitWithViews(trainingData, model.ViewFitConfig{
	FitConfig: fitConfig,
	Policy:    data.ViewOrCopy,
})
```

See [docs/data.md](docs/data.md) for ownership, view lifetimes, and performance guidance.

### Layers, Spatial CNNs & Temporal RNNs

All architectures compose through `model.Sequential` and `data.Dataset` over 2D `matrix.Matrix` batches:

- **Dense & feature regularization**: `Dense`, `Activation`, `Dropout` (inverted dropout; requires a caller-owned `*rand.Rand` for deterministic masks and follows train/eval mode), and `BatchNormalization` / `BatchNormalizationWithConfig` (trainable gamma/beta plus running eval stats per flattened feature).
- **Convolutional networks (`CHW` rows)**: Represents each image as one flattened matrix row in channels-first `CHW` order. Composes `Conv2D`, activations, `MaxPool2D`, fixed `AveragePool2D` (emits complete windows only), `AdaptiveAveragePool2D` (explicit output dimensions; `1x1` yields global average pooling—see [docs/average-pooling.md](docs/average-pooling.md)), `BatchNormalization2D` (aggregates each NCHW channel across batch and spatial positions while preserving spatial shape), `Flatten`, and `Dense`. Explicit geometry is validated by `NewSpatialShape`, `NewConv2DConfig`, `NewMaxPool2DConfig`, `NewAveragePool2DConfig`, and `NewAdaptiveAveragePool2DConfig`. See [docs/cnn.md](docs/cnn.md).
- **Recurrent networks (`TF` rows)**: Represents each physical sequence as one flattened matrix row in time-major `TF` order, validated by `NewSequenceShape` and `NewSimpleRNNConfig`. Stateless, fixed-tanh `SimpleRNN` emits every hidden step; `LastStep` selects the physical final hidden vector for fixed-length inputs; `GatherLastValid` selects each row's positive logical length via explicit length-aware model and dataset APIs. See [docs/rnn.md](docs/rnn.md).

### Training Controls, Regularization & Gradient Clipping

`model.Sequential.Fit` is configured via `model.FitConfig`, supporting validation data, an optional `model.AccuracyFunc`, epoch callbacks (`model.FitCallback`), early stopping (`model.NewEarlyStopping`), and optimizer learning-rate schedules (`optimizer.NewConstantLearningRate`, `NewStepDecay`, `NewExponentialDecay`).

Regularization and gradient clipping compose as optimizer wrappers:

- **Regularization**: Wrap an optimizer with `optimizer.NewRegularized` using `optimizer.NewL1` or `optimizer.NewL2WeightDecay`.
- **Gradient clipping**: Wrap an optimizer with `optimizer.NewGradientClipping(base, config)`. A zero field disables that control; at least one positive finite limit (`MaxValue` or `MaxNorm`) is required. When both are active, value clipping runs before a single global norm is computed across the complete ordered parameter set.
- **Recommended wrapper order**: To bound the combined data and regularization gradient, place `Regularized` on the outside and `GradientClipping` on the inside:

```go
base, err := optimizer.NewAdam(0.001)
if err != nil {
	return err
}

clipping, err := optimizer.NewGradientClipping(
	base,
	optimizer.GradientClippingConfig{
		MaxValue: 1, // optional: 0 disables value clipping
		MaxNorm:  5, // optional: 0 disables norm clipping
	},
)
if err != nil {
	return err
}

l2, err := optimizer.NewL2WeightDecay(0.0001)
if err != nil {
	return err
}

optimizerRule, err := optimizer.NewRegularized(clipping, l2)
if err != nil {
	return err
}
```

Pass `optimizerRule` to `TrainBatch`, `Fit`, `TrainBatchWithLengths`, or `FitWithLengths`. Learning-rate schedules reach the base optimizer through wrappers. `Observation` reports whether the latest completed clipping phase clamped a value, its pre-scale global norm and scale, and whether the base update completed. Non-finite gradients return an error before clipping mutation or base invocation. Under Metal execution, wrapping SGD in gradient clipping falls back to the correctness-first CPU update path, whereas unwrapped plain SGD retains its resident Metal update path. See [docs/gradient-clipping-design.md](docs/gradient-clipping-design.md).

### Multi-Head Classification & Metrics

- **Segmented multi-head outputs**: `activation.NewSegmentedSoftmax` normalizes ordered, positive-width column segments independently without crossing segment boundaries; model input column counts must equal the sum of segment widths. Pair with `loss.NewSegmentedCategoricalCrossEntropy` using per-segment one-hot targets (e.g., widths `2, 3` with target `[0, 1, 1, 0, 0]` selects class 1 in head 1 and class 0 in head 2). This performs independent categorical classification rather than multi-label binary classification; loss and gradients average across both batch rows and segments so adding heads preserves gradient scale.
- **Metrics**: `metric` provides reporting-only regression, binary, categorical, and confusion-matrix metrics that never alter optimization. See [docs/metrics.md](docs/metrics.md).

### Serialization

`Sequential.Save` and `model.LoadSequential` implement the `neuralnetwork.sequential` version `1` JSON contract across `dense`, `activation`, `dropout`, `batch_normalization`, `batch_normalization2d`, `conv2d`, `max_pool2d`, `average_pool2d`, `adaptive_average_pool2d`, `flatten`, `simple_rnn`, `last_step`, and `gather_last_valid` (which stores sequence shape without invocation lengths). CNN and RNN fields are additive; older v1 ANN, CNN, and fixed-length RNN documents remain compatible, while older readers reject unrecognized additive layer types.

**Excluded state**: Serialization persists architecture and trained layer parameters only. It never stores optimizer state, wrappers, clipping observations, accumulated gradients, training history, callbacks, learning-rate schedules, forward caches, recurrent hidden histories, gathered-length snapshots, or caller `*rand.Rand` state. Reconstruct the optimizer stack after loading; loaded `Dropout` layers initialize deterministic local random sources, and recurrent/length-aware layers start with zero gradients and clean forward state.

## Metal GPU Acceleration (`-tags=metal`)

On `darwin/arm64` with `CGO_ENABLED=1` and `-tags=metal`, Apple Silicon acceleration is exposed in two distinct tiers (testable via `go test -tags=metal ./...`):

### 1. Transparent `Sequential` Resident Path

Without changing public constructors or method signatures, `Sequential` executes resident on the default Metal device for the initial supported graph:

```text
matrix rows -> Dense -> ReLU -> Dense -> Softmax
```

This graph remains device-resident across `Predict`, `Backward`, `TrainBatch`, and `Fit` when trained with categorical cross entropy and plain unwrapped SGD. Small workloads, other layer/loss/optimizer combinations, unavailable Metal devices, non-Darwin targets, or `CGO_ENABLED=0` / `-tags=purego` builds transparently fall back to the CPU path (retaining CPU SIMD on `arm64` and `amd64` unless `-tags=purego` is set). See [docs/metal.md](docs/metal.md), [docs/simd.md](docs/simd.md), and [Benchmarks_gpu.md](Benchmarks_gpu.md).

### 2. Explicit `gpu.Scope` Tensor & LLM Kernel API

The experimental [`gpu`](gpu) package provides explicit device tensor allocation (`Float32`, `Float16`, `BFloat16`, `Q8_0`, `Q4_0`, `Q4_1`), host/device transfers, and coalesced command scopes:

- **GEMM & GEMV**: `Scope.MatMul` multiplies row-major `[M,K]` and `[K,N]` tensors; `Scope.MatMulRightTranspose` consumes `[N,K]` weights (with `M=1` for single-row GEMV projection). Both write into caller-allocated `[M,N]` device tensors. See [gpu/example_test.go](gpu/example_test.go) for device selection, submission, and readback.
- **Fused elementwise & FFN scopes**: `Scope.Add`, `Scope.Mul`, `Scope.SiLU`, and fused `Scope.SwiGLU` operate on matching shapes on one logical device, writing into distinct caller-allocated destinations that subsequent operations in the same `Scope` can consume prior to a single explicit submit and wait. Reference patterns: [gate/up example](gpu/gate_up_example_metal_test.go), [full FFN scratch example](gpu/ffn_scratch_test.go), and [concurrent session weight-sharing tests](gpu/ffn_metal_test.go).
- **Causal attention & resident KV cache**: Composes RMSNorm, Q/K/V projections, adjacent-pair RoPE rotation, grouped-query attention, and output projection in one scope while staging and publishing resident KV-cache rows per sequence—documented in [docs/gpu-attention.md](docs/gpu-attention.md).
- **Embeddings & tied output projections**: `Scope.GatherRows` copies selected token rows into a distinct device tensor, enabling shared resident embedding/output weights and explicit logit readback—documented in [docs/gpu-output-projection.md](docs/gpu-output-projection.md).

## Runnable Examples

All examples use deterministic synthetic data with zero external downloads:

| Command | Workload Demonstrated | Source |
| :--- | :--- | :--- |
| `go run ./examples/xor` | Minimal dense ANN XOR smoke test | [examples/xor/main.go](examples/xor/main.go) |
| `go run ./examples/regression` | Continuous target regression training | [examples/regression/main.go](examples/regression/main.go) |
| `go run ./examples/multiclass` | Single-head categorical classification | [examples/multiclass/main.go](examples/multiclass/main.go) |
| `go run ./examples/multihead` | Multi-head `SegmentedSoftmax` (`2` + `3` class widths) | [examples/multihead/main.go](examples/multihead/main.go) |
| `go run ./examples/cnn` | Channels-first `CHW` synthetic line-orientation CNN | [examples/cnn/main.go](examples/cnn/main.go) |
| `go run ./examples/rnn` | Fixed-length time-major `TF` temporal-order `SimpleRNN` + `LastStep` | [examples/rnn/main.go](examples/rnn/main.go) |
| `go run ./examples/rnn_lengths` | Variable-length padded `SimpleRNN` + `GatherLastValid` | [examples/rnn_lengths/main.go](examples/rnn_lengths/main.go) |
| `go run ./examples/heart` | Terminal-art binary/visual pattern classifier | [examples/heart/main.go](examples/heart/main.go) |
| `go run ./examples/toycode` | Toy code-generation sequence/classification demo | [examples/toycode/main.go](examples/toycode/main.go) |

## GopherML Ecosystem

| Repository | Role |
| :--- | :--- |
| [`GopherML/neuralnetwork`](https://github.com/GopherML/neuralnetwork) | Core pure-Go compute, tensor, NEON CPU, and Apple Silicon Metal GPU engine |
| [`GopherML/onnx`](https://github.com/GopherML/onnx) | Go-native ONNX inference runtime and graph compiler |
| [`GopherML/llama`](https://github.com/GopherML/llama) | Llama LLM inference runtime for Go (CPU NEON & resident Metal GPU) |
| [`GopherML/bag`](https://github.com/GopherML/bag) | Bag-of-Words NLP classifier and CLI |

## Development & License

Standard verification commands:

```sh
go test ./...
CGO_ENABLED=0 go test -tags=purego ./...
CGO_ENABLED=1 GOWORK=off METAL_DEVICE_WRAPPER_TYPE=1 go test -tags=metal ./gpu/...
```

Follow [AGENTS.md](AGENTS.md), [STYLEGUIDE.md](STYLEGUIDE.md), and [docs/testing.md](docs/testing.md) for contributor and coding-agent conventions.

Licensed under the [MIT License](LICENSE).
