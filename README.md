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
[License URL]: https://github.com/itsmontoya/streambuf/blob/main/LICENSE


![NeuralNetwork billboard](billboard.webp)

GopherML's core pure-Go tensor, neural network, ARM64 NEON, and Apple Silicon Metal GPU compute engine.


## Highlights

- **Pure-Go, zero-Python core**: Train, evaluate, and serialize neural networks and n-dimensional `tensor` workloads in pure Go with deterministic initialization and no Python or C++ runtime dependencies.
- **Complete layer & tensor runtime**: Dense feed-forward ANNs, channels-first CNNs (`Conv2D`, pooling, `BatchNormalization2D`), time-major RNNs (`SimpleRNN`, `LastStep`, `GatherLastValid`), and general `tensor` operations (`MatMul`, `Gemm`, `Conv2D`, `Softmax`, `Transpose`, reductions).
- **ARM64 NEON & multi-core CPU acceleration**: Baseline ARMv8.0 NEON register-blocked FMA microkernels, stack-packed cache tiling, and `atomic.Int64` work-stealing dispatch for `MatMul` and `Conv2D`, plus `tphakala/simd` kernels on `arm64` and `amd64`.
- **Apple Silicon Metal GPU engine**: Opt-in `-tags=metal` device-resident ANN execution and the explicit `gpu.Scope` runtime featuring compute-encoder coalescing, `simdgroup_float8x8` tiled GEMM/Conv2D, causal attention with KV caching, and `Float32`/`Float16`/`BFloat16`/`Q8_0`/`Q4_0`/`Q4_1` weights.
- **Safe concurrent inference**: `Sequential.NewInferenceSession` shares trained model weights across goroutines while isolating per-session scratch and output buffers.

The v1 scope and public API direction are documented in [docs/v1-scope-and-api.md](docs/v1-scope-and-api.md), and the current stable surface is reviewed in [docs/v1-api-review.md](docs/v1-api-review.md).

## Install

Requires **Go 1.27.3+** ([go.mod](go.mod)).

```sh
go get github.com/GopherML/neuralnetwork
```

Build modes:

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

## Architecture & Backend Matrix

| Backend | Build Mode | Target | Precision / Capabilities |
| :--- | :--- | :--- | :--- |
| **Portable purego** | `CGO_ENABLED=0 -tags=purego` | Any Go OS/Arch | `float32` / `int64` `tensor` & `matrix` runtime; dense, CNN, and RNN `Sequential` training & inference; zero-CGo portable reference kernels |
| **CPU NEON (ARM64)** | Default (`arm64`, cgo enabled or `CGO_ENABLED=0`) | `darwin/arm64`, `linux/arm64` (`GOARM64=v8.0+`) | ARMv8.0 NEON `4×16` register-blocked FMA `MatMul` & `1×1` `Conv2D`, stack-packed cache tiling, multi-core work-stealing, plus `simd/f32` dot & elementwise kernels (`amd64` uses `simd/f32` + Go fallbacks) |
| **Metal GPU (Apple Silicon)** | `CGO_ENABLED=1 -tags=metal` | `darwin/arm64` (Apple Silicon) | Resident dense ANN `Sequential` (`Predict`/`Backward`/`TrainBatch`/`Fit`); `gpu.Scope` with encoder coalescing, `simdgroup_float8x8` tiled GEMM/Conv2D, causal attention & KV cache; `Float32`, `Float16`, `BFloat16`, `Q8_0`, `Q4_0`, `Q4_1` weights (FP32 accumulation) |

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

## Concurrent inference

`Sequential.NewInferenceSession` creates evaluation-only runtime state while
sharing trained parameters. A session is single-goroutine, but separate
sessions can predict concurrently without sharing outputs or layer scratch:

```go
session, err := network.NewInferenceSession()
if err != nil {
	return err
}
defer session.Close()

predictions, err := session.Predict(inputs)
```

`Predict` returns session-owned output that is reused by that session's next
prediction. Use `PredictInto` with a caller-owned destination when results must
be retained. While any session is active, model execution, training, and layer
addition return `model.ErrInferenceSessionsActive`. Callers must likewise not
mutate layer or parameter handles directly until all sessions close. Closing is
idempotent; it releases the session's runtime references without affecting
other sessions.

## Data

Use `data.NewDataset` for in-memory supervised data and `data.LoadCSV` with
`data.CSVConfig` for simple CSV input. Datasets, batches, and split results own
copies of their matrices so callers can mutate source data without changing
stored samples. Batching and splitting preserve order when the random source is
nil and shuffle deterministically when callers provide a seeded `*rand.Rand`.

For padded sequence rows, `data.NewSequenceLengths` validates one positive
logical length per row and `data.NewSequenceDataset` keeps inputs, targets, and
lengths aligned through batching, shuffling, and splitting.

Large read-only boards can opt into scoped, zero-copy ordered access and
evaluation with `Dataset.WithView`, `ViewBatches`, and
`Sequential.FitWithViews`. The aligned equivalents keep sequence inputs,
targets, and lengths together through `SequenceDatasetView` and
`FitWithLengthViews`. Safe constructors, accessors, `Batches`, `Split`, `Fit`,
and `FitWithLengths` continue to copy by default. Shuffled view fitting
requires the explicit `data.ViewOrCopy` fallback:

```go
history, err := network.FitWithViews(trainingData, model.ViewFitConfig{
	FitConfig: fitConfig,
	Policy:    data.ViewOrCopy,
})
```

See [docs/data.md](docs/data.md) for CSV, batching, train/test split, ownership,
aligned sequence-data contracts, view lifetimes, and performance guidance.

## Convolutional Networks

The CNN path represents each image as one flattened matrix row in
channels-first `CHW` order. It composes `Conv2D`, existing activation layers,
`MaxPool2D`, fixed or adaptive average pooling, `Flatten`, and `Dense` through
the unchanged `model.Sequential` and `data.Dataset` APIs.

See the [CNN guide](docs/cnn.md) for layout formulas, construction, training,
serialization, ownership, determinism, and current limitations. The runnable
[minimal CNN example](examples/cnn/main.go) trains a deterministic classifier
on synthetic horizontal and vertical line images without external downloads.

## Recurrent Networks

The RNN path represents each physical sequence as one flattened matrix row in
time-major `TF` order. A stateless, fixed-tanh `SimpleRNN` returns every hidden
step. `LastStep` selects the physical final hidden vector for fixed-length
callers. For padded rows, `GatherLastValid` selects each positive logical
length's final valid hidden vector through explicit length-aware model and
dataset APIs.

See the [RNN guide](docs/rnn.md) for layout and recurrence formulas,
fixed-length and padded construction, training, migration, serialization,
ownership, determinism, statelessness, and current limitations. The runnable
[fixed-length RNN example](examples/rnn/main.go) and
[explicit-length RNN example](examples/rnn_lengths/main.go) train deterministic
temporal-order classifiers without external downloads.

## Training Controls

`model.Sequential.Fit` is configured with `model.FitConfig`. In addition to the
optimizer and loss, `FitConfig` supports validation data, an optional
`model.AccuracyFunc`, epoch callbacks through `model.FitCallback`, early
stopping through `model.NewEarlyStopping`, and optimizer learning-rate schedules.

Learning-rate schedules live in `optimizer`: use
`optimizer.NewConstantLearningRate`, `optimizer.NewStepDecay`, or
`optimizer.NewExponentialDecay` and pass the schedule to `FitConfig`.

Regularization wraps an existing optimizer with `optimizer.NewRegularized`.
Built-in regularizers include `optimizer.NewL1` and
`optimizer.NewL2WeightDecay`.

Gradient clipping is also an optimizer wrapper. A zero field disables that
control, while at least one positive finite limit is required:

```go
// Choose one configuration.
config := optimizer.GradientClippingConfig{MaxValue: 1} // value only
// config := optimizer.GradientClippingConfig{MaxNorm: 5} // norm only
// config := optimizer.GradientClippingConfig{MaxValue: 1, MaxNorm: 5} // combined

base, err := optimizer.NewAdam(0.001)
if err != nil {
	return err
}

optimizerRule, err := optimizer.NewGradientClipping(base, config)
if err != nil {
	return err
}
```

When both controls are enabled, value clipping runs before one global norm is
computed across the complete ordered parameter set. To bound the combined
data and regularization gradient, use `Regularized` as the outer wrapper:

```go
base, err := optimizer.NewAdam(0.001)
if err != nil {
	return err
}

clipping, err := optimizer.NewGradientClipping(
	base,
	optimizer.GradientClippingConfig{MaxNorm: 5},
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

Pass `optimizerRule` to `TrainBatch`, `Fit`,
`TrainBatchWithLengths`, or `FitWithLengths`. Learning-rate schedules reach
the base optimizer through the wrapper. `Observation` reports whether the
most recent completed clipping phase clamped a value, its pre-scale global
norm and scale, and whether the base update completed. Non-finite gradients
return an error before clipping mutation or base invocation.

Clipping configuration, scratch, observations, and optimizer state are not
serialized with a model; reconstruct the optimizer stack after loading. A
clipping wrapper around SGD uses the correctness-first CPU fallback in a
Metal execution, while direct unwrapped SGD retains its resident update path.
See the [gradient clipping design](docs/gradient-clipping-design.md) and
[RNN guide](docs/rnn.md) for arithmetic, lifecycle, composition, and recurrent
training details.

## Layers

The `layer` package includes dense layers, activation layers, inverted dropout,
per-feature batch normalization, trainable two-dimensional convolution,
parameter-free two-dimensional max, average, and adaptive-average pooling,
per-channel spatial batch normalization, a spatial-to-dense flatten adapter,
a stateless `SimpleRNN`, a fixed-length sequence-to-dense `LastStep` adapter,
and an explicit-length `GatherLastValid` adapter.
`layer.NewSpatialShape`, `layer.NewConv2DConfig`,
`layer.NewMaxPool2DConfig`, `layer.NewAveragePool2DConfig`, and
`layer.NewAdaptiveAveragePool2DConfig` validate explicit channels-first spatial
geometry;
`layer.NewSequenceShape` and `layer.NewSimpleRNNConfig` validate explicit
time-major sequence geometry.
`layer.NewDropout` requires a caller-owned random source for deterministic masks
and follows training/evaluation mode. `layer.NewBatchNormalization` and
`layer.NewBatchNormalizationWithConfig` manage trainable gamma and beta
parameters plus running statistics for evaluation; batch normalization remains
per flattened feature. `layer.NewBatchNormalization2D` instead aggregates each
NCHW channel across batch and spatial positions and preserves spatial shape.
Fixed average pooling emits only complete windows. Adaptive average pooling
uses explicit output dimensions, with `1x1` providing global average pooling.
See [Average Pooling](docs/average-pooling.md) for exact edge and bin behavior.

## Multi-head classification

`activation.NewSegmentedSoftmax` treats ordered column ranges as independent
categorical heads. Each width must be positive, and model inputs must have
exactly the sum of those widths as their column count. Forward and backward
normalization never crosses a segment boundary.

The [multi-head example](examples/multihead/main.go) predicts an animal and a
color from one row of logits with widths `2` and `3`:

```bash
go run ./examples/multihead
```

`loss.NewSegmentedCategoricalCrossEntropy` trains the same independent heads.
For widths `2, 3`, a target row such as `[0, 1, 1, 0, 0]` selects the second
class in the first head and the first class in the second head. Every segment
must be one-hot encoded. This is independent categorical classification, not
multi-label binary classification. Loss and gradients are averaged over both
batch rows and segments so adding heads does not increase their scale.

## Metrics

The `metric` package provides reporting-only metrics for regression, binary
classification, categorical classification, and confusion matrices. Metrics do
not affect optimization. Classification behavior, threshold handling, one-hot
target expectations, and confusion-matrix orientation are documented in
[docs/metrics.md](docs/metrics.md).

## Serialization

Use `Sequential.Save` and `model.LoadSequential` to persist sequential models
with the v1 JSON contract. The format is `neuralnetwork.sequential`, version
`1`, and supports `dense`, `activation`, `dropout`, `batch_normalization`,
`batch_normalization2d`, `conv2d`, `max_pool2d`, `average_pool2d`,
`adaptive_average_pool2d`, `flatten`, `simple_rnn`, `last_step`, and
`gather_last_valid` layers. CNN and RNN layer names and fields are additive.
The gather record stores its sequence shape but not invocation lengths.
Existing ANN-, CNN-, and fixed-length RNN version `1` documents retain their
encoding and compatibility. Older readers reject documents whose additive
layer types they do not recognize.

Serialization stores model structure and layer parameters. It does not store
optimizer state, accumulated gradients, training history, callbacks,
learning-rate schedules, forward caches, recurrent hidden histories, or
gathered-length snapshots or original random source state. Loaded dropout
layers use deterministic local random sources, and loaded recurrent and
length-aware layers begin with zero gradients and fresh forward state.

## Optional Metal Acceleration

On Darwin with cgo, the optional `metal` build tag enables a transparent
device-resident path when a default Metal device is available. The initial
supported graph is:

```text
matrix rows -> Dense -> ReLU -> Dense -> Softmax
```

That graph can remain resident through `Sequential.Predict`, `Backward`,
`TrainBatch`, and `Fit` when training uses categorical cross entropy and plain
SGD. Public constructors and method signatures are unchanged. Small workloads,
unsupported layers, activations, losses, or optimizers, unavailable devices,
non-Darwin platforms, and cgo-disabled builds use the existing CPU path.
On `amd64` and `arm64`, CPU work in a `metal` build still uses SIMD.

Build and test the optional path with:

```sh
go test -tags=metal ./...
```

Use `-tags=purego` to opt out of Metal and external SIMD wrappers. See the
[Metal design](docs/metal.md) for coherence, synchronization, fallback, and
troubleshooting details; the [SIMD design](docs/simd.md) for hybrid CPU
selection; and [GPU benchmark evidence](Benchmarks_gpu.md) for reproducible
end-to-end measurements.

The experimental [`gpu`](gpu) package offers explicit tensor allocation
(`Float32`, `Float16`, `BFloat16`, `Q8_0`, `Q4_0`, `Q4_1`), transfers, and
coalesced command scopes on macOS ARM64 with cgo and `-tags=metal`.
`Scope.MatMul` multiplies row-major `[M,K]` and `[K,N]` tensors, and
`Scope.MatMulRightTranspose` consumes weights stored as `[N,K]`. Both write
to a caller-allocated `[M,N]` tensor, with `M=1` for a single-row projection.
See the [fill example](gpu/example_test.go) for device selection, submission,
and readback.

`Scope.Add`, `Scope.Mul`, `Scope.SiLU`, and `Scope.SwiGLU` operate on tensors
with identical shapes on one logical device. Each fully writes a distinct,
caller-allocated destination. A later operation in the scope can read these
results before a single explicit submit and wait. The
[gate/up example](gpu/gate_up_example_metal_test.go) starts with normalized
input and reads back only the result of `SiLU(gate) * up`. `Scope.SwiGLU` can
perform those last two operations in one dispatch with a single destination.
The [full FFN example](gpu/ffn_scratch_test.go) feeds that destination into
the down projection in the same scope. The [Metal tests](gpu/ffn_metal_test.go)
show how to reuse uploaded weights, give each session its own input, output,
and scratch tensors, and read back only the completed down projection.

The [causal attention guide](docs/gpu-attention.md) composes RMSNorm, Q/K/V
projection, adjacent-pair rotation, grouped-query attention and the output
projection in one scope. Each caller-managed sequence can keep its KV cache
resident and publish staged rows only after a successful step.

`Scope.GatherRows` copies selected rows into a distinct device tensor. The
[output projection guide](docs/gpu-output-projection.md) shows how embedding
lookup and the final projection can share one resident weight and how to
download completed logits explicitly.

## Examples

Run the deterministic synthetic CNN classifier with:

```sh
go run ./examples/cnn
```

Run the deterministic synthetic RNN temporal-order classifier with:

```sh
go run ./examples/rnn
```

Run the deterministic mixed-length padded RNN classifier with:

```sh
go run ./examples/rnn_lengths
```

Run the XOR smoke test with:

```sh
go run ./examples/xor
```

Run the regression example with:

```sh
go run ./examples/regression
```

Run the multiclass classification example with:

```sh
go run ./examples/multiclass
```

Run the terminal-art classifier example with:

```sh
go run ./examples/heart
```

Run the toy code-generation example with:

```sh
go run ./examples/toycode
```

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

Testing policy, floating-point helpers, and the v1 numeric type decision are
documented in [docs/testing.md](docs/testing.md). Data loading, batching, and
splitting behavior is documented in [docs/data.md](docs/data.md). Classification
metric semantics are documented in [docs/metrics.md](docs/metrics.md).

Licensed under the [MIT License](LICENSE).
