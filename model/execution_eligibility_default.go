//go:build !darwin || !cgo || !metal || purego

package model

import (
	"github.com/GopherML/neuralnetwork/layer"
	"github.com/GopherML/neuralnetwork/matrix"
)

func deviceExecutionEligible(
	[]layer.Layer,
	*matrix.Matrix,
) (eligible bool) {
	return false
}
