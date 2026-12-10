package optimizer

import "github.com/GopherML/neuralnetwork/matrix"

type adamState struct {
	firstMoment  *matrix.Matrix
	secondMoment *matrix.Matrix
	step         int
}
