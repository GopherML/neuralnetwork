package model

import "github.com/GopherML/neuralnetwork/optimizer"

type parameterProvider interface {
	Parameters() (parameters []*optimizer.Parameter)
}
