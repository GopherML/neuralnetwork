package model

import "github.com/GopherML/neuralnetwork/optimizer"

type parameterAppender interface {
	AppendParameters(parameters []*optimizer.Parameter) (out []*optimizer.Parameter)
}
