package problem

type MATSP struct {
	Distance       [][]float64
	EdgeWeightType string
	Name           string
	NumCities      int
	NumAgents      int
}

func NewMATSP(dist [][]float64, edgeWeightType string, name string, numCities int, numAgents int) (matsp *MATSP) {
	return &MATSP{
		Distance:       dist,
		EdgeWeightType: edgeWeightType,
		Name:           name,
		NumCities:      numCities,
		NumAgents:      numAgents,
	}
}
