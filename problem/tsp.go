package problem

type TSP struct {
	Distance  [][]float64
	NumCities int
}

// To create a new TSP Problem
func NewTSP(dist [][]float64, numCities int) (tsp *TSP) {
	return &TSP{
		Distance:  dist,
		NumCities: numCities,
	}
}

// Distance getter function - pass by refernce
func (t *TSP) GetDistance(i, j int) float64 {
	return t.Distance[i][j]
}
