package agent

type Agent struct {
	NumCitiesAllocated int
	AllocatedCities    []int
	BestRoute          []int
	BestRouteLength    float64
}

func NewAgent() *Agent {
	return &Agent{
		NumCitiesAllocated: 0,
		AllocatedCities:    make([]int, 0),
		BestRoute:          make([]int, 0),
		BestRouteLength:    0,
	}
}
