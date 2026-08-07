package agent

type Agent struct {
	AgentID            int
	NumCitiesAllocated int
	AllocatedCities    []int
	BestRoute          []int
	BestRouteLength    float64
}

func NewAgent(AgentID int, numCities int, allocatedCities []int) Agent {
	return Agent{
		AgentID:            AgentID,
		NumCitiesAllocated: numCities,
		AllocatedCities:    allocatedCities,
		BestRoute:          make([]int, 0),
		BestRouteLength:    0,
	}
}
