package agent

type Agent struct {
	AgentID                int
	NumCitiesAllocated     int
	AllocatedCities        []int
	PheromoneMatrixPointer *Pheromone
	BestRoute              []int
	BestRouteLength        float64
}

func NewAgent(AgentID int, numCities int, allocatedCities []int, P *Pheromone) *Agent {
	return &Agent{
		AgentID:                AgentID,
		NumCitiesAllocated:     numCities,
		AllocatedCities:        allocatedCities,
		BestRoute:              make([]int, 0),
		BestRouteLength:        0,
		PheromoneMatrixPointer: P,
	}
}
