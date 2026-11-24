package agent

type Agent struct {
	AgentID                int
	NumCitiesAllocated     int
	AllocatedCities        []int
	Tau0                   float64
	PheromoneMatrixPointer *Pheromone
	BestRoute              []int
	BestRouteLength        float64
}

func NewAgent(AgentID int, numCities int, allocatedCities []int, tau0 float64, P *Pheromone) *Agent {
	return &Agent{
		AgentID:                AgentID,
		NumCitiesAllocated:     numCities,
		AllocatedCities:        allocatedCities,
		Tau0:                   tau0,
		BestRoute:              make([]int, 0),
		BestRouteLength:        0,
		PheromoneMatrixPointer: P,
	}
}
