package agent

import (
	"github.com/believer-99/MTP/config"
)

type Pheromone struct {
	PheromoneMatrix [][]float64
	Tau0            float64 // initial pheromone level
}

func NewPheromone(numCities int, tau0 float64) *Pheromone {
	pheromoneMatrix := make([][]float64, numCities)

	for i := range numCities {
		pheromoneMatrix[i] = make([]float64, numCities)
		for j := range numCities {
			pheromoneMatrix[i][j] = tau0
		}
	}
	// return a pointer Pheromone instance so that intialization happens before usage
	return &Pheromone{
		PheromoneMatrix: pheromoneMatrix,
		Tau0:            tau0,
	}
}

// local update after an ant traverses every edge
func (p *Pheromone) LocalUpdate(i int, j int, params *config.ACSParams) {
	p.PheromoneMatrix[i][j] = (1-params.Phi)*p.PheromoneMatrix[i][j] + p.Tau0
}

/*
	the edges not in best route would undergo evaporation

the edges in best route undergo evaporation + a small constant favourism
*/
func (p *Pheromone) GlobalUpdate(bestRoute []int, lenBestRoute float64, params *config.ACSParams, cityMap map[int]int) {
	numCities := len(p.PheromoneMatrix)
	for i := range numCities {
		for j := range numCities {
			p.PheromoneMatrix[i][j] = (1 - params.Rho) * p.PheromoneMatrix[i][j]
		}
	}
	// updating best route edges via the cityMap to account for the translation from 0-based local indexing to global indexing
	if len(bestRoute) == 0 {
		return
	}
	// constant favourism for bestRoute Edges!
	for i := 0; i < len(bestRoute)-1; i++ {
		city1 := cityMap[bestRoute[i]]
		city2 := cityMap[bestRoute[i+1]]
		p.PheromoneMatrix[city1][city2] += params.Rho * (1 / lenBestRoute)
	}
	// updating edge from last city to source
	p.PheromoneMatrix[cityMap[bestRoute[len(bestRoute)-1]]][cityMap[bestRoute[0]]] += params.Rho * (1 / lenBestRoute)
}
