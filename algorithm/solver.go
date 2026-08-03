package algorithm

import (
	"math"
	"math/rand"

	"github.com/believer-99/MTP/config"
	"github.com/believer-99/MTP/problem"
)

// controller of the Single TSP algorithm - create ants, run iterations, track best solutions, apply global update
func SolveTSP(tsp *problem.TSP, params *config.ACSParams, tau0 float64) (bestRoute []int, bestRouteLength float64) {
	bestRoute = make([]int, 0)
	bestRouteLength = math.MaxFloat64 // intially giving a large value to bestLength so that min operation can be successfully performed
	numAnts := params.NumAnts
	numIterations := params.NumIterations
	numCities := tsp.NumCities
	p := NewPheromone(numCities, tau0) // initialize fresh pheromone matrix for the TSP

	for iteration := 1; iteration <= numIterations; iteration++ {
		for ant := 1; ant <= numAnts; ant++ {
			a := NewAnt(numCities)
			startCity := rand.Intn(numCities) // choose a random start city for every ant - 0 to numCities - 1
			routeLength, route := a.MakeRoute(startCity, tsp, p, params)
			if routeLength < bestRouteLength {
				bestRouteLength = routeLength
				bestRoute = route
			}
		}
		// applying global update after every iteration
		p.GlobalUpdate(bestRoute, bestRouteLength, params)
	}
	return bestRoute, bestRouteLength
}
