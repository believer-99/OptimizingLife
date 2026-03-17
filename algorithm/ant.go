package algorithm

import (
	"math"
	"math/rand"

	"github.com/believer-99/MTP/config"
	"github.com/believer-99/MTP/heuristics"
	"github.com/believer-99/MTP/problem"
)

type Ant struct {
	Route       []int
	RouteLength float64
	Visited     []bool
}

func NewAnt(numCities int) *Ant {
	route := make([]int, 0)
	routeLength := 0.0
	visited := make([]bool, numCities)

	return &Ant{
		Route:       route,
		RouteLength: routeLength,
		Visited:     visited,
	}
}

func (a *Ant) MakeRoute(startCity int, tsp *problem.TSP, p *Pheromone, params *config.ACSParams) (routeLength float64, route []int) {
	currCity := startCity
	nextCity := startCity
	numCities := tsp.NumCities
	a.Route = append(a.Route, startCity)
	for i := range numCities {
		a.Visited[i] = false // no city visited yet
	}
	for !a.Visited[startCity] {
		q := rand.Float64()
		// move towards convergence
		if q <= params.Q0 {

			// maxIdx is the city for which the value (pheromone at edge * distance heuristic) is the maximum
			nextCity, _ = a.computeNextCity(currCity, numCities, tsp, p, params)
		} else {
			// explore more probabilistically
			// estimating Next city using roulette wheel selection
			_, probCity := a.computeNextCity(currCity, numCities, tsp, p, params)

			r := rand.Float64() // random number for roulette wheel selection
			cnt := 0.0
			for i := range numCities {
				cnt += (probCity[i])
				// when r lies in range of the probCity - we select that city
				if cnt > r {
					nextCity = i
					break
				}
			}
		}
		// update all parameters once the nextCity is finalised - the path, pathlength, and update the currentcity
		a.RouteLength += tsp.GetDistance(currCity, nextCity)
		a.Visited[nextCity] = false
		a.Route = append(a.Route, nextCity)
		currCity = nextCity
	}
	return a.RouteLength, a.Route
}

func (a *Ant) computeNextCity(currentCity int, numCities int, tsp *problem.TSP, p *Pheromone, params *config.ACSParams) (int, []float64) {
	maxCity := 0
	maxVal := 0.0      // to compute argmax (pheromone * distance heuristic)
	sumProbCity := 0.0 // to compute probability of each city to be the next city
	val := make([]float64, numCities)
	probCity := make([]float64, numCities)
	for i := 0; i < numCities && i != currentCity; i++ {
		val[i] = math.Pow(p.PheromoneMatrix[currentCity][i], params.Alpha) * math.Pow(heuristics.GetEta(tsp, currentCity, i), params.Beta)
		if val[i] > maxVal {
			maxVal = val[i]
			maxCity = i
		}
		sumProbCity += val[i]
	}
	for i := 0; i < numCities; i++ {
		probCity[i] = val[i] / sumProbCity
	}
	return maxCity, probCity
}
