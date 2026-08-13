package algorithm

import (
	"math"
	"math/rand"

	"github.com/believer-99/MTP/agent"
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

func (a *Ant) MakeRoute(startCity int, tsp *problem.TSP, p *agent.Pheromone, params *config.ACSParams, cityMap map[int]int) (routeLength float64, route []int) {
	currCity := startCity
	nextCity := startCity
	numCities := tsp.NumCities
	a.Route = append(a.Route, startCity)
	a.Visited[startCity] = true // mark start city as visited initially
	visitedCount := 1           // track number of visited cities
	for i := range numCities {
		if i != startCity {
			a.Visited[i] = false // mark other cities as not visited
		}
	}
	for visitedCount < numCities {
		q := rand.Float64()
		// move towards convergence
		if q <= params.Q0 {

			// maxIdx is the city for which the value (pheromone at edge * distance heuristic) is the maximum
			nextCity, _ = a.computeNextCity(currCity, numCities, tsp, p, params, cityMap)
		} else {
			// explore more probabilistically
			// estimating Next city using roulette wheel selection
			_, probCity := a.computeNextCity(currCity, numCities, tsp, p, params, cityMap)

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
		a.Visited[nextCity] = true
		a.Route = append(a.Route, nextCity)
		visitedCount++
		currCity = nextCity
	}
	// Add the distance from last city back to starting city to complete the tour
	a.RouteLength += tsp.GetDistance(currCity, startCity)
	return a.RouteLength, a.Route
}

func (a *Ant) computeNextCity(currentCity int, numCities int, tsp *problem.TSP, p *agent.Pheromone, params *config.ACSParams, cityMap map[int]int) (int, []float64) {
	maxCity := 0
	maxVal := 0.0      // to compute argmax (pheromone * distance heuristic)
	sumProbCity := 0.0 // to compute probability of each city to be the next city
	val := make([]float64, numCities)
	probCity := make([]float64, numCities)
	for i := 0; i < numCities; i++ {
		if i == currentCity || a.Visited[i] {
			continue
		}
		val[i] = math.Pow(p.PheromoneMatrix[cityMap[currentCity]][cityMap[i]], params.Alpha) * math.Pow(heuristics.GetEta(tsp, currentCity, i), params.Beta)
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
