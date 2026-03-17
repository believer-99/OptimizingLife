package cmd

import (
	"fmt"

	"github.com/believer-99/MTP/algorithm"
	"github.com/believer-99/MTP/config"
	"github.com/believer-99/MTP/problem"
)

func main() {
	// configuring the paramaters according to the base paper
	params := config.NewACSParams(1.00, 3.00, 0.07, 0.06, 0.95, 30, 100) // numAnts and numIterations not explicitly mentioned in the paper
	tau0 := 0.1                                                          // random value of starting pheromone value taken - not mentioned in the paper
	// currently having input based dist matrix, will adapt to .csv file read in future
	var numCities int
	fmt.Println("Enter the number of cities: ")
	fmt.Scanf("%d", &numCities)
	fmt.Println("Enter the Distance Matrix: ")
	dist := make([][]float64, numCities)
	for i := range numCities {
		dist[i] = make([]float64, numCities)
		for j := range numCities {
			fmt.Scanf("%f", &dist[i][j])
		}
	}
	tsp := problem.NewTSP(dist, numCities)
	bestRoute, bestRouteLength := algorithm.SolveTSP(tsp, params, tau0)
	fmt.Printf(" The best Route Length: %f  \n", bestRouteLength)
	fmt.Println(" The best Route discovered: ")
	for city := range bestRoute {
		fmt.Printf("%d ->", &city)
	}
}
