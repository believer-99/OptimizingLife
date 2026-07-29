package main

import (
	"fmt"

	"github.com/believer-99/MTP/algorithm"
	"github.com/believer-99/MTP/config"
	readDatset "github.com/believer-99/MTP/dataset/readDataset"
	"github.com/believer-99/MTP/problem"
)

func main() {
	// configuring the paramaters according to the base paper
	params := config.NewACSParams(1.00, 3.00, 0.07, 0.06, 0.95, 30, 100) // numAnts and numIterations not explicitly mentioned in the paper
	tau0 := 0.1                                                          // random value of starting pheromone value taken - not mentioned in the paper
	// currently having input based dist matrix and .csv both for convenience --> later would shift just to .csv
	var numCities, choice int
	var dist [][]float64
	var tsp *problem.TSP
	fmt.Println("Enter 1 for manual input, \n 2 for reading data from TSPLIB dataset")
	fmt.Scan(&choice)
	switch choice {
	case 1:
		{
			fmt.Println("Enter the number of cities: ")
			fmt.Scanf("%d", &numCities)
			fmt.Println("Enter the Distance Matrix: ")
			dist = make([][]float64, numCities)
			for i := range numCities {
				dist[i] = make([]float64, numCities)
				for j := range numCities {
					fmt.Scanf("%f", &dist[i][j])
				}
			}
			tsp = problem.NewTSP(dist, "EUC_2D", "manual", numCities)
		}
	case 2:
		{
			var instanceName, edgeWeightType, TSPName string
			var actualBestSolution float64
			var err error
			fmt.Println("Enter the instance Name: ")
			fmt.Scan(&instanceName)
			dist, edgeWeightType, numCities, TSPName, actualBestSolution, err = readDatset.ParseOneTSPInstance(instanceName)
			if err != nil {
				fmt.Println(err)
			}
			tsp = problem.NewTSP(dist, edgeWeightType, TSPName, numCities)
			fmt.Printf(" The Actual Best Solution: %f \n", actualBestSolution)
		}
	}
	fmt.Print("Please wait till the TSP solver solves the Problem :)")
	bestRoute, bestRouteLength := algorithm.SolveTSP(tsp, params, tau0)
	fmt.Printf(" The number of cities: %d \n best Route Length by Solver: %f  \n", numCities, bestRouteLength)
	// fmt.Println(" The best Route discovered: ")
	// for _, city := range bestRoute {
	// 	fmt.Printf("%d ->", city)
	// }
	// // Print the return edge to starting city
	// if len(bestRoute) > 0 {
	// 	fmt.Printf("%d", bestRoute[0])
	// }
}
