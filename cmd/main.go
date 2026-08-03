package main

import (
	"fmt"

	"github.com/believer-99/MTP/agent"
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
	var numCities int
	var dist [][]float64
	var matsp *problem.MATSP
	var instanceName, edgeWeightType, TSPName string
	var actualBestSolution float64
	var err error
	var cityCoords []readDatset.CoordPair
	fmt.Println("Enter the instance Name: ")
	fmt.Scan(&instanceName)
	dist, cityCoords, edgeWeightType, numCities, TSPName, actualBestSolution, err = readDatset.ParseOneTSPInstance(instanceName)
	if err != nil {
		fmt.Println(err)
	}
	var numAgents int
	fmt.Println("Enter the number of agents: ")
	fmt.Scan(&numAgents)

	centroids, _, err := algorithm.ClusterFCM(cityCoords, numAgents)
	if err != nil {
		fmt.Println("Unable to cluster cities:", err)
		return
	}
	matsp = problem.NewMATSP(dist, edgeWeightType, TSPName, numCities, numAgents)
	clusters := algorithm.ClusterCitiesByCentroid(cityCoords, centroids)
	agents, cityMaps := agent.AgentClusterAllocation(clusters)
	fmt.Printf(" The Actual Best Solution: %f \n", actualBestSolution)
	fmt.Print("Please wait till the TSP solver solves the Problem!")
	bestRoutes, bestRouteLength := algorithm.SolveMATSP(matsp, agents, cityMaps, params, tau0)
	fmt.Printf("The Best Solution found by MATSP Solver: %f \n", bestRouteLength)
	fmt.Printf("The Best Route: %v \n", bestRoutes)

}
