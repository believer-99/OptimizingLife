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
	params := config.NewACSParams(1.00, 3.00, 0.07, 0.06, 0.95, 30, 100, 0.3) // numAnts and numIterations not explicitly mentioned in the paper
	tau0 := 0.1                                                               // random value of starting pheromone value taken - not mentioned in the paper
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

	centroids, memValues, err := algorithm.ClusterFCM(cityCoords, numAgents)
	if err != nil {
		fmt.Println("Unable to cluster cities:", err)
		return
	}
	matsp = problem.NewMATSP(dist, edgeWeightType, TSPName, numCities, numAgents)
	sharedCities := algorithm.CalculateSharedCities(matsp, memValues)
	clusters := algorithm.ClusterCitiesByCentroid(cityCoords, centroids)
	agents, cityMaps, CityAgentMap := algorithm.AgentClusterAllocation(clusters, numCities, tau0)
	fmt.Printf(" The Actual Best Solution: %f \n", actualBestSolution)
	fmt.Print("Please wait 	for the MATSP solver to solve the Problem! (This might take a while)")
	bestRoutes, bestRouteLength := algorithm.SolveMATSP(matsp, agents, cityMaps, params, tau0, sharedCities, CityAgentMap)
	fmt.Printf("The Best Solution found by MATSP Solver: %f \n", bestRouteLength)
	fmt.Printf("The Best Route: %v \n", bestRoutes)

}
