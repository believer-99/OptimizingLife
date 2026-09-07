package algorithm

import (
	"cmp"
	"math"
	"slices"

	"github.com/believer-99/MTP/agent"
	"github.com/believer-99/MTP/config"
	"github.com/believer-99/MTP/problem"
)

type MemValueAgentPair struct {
	MemValue float64
	AgentID  int
}

func CalculateSharedCities(matsp *problem.MATSP, memValues [][]float64) map[int][]int {
	sharedCities := make(map[int][]int)
	if matsp == nil {
		return sharedCities
	}
	// Indicates which city is shared and to which agents is it shared between.
	// The key is the city number, and the value is a slice of agent IDs that share this city.

	for cityNum := 0; cityNum < matsp.NumCities; cityNum++ {
		// memValues[clusterNum][cityNum] contains the membership value of the city for each cluster (agent).
		clusterMemValues := make([]MemValueAgentPair, matsp.NumAgents)
		for clusterNum := 0; clusterNum < matsp.NumAgents; clusterNum++ {
			clusterMemValues[clusterNum] = MemValueAgentPair{
				MemValue: memValues[clusterNum][cityNum],
				AgentID:  clusterNum,
			}
		}
		slices.SortFunc(clusterMemValues, func(a, b MemValueAgentPair) int {
			return cmp.Compare(b.MemValue, a.MemValue) // Sort membership values in descending order
		})
		// Logic --> If the membership value of the next cluster is greater than or equal to 80% of the membership value of the current cluster,
		// then the city is shared between these two clusters.
		for clusterNum := 0; clusterNum < matsp.NumAgents-1; clusterNum++ {
			if clusterMemValues[clusterNum+1].MemValue >= 0.8*clusterMemValues[clusterNum].MemValue {
				if sharedCities[cityNum] == nil {
					sharedCities[cityNum] = make([]int, 0)
					// if condition is true, then the city is shared between the two clusters, so we add both cluster IDs (Agents) to the sharedCities map for this city.
					sharedCities[cityNum] = append(sharedCities[cityNum], clusterMemValues[clusterNum].AgentID)
				}
				sharedCities[cityNum] = append(sharedCities[cityNum], clusterMemValues[clusterNum+1].AgentID)
			}
		}
	}
	return sharedCities
}

func routeLengthForRoute(route []int, matsp *problem.MATSP) float64 {
	if len(route) <= 1 {
		return 0
	}

	length := 0.0
	for i := 0; i < len(route)-1; i++ {
		length += matsp.Distance[route[i]][route[i+1]]
	}
	return length
}

func removeCityFromRoute(route []int, city int) []int {
	result := make([]int, 0, len(route))
	for _, currentCity := range route {
		if currentCity != city {
			result = append(result, currentCity)
		}
	}
	return result
}

func insertCityIntoBestPosition(route []int, city int, matsp *problem.MATSP) []int {
	if len(route) == 0 {
		return []int{city}
	}

	var bestRoute []int
	bestCost := math.Inf(1)

	for i := 0; i <= len(route); i++ {
		candidate := make([]int, 0, len(route)+1)

		if i > 0 {
			candidate = append(candidate, route[:i]...)
		}
		candidate = append(candidate, city)
		if i < len(route) {
			candidate = append(candidate, route[i:]...)
		}

		cost := routeLengthForRoute(candidate, matsp)
		if cost < bestCost {
			bestCost = cost
			bestRoute = candidate
		}
	}

	return bestRoute
}

func CalculateNewAllocation(matsp *problem.MATSP, sharedCities map[int][]int, agents []*agent.Agent, CityAgentMap map[int]*agent.Agent, params *config.ACSParams) {
	agentMap := make(map[int]*agent.Agent, len(agents))
	for _, ag := range agents {
		agentMap[ag.AgentID] = ag
	}

	for cityNum, agentIDs := range sharedCities {
		// For each city that is shared between multiple agents, we need to decide which agent will be allocated this city.
		currentAgentAllocated := CityAgentMap[cityNum]
		currentRoute := append([]int(nil), currentAgentAllocated.BestRoute...)
		currentRouteWithoutCity := removeCityFromRoute(currentRoute, cityNum)
		currentRouteLengthWithoutCity := routeLengthForRoute(currentRouteWithoutCity, matsp)
		bestAgentForCity := currentAgentAllocated
		bestAgentLength := math.MaxFloat64 // to compare which agent gives least cost after adding the shared city to its route
		for _, agentID := range agentIDs {
			if agentID == currentAgentAllocated.AgentID {
				continue
			}
			// creating an Agent AgentID map to avoid nested loops and to reduce time complexity
			ag, exists := agentMap[agentID]
			if !exists {
				continue
			}

			candidateRoute := append([]int(nil), ag.BestRoute...)
			candidateRouteWithCity := insertCityIntoBestPosition(candidateRoute, cityNum, matsp)
			candidateRouteLengthWithCity := routeLengthForRoute(candidateRouteWithCity, matsp)

			// Compare the total cost change and check if this is the best agent for this city
			if currentRouteLengthWithoutCity+candidateRouteLengthWithCity <
				currentAgentAllocated.BestRouteLength+ag.BestRouteLength {
				if bestAgentLength > currentRouteLengthWithoutCity+candidateRouteLengthWithCity {
					bestAgentLength = currentRouteLengthWithoutCity + candidateRouteLengthWithCity // just a parameter to compare and decide which agent would suit the best
					bestAgentForCity = ag
				}
			}
		}
		if bestAgentForCity.AgentID == currentAgentAllocated.AgentID {
			continue
		}
		// After Finding the Best Agent for the shared city --> we update the allocations
		bestAgentForCity.AllocatedCities = append(bestAgentForCity.AllocatedCities, cityNum)
		bestAgentForCity.NumCitiesAllocated = len(bestAgentForCity.AllocatedCities)
		CityAgentMap[cityNum] = bestAgentForCity
		currentAgentAllocated.AllocatedCities = removeCityFromRoute(currentAgentAllocated.AllocatedCities, cityNum)
		currentAgentAllocated.NumCitiesAllocated = len(currentAgentAllocated.AllocatedCities)

		kappa := params.Kappa
		// Implicit Transfer of Pheromones (Bidirectional atm)
		currentAgentPheromoneMatrix := currentAgentAllocated.PheromoneMatrixPointer.PheromoneMatrix
		newAllocatedAgentPheromoneMatrix := bestAgentForCity.PheromoneMatrixPointer.PheromoneMatrix
		for AdjCity := 0; AdjCity < matsp.NumCities; AdjCity++ {
			if AdjCity == cityNum {
				continue
			}
			newAllocatedAgentPheromoneMatrix[cityNum][AdjCity] = kappa*newAllocatedAgentPheromoneMatrix[cityNum][AdjCity] + (1-kappa)*currentAgentPheromoneMatrix[cityNum][AdjCity]
			newAllocatedAgentPheromoneMatrix[AdjCity][cityNum] = kappa*newAllocatedAgentPheromoneMatrix[AdjCity][cityNum] + (1-kappa)*currentAgentPheromoneMatrix[AdjCity][cityNum]
		}
	}
}
