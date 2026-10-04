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

type AgentPair struct {
	Agent1ID int
	Agent2ID int
}

func CalculateSharedCities(matsp *problem.MATSP, memValues [][]float64) (map[int][]int, map[AgentPair][]int) {
	sharedCities := make(map[int][]int)
	if matsp == nil {
		return sharedCities, nil
	}

	// A map to store all the cities shared between 2 particular agents
	sharedCitiesBetween2Agents := make(map[AgentPair][]int)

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
		// Logic --> If the membership value of the any cluster is greater than or equal to 80% of the membership value of the cluster with highest membership value,
		// then the city is shared between all these clusters.
		for clusterNum := 1; clusterNum < matsp.NumAgents; clusterNum++ {
			if clusterMemValues[clusterNum].MemValue >= 0.8*clusterMemValues[0].MemValue {
				if sharedCities[cityNum] == nil {
					sharedCities[cityNum] = make([]int, 0)
					sharedCities[cityNum] = append(sharedCities[cityNum], clusterMemValues[0].AgentID)
				}
				// if condition is true, then the city is shared between the two clusters, so we add this cluster ID (Agent) to the sharedCities map for this city.
				sharedCities[cityNum] = append(sharedCities[cityNum], clusterMemValues[clusterNum].AgentID)
				// Updating the map for shared cities between any 2 agents
				for cl_num := clusterNum; cl_num >= 1; cl_num-- {
					agenti := clusterMemValues[clusterNum].AgentID
					agentj := clusterMemValues[cl_num-1].AgentID
					sharedCitiesBetween2Agents[AgentPair{Agent1ID: agenti, Agent2ID: agentj}] = append(sharedCitiesBetween2Agents[AgentPair{Agent1ID: agenti, Agent2ID: agentj}], cityNum)
					sharedCitiesBetween2Agents[AgentPair{Agent1ID: agentj, Agent2ID: agenti}] = append(sharedCitiesBetween2Agents[AgentPair{Agent1ID: agentj, Agent2ID: agenti}], cityNum)
				}
			} else {
				break
			}
		}
	}
	return sharedCities, sharedCitiesBetween2Agents
}

func routeLengthForRoute(route []int, matsp *problem.MATSP) float64 {
	if len(route) <= 1 {
		return 0
	}

	length := 0.0
	for i := 0; i < len(route)-1; i++ {
		length += matsp.Distance[route[i]][route[i+1]]
	}
	// Add distance from last city back to the first city to complete the tour
	length += matsp.Distance[route[len(route)-1]][route[0]]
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

func CalculateNewAllocation(matsp *problem.MATSP, sharedCities map[int][]int, agents []*agent.Agent, CityAgentMap map[int]*agent.Agent, params *config.ACSParams, sharedCitiesBetween2Agents map[AgentPair][]int) (bool, int, int, []int, float64) {
	agentMap := make(map[int]*agent.Agent, len(agents))
	for _, ag := range agents {
		agentMap[ag.AgentID] = ag
	}
	var bestCityTransferrable int = -1
	bestCityTransferMetric := math.MaxFloat64
	var bestCurrentAgent, bestNewAgent *agent.Agent
	var bestNewAgentUpdatedRoute []int
	bestNewAgentUpdatedRouteLength := math.MaxFloat64
	var bestCurrentAgentUpdatedRoute []int
	bestCurrentAgentUpdatedRouteLength := math.MaxFloat64
	for cityNum, agentIDs := range sharedCities {
		// For each city that is shared between multiple agents, we need to decide which agent will be allocated this city.
		currentAgentAllocated := CityAgentMap[cityNum]
		currentRoute := append([]int(nil), currentAgentAllocated.BestRoute...)
		currentRouteWithoutCity := removeCityFromRoute(currentRoute, cityNum)
		currentRouteLengthWithoutCity := routeLengthForRoute(currentRouteWithoutCity, matsp)
		bestAgentForCity := currentAgentAllocated
		bestAgentLength := math.MaxFloat64 // to compare which agent gives least cost after adding the shared city to its route

		var bestNewRoute []int
		var bestNewRouteLength float64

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
					// Updating bestRoute for the best Agent since this will affect the further iterations
					bestNewRoute = candidateRouteWithCity
					bestNewRouteLength = candidateRouteLengthWithCity
				}
			}
		}
		if bestAgentForCity.AgentID == currentAgentAllocated.AgentID {
			continue
		}
		if bestAgentLength < bestCityTransferMetric {
			bestCityTransferMetric = bestAgentLength
			bestCityTransferrable = cityNum
			bestCurrentAgent = currentAgentAllocated
			bestNewAgent = bestAgentForCity
			bestCurrentAgentUpdatedRoute = currentRouteWithoutCity
			bestCurrentAgentUpdatedRouteLength = currentRouteLengthWithoutCity
			bestNewAgentUpdatedRoute = bestNewRoute
			bestNewAgentUpdatedRouteLength = bestNewRouteLength
		}
	}

	if bestCityTransferrable == -1 {
		return false, -1, -1, nil, -1 // No transfer happened
	}

	// After Finding the Best Agent for the best shared city --> we update the allocations
	bestNewAgent.AllocatedCities = append(bestNewAgent.AllocatedCities, bestCityTransferrable)
	bestNewAgent.NumCitiesAllocated = len(bestNewAgent.AllocatedCities)
	bestNewAgent.BestRoute = bestNewAgentUpdatedRoute
	bestNewAgent.BestRouteLength = bestNewAgentUpdatedRouteLength
	CityAgentMap[bestCityTransferrable] = bestNewAgent

	bestCurrentAgent.AllocatedCities = removeCityFromRoute(bestCurrentAgent.AllocatedCities, bestCityTransferrable)
	bestCurrentAgent.NumCitiesAllocated = len(bestCurrentAgent.AllocatedCities)
	// Updating the bestRoute for the Current Allocated Agent since this will affect the further iterations
	bestCurrentAgent.BestRoute = bestCurrentAgentUpdatedRoute
	bestCurrentAgent.BestRouteLength = bestCurrentAgentUpdatedRouteLength

	kappa := params.Kappa
	// Implicit Transfer of Pheromones (Bidirectional atm)
	currentAgentPheromoneMatrix := bestCurrentAgent.PheromoneMatrixPointer.PheromoneMatrix
	newAllocatedAgentPheromoneMatrix := bestNewAgent.PheromoneMatrixPointer.PheromoneMatrix

	// Explicit Transfer of pheromones of all the shared cities existing between Current Allocated Agent and the New Allocated Agent
	sharedCitiesForAgents := sharedCitiesBetween2Agents[AgentPair{Agent1ID: bestCurrentAgent.AgentID, Agent2ID: bestNewAgent.AgentID}]
	for _, sharedCity1 := range sharedCitiesForAgents {
		for _, sharedCity2 := range sharedCitiesForAgents {
			if sharedCity1 != sharedCity2 {
				newAllocatedAgentPheromoneMatrix[sharedCity1][sharedCity2] = kappa*newAllocatedAgentPheromoneMatrix[sharedCity1][sharedCity2] + (1-kappa)*currentAgentPheromoneMatrix[sharedCity1][sharedCity2]
			}
		}
	}

	// Increase the pheromone values of all edges in the best new agent's route
	rho := params.Rho
	deltaPheromone := rho * (1.0 / bestNewAgentUpdatedRouteLength)
	route := bestNewAgentUpdatedRoute
	if len(route) > 1 {
		for i := 0; i < len(route)-1; i++ {
			city1, city2 := route[i], route[i+1]
			newAllocatedAgentPheromoneMatrix[city1][city2] += deltaPheromone
			newAllocatedAgentPheromoneMatrix[city2][city1] += deltaPheromone
		}
		city1, city2 := route[len(route)-1], route[0]
		newAllocatedAgentPheromoneMatrix[city1][city2] += deltaPheromone
		newAllocatedAgentPheromoneMatrix[city2][city1] += deltaPheromone
	}

	return true, bestCityTransferrable, bestNewAgent.AgentID, bestNewAgentUpdatedRoute, bestNewAgentUpdatedRouteLength
}
