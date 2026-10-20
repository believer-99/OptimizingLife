package algorithm

import (
	"cmp"
	"container/heap"
	"math"
	"slices"
	"sort"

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

func CalculateNewAllocation(matsp *problem.MATSP, sharedCities map[int][]int, agents []*agent.Agent, CityAgentMap map[int]*agent.Agent, params *config.ACSParams, distIndex *DistanceIndex) {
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
	var bestCurrentAgentRouteLengthDifferenceNorm float64
	var bestNewAgentRouteLengthDifferenceNorm float64
	var bestCurrentAgentCityDirection map[int]int

	for cityNum, agentIDs := range sharedCities {

		currentAgentCityDirection := make(map[int]int)

		// For each city that is shared between multiple agents, we need to decide which agent will be allocated this city.
		currentAgentAllocated := CityAgentMap[cityNum]
		currentRoute := append([]int(nil), currentAgentAllocated.BestRoute...)

		// checking the edge direction for the shared city in the current cluster --> before sharedCity is 0 and after sharedCity is 1
		var direction int = 0
		for _, city := range currentRoute {
			if city == cityNum {
				direction = 1
			} else {
				currentAgentCityDirection[city] = direction
			}
		}

		currentRouteWithoutCity := removeCityFromRoute(currentRoute, cityNum)
		currentRouteLengthWithoutCity := routeLengthForRoute(currentRouteWithoutCity, matsp)
		bestAgentForCity := currentAgentAllocated
		bestAgentLength := math.MaxFloat64 // to compare which agent gives least cost after adding the shared city to its route

		// calculate x - xprime
		currentAgentRouteLengthDifference := currentAgentAllocated.BestRouteLength - currentRouteLengthWithoutCity

		bestAgentRouteLengthDifference := currentAgentRouteLengthDifference
		bestAgentRouteLengthWithCity := currentAgentAllocated.BestRouteLength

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
					bestAgentRouteLengthWithCity = candidateRouteLengthWithCity
					// Updating bestRoute for the best Agent since this will affect the further iterations
					bestNewRoute = candidateRouteWithCity
					bestNewRouteLength = candidateRouteLengthWithCity
				}
			}
		}
		if bestAgentForCity.AgentID == currentAgentAllocated.AgentID {
			continue
		}

		//calculate yprime - y
		bestAgentRouteLengthDifference = bestAgentRouteLengthWithCity - bestAgentForCity.BestRouteLength

		totalDifference := currentAgentRouteLengthDifference + bestAgentRouteLengthDifference
		var currentAgentRouteLengthDifferenceNorm, bestAgentRouteLengthDifferenceNorm float64
		if totalDifference == 0 {
			currentAgentRouteLengthDifferenceNorm = 0.5
			bestAgentRouteLengthDifferenceNorm = 0.5
		} else {
			// calculating (x-xprime)norm
			currentAgentRouteLengthDifferenceNorm = currentAgentRouteLengthDifference / totalDifference
			// calculating (yprime-y)norm
			bestAgentRouteLengthDifferenceNorm = bestAgentRouteLengthDifference / totalDifference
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
			bestCurrentAgentRouteLengthDifferenceNorm = currentAgentRouteLengthDifferenceNorm
			bestNewAgentRouteLengthDifferenceNorm = bestAgentRouteLengthDifferenceNorm
			bestCurrentAgentCityDirection = currentAgentCityDirection
		}
	}

	if bestCityTransferrable == -1 {
		return // No transfer happened
	}

	// After Finding the Best Agent for the best shared city --> we update the allocations
	bestNewAgent.AllocatedCities = append(bestNewAgent.AllocatedCities, bestCityTransferrable)
	bestNewAgent.NumCitiesAllocated = len(bestNewAgent.AllocatedCities)
	bestNewAgent.BestRoute = bestNewAgentUpdatedRoute
	bestNewAgent.BestRouteLength = bestNewAgentUpdatedRouteLength
	CityAgentMap[bestCityTransferrable] = bestNewAgent

	newAgentCityDirection := make(map[int]int)
	// checking edge direction for the new (best) agent wrt the sharedCity --> after sharedCity is 1
	direction := 0
	for _, city := range bestNewAgent.BestRoute {
		if city == bestCityTransferrable {
			direction = 1
		} else {
			newAgentCityDirection[city] = direction
		}
	}

	bestCurrentAgent.AllocatedCities = removeCityFromRoute(bestCurrentAgent.AllocatedCities, bestCityTransferrable)
	bestCurrentAgent.NumCitiesAllocated = len(bestCurrentAgent.AllocatedCities)
	// Updating the bestRoute for the Current Allocated Agent since this will affect the further iterations
	bestCurrentAgent.BestRoute = bestCurrentAgentUpdatedRoute
	bestCurrentAgent.BestRouteLength = bestCurrentAgentUpdatedRouteLength

	// Remove the new City from the DistanceIndex for the current Allocated Agent
	// This must happen BEFORE explicitPheromoneTransfer so cloneHeap correctly ignores it.
	distIndex.Allocated[bestCurrentAgent.AgentID][bestCityTransferrable] = false

	explicitPheromoneTransfer(distIndex, bestCurrentAgent, bestNewAgent, bestCityTransferrable, bestNewAgentRouteLengthDifferenceNorm, bestCurrentAgentRouteLengthDifferenceNorm, bestCurrentAgentCityDirection, newAgentCityDirection)

	rho := params.Rho
	deltaPheromone := rho * (1.0 / bestNewAgentUpdatedRouteLength)
	route := bestNewAgentUpdatedRoute
	if len(route) > 1 {
		for i := 0; i < len(route)-1; i++ {
			city1, city2 := route[i], route[i+1]
			bestNewAgent.PheromoneMatrixPointer.PheromoneMatrix[city1][city2] += deltaPheromone
			bestNewAgent.PheromoneMatrixPointer.PheromoneMatrix[city2][city1] += deltaPheromone
		}
		city1, city2 := route[len(route)-1], route[0]
		bestNewAgent.PheromoneMatrixPointer.PheromoneMatrix[city1][city2] += deltaPheromone
		bestNewAgent.PheromoneMatrixPointer.PheromoneMatrix[city2][city1] += deltaPheromone
	}

	// Now We need to Update the DistanceIndex after the Pheromone Transfer is completed
	// Add the new City to the DistanceIndex for the new Allocated Agent
	distIndex.Allocated[bestNewAgent.AgentID][bestCityTransferrable] = true
	// push the new incoming city into the heaps of the new Agent since its now a part of its allocated cities
	for city := 0; city < matsp.NumCities; city++ {
		heap.Push(distIndex.Heaps[bestNewAgent.AgentID][city], DistanceEntry{
			CityID:   bestCityTransferrable, // sharedCity
			Distance: matsp.Distance[city][bestCityTransferrable],
		})
	}
}

func explicitPheromoneTransfer(distIndex *DistanceIndex, currentAgent, newAgent *agent.Agent, sharedCity int, bestAgentRouteLengthDifferenceNorm, currentAgentRouteLengthDifferenceNorm float64, currentAgentCityDirection, newAgentCityDirection map[int]int) {
	currentAgentHeap := distIndex.Heaps[currentAgent.AgentID][sharedCity]
	newAgentHeap := distIndex.Heaps[newAgent.AgentID][sharedCity]

	tempCurrentAgentHeap := cloneHeap(currentAgentHeap, distIndex, currentAgent)
	tempNewAgentHeap := cloneHeap(newAgentHeap, distIndex, newAgent)

	// Get sorted lists of cities for both agents based on distance
	currentAgentSortedCities := getSortedCityDistFromHeap(tempCurrentAgentHeap, currentAgent.AgentID, distIndex)
	newAgentSortedCities := getSortedCityDistFromHeap(tempNewAgentHeap, newAgent.AgentID, distIndex)

	if len(currentAgentSortedCities) != len(newAgentSortedCities) {
		var agentVirtualClusters []VirtualCluster
		//Perform clustering based on distance and create virtual clusters to enable same length of clusters for both agents
		// cluster the longer one into (the length of the smaller one) clusters
		if len(currentAgentSortedCities) > len(newAgentSortedCities) {
			agentVirtualClusters = clusterByDistance(currentAgentSortedCities, len(newAgentSortedCities))
			performPheromoneTransfer(newAgent, currentAgent, sharedCity, agentVirtualClusters, newAgentSortedCities, true, bestAgentRouteLengthDifferenceNorm, currentAgentRouteLengthDifferenceNorm, currentAgentCityDirection, newAgentCityDirection)
		} else {
			agentVirtualClusters = clusterByDistance(newAgentSortedCities, len(currentAgentSortedCities))
			performPheromoneTransfer(currentAgent, newAgent, sharedCity, agentVirtualClusters, currentAgentSortedCities, false, bestAgentRouteLengthDifferenceNorm, currentAgentRouteLengthDifferenceNorm, currentAgentCityDirection, newAgentCityDirection)
		}
	} else {
		for i := 0; i < len(currentAgentSortedCities); i++ {
			currentAgentCity := currentAgentSortedCities[i].CityID
			newAgentCity := newAgentSortedCities[i].CityID

			currentDir := currentAgentCityDirection[currentAgentCity]
			newDir := newAgentCityDirection[newAgentCity]

			if currentDir == newDir {
				newAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newAgentCity] = newAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newAgentCity]*bestAgentRouteLengthDifferenceNorm + currentAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][currentAgentCity]*currentAgentRouteLengthDifferenceNorm
				newAgent.PheromoneMatrixPointer.PheromoneMatrix[newAgentCity][sharedCity] = newAgent.PheromoneMatrixPointer.PheromoneMatrix[newAgentCity][sharedCity]*bestAgentRouteLengthDifferenceNorm + currentAgent.PheromoneMatrixPointer.PheromoneMatrix[currentAgentCity][sharedCity]*currentAgentRouteLengthDifferenceNorm

				currentAgent.PheromoneMatrixPointer.PheromoneMatrix[currentAgentCity][sharedCity] = currentAgent.PheromoneMatrixPointer.PheromoneMatrix[currentAgentCity][sharedCity]*bestAgentRouteLengthDifferenceNorm + newAgent.PheromoneMatrixPointer.PheromoneMatrix[newAgentCity][sharedCity]*currentAgentRouteLengthDifferenceNorm
				currentAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][currentAgentCity] = currentAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][currentAgentCity]*bestAgentRouteLengthDifferenceNorm + newAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newAgentCity]*currentAgentRouteLengthDifferenceNorm
			} else {
				newAgent.PheromoneMatrixPointer.PheromoneMatrix[newAgentCity][sharedCity] = newAgent.PheromoneMatrixPointer.PheromoneMatrix[newAgentCity][sharedCity]*bestAgentRouteLengthDifferenceNorm + currentAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][currentAgentCity]*currentAgentRouteLengthDifferenceNorm
				newAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newAgentCity] = newAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newAgentCity]*bestAgentRouteLengthDifferenceNorm + currentAgent.PheromoneMatrixPointer.PheromoneMatrix[currentAgentCity][sharedCity]*currentAgentRouteLengthDifferenceNorm

				currentAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][currentAgentCity] = currentAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][currentAgentCity]*bestAgentRouteLengthDifferenceNorm + newAgent.PheromoneMatrixPointer.PheromoneMatrix[newAgentCity][sharedCity]*currentAgentRouteLengthDifferenceNorm
				currentAgent.PheromoneMatrixPointer.PheromoneMatrix[currentAgentCity][sharedCity] = currentAgent.PheromoneMatrixPointer.PheromoneMatrix[currentAgentCity][sharedCity]*bestAgentRouteLengthDifferenceNorm + newAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newAgentCity]*currentAgentRouteLengthDifferenceNorm
			}
		}
	}
}

// helper function to clone the heap and lazy delete unallocated entries
func cloneHeap(original *MinHeap, distIndex *DistanceIndex, agent *agent.Agent) *MinHeap {
	cloned := make(MinHeap, 0, len(*original))
	cleaned := make(MinHeap, 0, len(*original))

	for i := 0; i < len(*original); i++ {
		if distIndex.Allocated[agent.AgentID][(*original)[i].CityID] {
			cloned = append(cloned, (*original)[i])
			cleaned = append(cleaned, (*original)[i])
		}
	}

	// update original to remove unallocated entries and re-establish heap invariants
	*original = cleaned
	heap.Init(original)

	heap.Init(&cloned)
	return &cloned
}

func getSortedCityDistFromHeap(temp *MinHeap, agentID int, idx *DistanceIndex) []DistanceEntry {
	result := make([]DistanceEntry, 0)
	for temp.Len() > 0 {
		entry := heap.Pop(temp).(DistanceEntry)
		if idx.Allocated[agentID][entry.CityID] {
			result = append(result, entry)
		}
	}
	return result
}

// Virtual Cluster for handling the pheromone Transfer between clusters of uneven size
type VirtualCluster struct {
	Entries []DistanceEntry
}

// Distance based clustering to make virtual clusters and do the pheromone transfer
func clusterByDistance(
	entries []DistanceEntry,
	numClusters int,
) []VirtualCluster {

	n := len(entries)

	if n == 0 || numClusters <= 0 {
		return nil
	}

	if numClusters >= n {
		clusters := make([]VirtualCluster, n)

		for i, entry := range entries {
			clusters[i] = VirtualCluster{
				Entries: []DistanceEntry{entry},
			}
		}

		return clusters
	}

	// Store (gap, index) --> gap is the difference between distance of consecutive cities in sorted order
	type Gap struct {
		Value float64
		Index int
	}

	gaps := make([]Gap, 0, n-1)

	for i := 0; i < n-1; i++ {
		gaps = append(gaps, Gap{
			Value: entries[i+1].Distance - entries[i].Distance,
			Index: i,
		})
	}

	// Sort gaps in descending order.
	sort.Slice(gaps, func(i, j int) bool {
		return gaps[i].Value > gaps[j].Value
	})

	// Select M-1 largest gaps.
	boundaries := make([]int, numClusters-1)

	for i := 0; i < numClusters-1; i++ {
		boundaries[i] = gaps[i].Index
	}

	// Boundaries need to be in increasing order.
	sort.Ints(boundaries)

	clusters := make([]VirtualCluster, 0, numClusters)

	start := 0

	for _, boundary := range boundaries {

		end := boundary + 1

		clusters = append(clusters, VirtualCluster{
			Entries: entries[start:end],
		})

		start = end
	}

	// Last cluster.
	clusters = append(clusters, VirtualCluster{
		Entries: entries[start:],
	})

	return clusters
}

func performPheromoneTransfer(smallerAgent, biggerAgent *agent.Agent, sharedCity int, biggerAgentVirtualClusters []VirtualCluster, smallerAgentSortedCities []DistanceEntry, isSmallerAgentNewAgent bool, bestAgentRouteLengthDifferenceNorm, currentAgentRouteLengthDifferenceNorm float64, currentAgentCityDirection, newAgentCityDirection map[int]int) {

	for smallerAgentCityNum := 0; smallerAgentCityNum < len(smallerAgentSortedCities); smallerAgentCityNum++ {
		smallerAgentCity := smallerAgentSortedCities[smallerAgentCityNum].CityID
		biggerAgentVirtualCluster := biggerAgentVirtualClusters[smallerAgentCityNum]
		for _, biggerAgentCityEntry := range biggerAgentVirtualCluster.Entries {
			biggerAgentCity := biggerAgentCityEntry.CityID

			// Actual Explicit Pheromone Transfer happens here
			if isSmallerAgentNewAgent {
				newClusterCity := smallerAgentCity
				correspondingClusterCity := biggerAgentCity
				newDir := newAgentCityDirection[newClusterCity]
				currentDir := currentAgentCityDirection[correspondingClusterCity]

				if newDir == currentDir {
					// update the pheromones for the edge (sharedCity, newClusterCity) for the new Allocated Agent
					smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newClusterCity] = smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newClusterCity]*bestAgentRouteLengthDifferenceNorm + biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][correspondingClusterCity]*currentAgentRouteLengthDifferenceNorm
					smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[newClusterCity][sharedCity] = smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[newClusterCity][sharedCity]*bestAgentRouteLengthDifferenceNorm + biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[correspondingClusterCity][sharedCity]*currentAgentRouteLengthDifferenceNorm

					// update the pheromones for the edge (sharedCity, correspondingClusterCity) for the Current Allocated Agent
					biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][correspondingClusterCity] = biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][correspondingClusterCity]*bestAgentRouteLengthDifferenceNorm + smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newClusterCity]*currentAgentRouteLengthDifferenceNorm
					biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[correspondingClusterCity][sharedCity] = biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[correspondingClusterCity][sharedCity]*bestAgentRouteLengthDifferenceNorm + smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[newClusterCity][sharedCity]*currentAgentRouteLengthDifferenceNorm
				} else {
					smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[newClusterCity][sharedCity] = smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[newClusterCity][sharedCity]*bestAgentRouteLengthDifferenceNorm + biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][correspondingClusterCity]*currentAgentRouteLengthDifferenceNorm
					smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newClusterCity] = smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newClusterCity]*bestAgentRouteLengthDifferenceNorm + biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[correspondingClusterCity][sharedCity]*currentAgentRouteLengthDifferenceNorm

					biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][correspondingClusterCity] = biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][correspondingClusterCity]*bestAgentRouteLengthDifferenceNorm + smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[newClusterCity][sharedCity]*currentAgentRouteLengthDifferenceNorm
					biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[correspondingClusterCity][sharedCity] = biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[correspondingClusterCity][sharedCity]*bestAgentRouteLengthDifferenceNorm + smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newClusterCity]*currentAgentRouteLengthDifferenceNorm
				}

			} else {
				newClusterCity := biggerAgentCity
				correspondingClusterCity := smallerAgentCity
				newDir := newAgentCityDirection[newClusterCity]
				currentDir := currentAgentCityDirection[correspondingClusterCity]

				if newDir == currentDir {
					// update the pheromones for the edge (sharedCity, newClusterCity) for the new Allocated Agent
					biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newClusterCity] = biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newClusterCity]*bestAgentRouteLengthDifferenceNorm + smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][correspondingClusterCity]*currentAgentRouteLengthDifferenceNorm
					biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[newClusterCity][sharedCity] = biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[newClusterCity][sharedCity]*bestAgentRouteLengthDifferenceNorm + smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[correspondingClusterCity][sharedCity]*currentAgentRouteLengthDifferenceNorm

					// update the pheromones for the edge (sharedCity, correspondingClusterCity) for the Current Allocated Agent
					smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][correspondingClusterCity] = smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][correspondingClusterCity]*bestAgentRouteLengthDifferenceNorm + biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newClusterCity]*currentAgentRouteLengthDifferenceNorm
					smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[correspondingClusterCity][sharedCity] = smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[correspondingClusterCity][sharedCity]*bestAgentRouteLengthDifferenceNorm + biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[newClusterCity][sharedCity]*currentAgentRouteLengthDifferenceNorm
				} else {
					biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[newClusterCity][sharedCity] = biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[newClusterCity][sharedCity]*bestAgentRouteLengthDifferenceNorm + smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][correspondingClusterCity]*currentAgentRouteLengthDifferenceNorm
					biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newClusterCity] = biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newClusterCity]*bestAgentRouteLengthDifferenceNorm + smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[correspondingClusterCity][sharedCity]*currentAgentRouteLengthDifferenceNorm

					smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][correspondingClusterCity] = smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][correspondingClusterCity]*bestAgentRouteLengthDifferenceNorm + biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[newClusterCity][sharedCity]*currentAgentRouteLengthDifferenceNorm
					smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[correspondingClusterCity][sharedCity] = smallerAgent.PheromoneMatrixPointer.PheromoneMatrix[correspondingClusterCity][sharedCity]*bestAgentRouteLengthDifferenceNorm + biggerAgent.PheromoneMatrixPointer.PheromoneMatrix[sharedCity][newClusterCity]*currentAgentRouteLengthDifferenceNorm
				}
			}
		}

	}

}
