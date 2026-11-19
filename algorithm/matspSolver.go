package algorithm

import (
	"fmt"

	"github.com/believer-99/MTP/agent"
	"github.com/believer-99/MTP/config"
	"github.com/believer-99/MTP/heuristics"
	"github.com/believer-99/MTP/problem"
	"github.com/believer-99/MTP/results"
)

func CreateSubDistanceMatrix(cityMap map[int]int, ag *agent.Agent, originalTSP *problem.MATSP) [][]float64 {
	numCities := ag.NumCitiesAllocated
	subDist := make([][]float64, numCities)
	for i := 0; i < numCities; i++ {
		subDist[i] = make([]float64, numCities)
		for j := 0; j < numCities; j++ {
			origI := cityMap[i]
			origJ := cityMap[j]
			subDist[i][j] = originalTSP.Distance[origI][origJ]
		}
	}

	return subDist
}

// solveMATSPWithACO is the legacy ACO + 2-opt + reallocation pipeline.
// It is intentionally NOT called any more (RL phase); kept for later reuse.
// Original doc: SolveMATSP takes the original TSP problem, the agents, and their city maps.
// It solves the TSP for each agent individually based on their allocated cities.
func solveMATSPWithACO(originalTSP *problem.MATSP, agents []*agent.Agent, cityMaps []map[int]int, params *config.ACSParams, tau0 float64, sharedCities map[int][]int, CityAgentMap map[int]*agent.Agent, distIndex *DistanceIndex, runID int) (bestRoutes [][]int, bestRouteLength float64) {
	problemBestRoutes := make([][]int, len(agents))
	problemBestRouteLength := 0.0
	iterationLengths := make([]float64, params.NumIterations)

	for numIteration := 0; numIteration < params.NumIterations; numIteration++ {
		bestRoutes = make([][]int, len(agents))
		bestRouteLength := 0.0
		for k, ag := range agents {
			// Make a fresh city map because NewClusterAllocation might have given this agent a new city --> changes indexing in cityMap!
			cityMap := make(map[int]int)
			for i, globalCity := range ag.AllocatedCities {
				cityMap[i] = globalCity
			}
			cityMaps[k] = cityMap
			numCities := ag.NumCitiesAllocated
			if numIteration == 0 {
				agents[k].PheromoneMatrixPointer = agent.NewPheromone(originalTSP.NumCities, tau0)
			} // else Implicit Transfer of pheromone matrix from previous iteration since we are using the same pointer

			if numCities <= 1 {
				// If 0 or 1 city is allocated, handle trivially
				if numCities == 1 {
					agents[k].BestRoute = []int{cityMap[0]}
					agents[k].BestRouteLength = 0
				}
				continue
			}

			// Create a sub-distance matrix for this agent's allocated cities
			subDist := CreateSubDistanceMatrix(cityMap, agents[k], originalTSP)

			// Create a sub-TSP problem
			subTSP := problem.NewTSP(subDist, originalTSP.EdgeWeightType, originalTSP.Name+"_sub", numCities)

			// Solve the TSP for this agent using the existing SolveTSP function
			localBestRoute, localBestRouteLength := SolveTSP(subTSP, params, agents[k].PheromoneMatrixPointer, cityMap)

			// Map the local route back to original 0-based city indices
			globalBestRoute := make([]int, len(localBestRoute))
			for i, localCity := range localBestRoute {
				globalBestRoute[i] = cityMap[localCity]
			}

			// Perform 2-opt local search on the best route obtained for this agent
			optRoute, optRouteLength := heuristics.AgentTwoOpt(agents[k], globalBestRoute, localBestRouteLength, originalTSP.Distance, 100)

			// Update agent's properties for that iteration
			agents[k].BestRoute = optRoute
			agents[k].BestRouteLength = optRouteLength

			// Update bestRoutes for that iteration
			bestRoutes[k] = optRoute
			bestRouteLength += optRouteLength
		}

		iterationLengths[numIteration] = bestRouteLength
		// Calculate possible transfer of cities for all shared cities and explicitly transfer pheromones
		CalculateNewAllocation(originalTSP, sharedCities, agents, CityAgentMap, params, distIndex)

		if problemBestRouteLength == 0 || bestRouteLength < problemBestRouteLength {
			problemBestRouteLength = bestRouteLength
			problemBestRoutes = bestRoutes
		}
	}
	results.PlotIterationResults(originalTSP.Name, runID, iterationLengths)
	return problemBestRoutes, problemBestRouteLength
}

// closedRouteLength returns the length of a closed tour over global city indices.
func closedRouteLength(route []int, dist [][]float64) float64 {
	if len(route) <= 1 {
		return 0
	}
	length := 0.0
	for i := 0; i < len(route)-1; i++ {
		length += dist[route[i]][route[i+1]]
	}
	return length + dist[route[len(route)-1]][route[0]]
}

// SolveMATSP (RL phase, single pass): every agent routes only its own cluster.
// No ACO, no 2-opt/k-opt, no shared-city reallocation, no iteration loop.
// For now each cluster is routed by the given RoutePolicy (e.g. nearest-neighbor baseline, later RL); it will be replaced by a RoutePolicy.
func SolveMATSP(originalTSP *problem.MATSP, agents []*agent.Agent, cityMaps []map[int]int, params *config.ACSParams, tau0 float64, sharedCities map[int][]int, CityAgentMap map[int]*agent.Agent, distIndex *DistanceIndex, runID int, policy RoutePolicy) (bestRoutes [][]int, bestRouteLength float64) {
	bestRoutes = make([][]int, len(agents))
	for k, ag := range agents {
		route, length, err := policy.Route(ag.AllocatedCities, originalTSP.Distance)
		if err == nil {
			err = validateRoute(route, ag.AllocatedCities)
		}
		if err != nil {
			panic(fmt.Sprintf("policy %s failed on agent %d: %v", policy.Name(), ag.AgentID, err))
		}
		ag.BestRoute = route
		ag.BestRouteLength = length
		bestRoutes[k] = route
		bestRouteLength += length
	}
	return bestRoutes, bestRouteLength
}
