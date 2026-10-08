package algorithm

import (
	"math"

	"github.com/believer-99/MTP/agent"
	"github.com/believer-99/MTP/config"
	"github.com/believer-99/MTP/problem"
	"github.com/believer-99/MTP/results"
	plotpkg "github.com/believer-99/MTP/results/MasterSlaveGreedyEnhancedProperGraphs"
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

// SolveMATSP takes the original TSP problem, the agents, and their city maps.
// It solves the TSP for each agent individually based on their allocated cities.
func SolveMATSP(originalTSP *problem.MATSP, agents []*agent.Agent, cityMaps []map[int]int, params *config.ACSParams, sharedCities map[int][]int, CityAgentMap map[int]*agent.Agent, sharedCitiesBetween2Agents map[AgentPair][]int, runID int) (bestRoutes [][]int, bestRouteLength float64) {
	problemBestRoutes := make([][]int, len(agents))
	problemBestRouteLength := 0.0
	iterationLengths := make([]float64, params.NumIterations)
	var areSharedCitiesTransferred = false

	var activeTransfers []*results.TransferTracking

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
				agents[k].PheromoneMatrixPointer = agent.NewPheromone(originalTSP.NumCities, agents[k].Tau0)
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

			// Update agent's properties for that iteration
			agents[k].BestRoute = globalBestRoute
			agents[k].BestRouteLength = localBestRouteLength

			// Update bestRoutes for that iteration
			bestRoutes[k] = globalBestRoute
			bestRouteLength += localBestRouteLength
		}

		// Check active transfers for convergence
		isBeforeNextTransferWindow := (numIteration%20 == 19)
		for _, t := range activeTransfers {
			if t.Converged {
				continue
			}

			currentActualLength := agents[t.AgentID].BestRouteLength
			currentActualRoute := agents[t.AgentID].BestRoute

			t.ActualRouteLengths = append(t.ActualRouteLengths, currentActualLength)

			// Check if it's stable for 10 iterations straight
			stableCount := 1
			for i := len(t.ActualRouteLengths) - 1; i > 0; i-- {
				if math.Abs(t.ActualRouteLengths[i]-t.ActualRouteLengths[i-1]) < 1e-6 {
					stableCount++
				} else {
					break
				}
			}

			if stableCount >= 10 || isBeforeNextTransferWindow || numIteration == params.NumIterations-1 {
				t.Converged = true
				t.ConvergenceIteration = numIteration
				t.ActualConvergedRoute = append([]int(nil), currentActualRoute...)
				t.ActualConvergedRouteLength = currentActualLength

				// Plot results
				results.PlotConvergence(originalTSP.Name, runID, t)
			}
		}

		iterationLengths[numIteration] = bestRouteLength
		// calculate possible transfer of cities for all shared cities and also explicity transfer Pheromones!
		// The Master wants the sharedCities to be transferred only after each 20 iterations
		if numIteration >= 20 && numIteration%20 == 0 {
			areSharedCitiesTransferred = true
		} else {
			areSharedCitiesTransferred = false
		}
		if areSharedCitiesTransferred {
			happened, city, agentID, predRoute, predLen := CalculateNewAllocation(originalTSP, sharedCities, agents, CityAgentMap, params, sharedCitiesBetween2Agents)
			if happened {
				t := &results.TransferTracking{
					AgentID:              agentID,
					PredictedRoute:       append([]int(nil), predRoute...),
					PredictedRouteLength: predLen,
					TransferredCity:      city,
					StartIteration:       numIteration + 1,
				}
				activeTransfers = append(activeTransfers, t)
			}
		}

		if problemBestRouteLength == 0 || bestRouteLength < problemBestRouteLength {
			problemBestRouteLength = bestRouteLength
			problemBestRoutes = bestRoutes
		}
	}
	plotpkg.PlotIterationResults(originalTSP.Name, runID, iterationLengths)
	return problemBestRoutes, problemBestRouteLength
}
