package algorithm

import (
	"sort"

	"github.com/believer-99/MTP/agent"
)

// AgentClusterAllocation creates new Agents for each cluster and returns the agents
// along with a mapping of their 0-based local allocation to original 0-based city numbers.
func AgentClusterAllocation(clusters [][]int, numCities int, tau0Values []float64) ([]*agent.Agent, []map[int]int, map[int]*agent.Agent) {
	agents := make([]*agent.Agent, 0, len(clusters))
	cityMaps := make([]map[int]int, 0, len(clusters))
	CityAgentMap := make(map[int]*agent.Agent)
	agentID := 0

	for _, cluster := range clusters {
		// Create a copy and sort the cluster
		sortedCluster := make([]int, len(cluster))
		copy(sortedCluster, cluster)
		sort.Ints(sortedCluster)

		newAgent := &agent.Agent{
			AgentID:                agentID,
			NumCitiesAllocated:     len(sortedCluster),
			AllocatedCities:        sortedCluster,
			Tau0:                   tau0Values[agentID],
			BestRoute:              make([]int, 0),
			BestRouteLength:        0,
			PheromoneMatrixPointer: agent.NewPheromone(numCities, tau0Values[agentID]), // each agent gets its own pheromone matrix and initial pheromone values based upon greedy best solution for the cluster
		}
		agentID++

		// Map local 0-based index to original 0-based city number
		cityMap := make(map[int]int)
		for i, originalCityNum := range sortedCluster {
			cityMap[i] = originalCityNum
			CityAgentMap[originalCityNum] = newAgent // Map original city number to agent
		}

		agents = append(agents, newAgent)
		cityMaps = append(cityMaps, cityMap)
	}
	// agents is a list of agents.
	// cityMaps is a list of city maps, where each city map maps the local 0-based index to the original 0-based city number for the corresponding agent.
	// CityAgentMap is a map that maps the original 0-based city number to the agent that is allocated this city.
	return agents, cityMaps, CityAgentMap
}
