package agent

import (
	"sort"
)

// AgentClusterAllocation creates new Agents for each cluster and returns the agents
// along with a mapping of their 0-based local allocation to original 0-based city numbers.
func AgentClusterAllocation(clusters [][]int) ([]Agent, []map[int]int, map[int]Agent) {
	agents := make([]Agent, 0, len(clusters))
	cityMaps := make([]map[int]int, 0, len(clusters))
	CityAgentMap := make(map[int]Agent)
	agentID := 0

	for _, cluster := range clusters {
		// Create a copy and sort the cluster
		sortedCluster := make([]int, len(cluster))
		copy(sortedCluster, cluster)
		sort.Ints(sortedCluster)

		newAgent := Agent{
			AgentID:            agentID,
			NumCitiesAllocated: len(sortedCluster),
			AllocatedCities:    sortedCluster,
			BestRoute:          make([]int, 0),
			BestRouteLength:    0,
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

	return agents, cityMaps, CityAgentMap
}
