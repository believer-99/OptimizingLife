package agent

import (
	"sort"
)

// AgentClusterAllocation creates new Agents for each cluster and returns the agents
// along with a mapping of their 0-based local allocation to original 0-based city numbers.
func AgentClusterAllocation(clusters [][]int) ([]Agent, []map[int]int) {
	agents := make([]Agent, 0, len(clusters))
	cityMaps := make([]map[int]int, 0, len(clusters))

	for _, cluster := range clusters {
		// Create a copy and sort the cluster
		sortedCluster := make([]int, len(cluster))
		copy(sortedCluster, cluster)
		sort.Ints(sortedCluster)

		// Create the new agent by value to avoid pointers
		newAgent := Agent{
			NumCitiesAllocated: len(sortedCluster),
			AllocatedCities:    sortedCluster,
			BestRoute:          make([]int, 0),
			BestRouteLength:    0,
		}

		// Map local 0-based index to original 0-based city number
		cityMap := make(map[int]int)
		for i, originalCityNum := range sortedCluster {
			cityMap[i] = originalCityNum
		}

		agents = append(agents, newAgent)
		cityMaps = append(cityMaps, cityMap)
	}

	return agents, cityMaps
}
