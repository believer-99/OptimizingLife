package algorithm

import (
	"container/heap"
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
			PheromoneMatrixPointer: agent.NewPheromone(numCities, tau0Values[agentID]), // Initialize as needed while solver is called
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

// Struct for pair <Distance of Allocated City From City, Allocated City to Agent>
type DistanceEntry struct {
	Distance float64
	CityID   int
}

// MinHeap to store the Agent Allocated city with least distance from the given city
//
//	Heap Operations Implemented
type MinHeap []DistanceEntry

func (h MinHeap) Len() int           { return len(h) }
func (h MinHeap) Less(i, j int) bool { return h[i].Distance < h[j].Distance }
func (h MinHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }

func (h *MinHeap) Push(x any) {
	*h = append(*h, x.(DistanceEntry))
}

func (h *MinHeap) Pop() any {
	old := *h
	n := len(old)
	x := old[n-1]
	*h = old[0 : n-1]
	return x
}

type DistanceIndex struct {
	Heaps     [][]*MinHeap // pointer because MinHeap needs to be shared and updated regularly ([AgentID][CityID])--> MinHeap Storing <Distance of Allocated City From City, Allocated City to Agent>
	Allocated [][]bool     // checks if city is allocated to agent ([AgentID][CityID])
}

func NewDistanceIndex(numAgents, numCities int) *DistanceIndex {
	distIndex := &DistanceIndex{
		Heaps:     make([][]*MinHeap, numAgents),
		Allocated: make([][]bool, numAgents),
	}
	for i := range distIndex.Heaps {
		distIndex.Heaps[i] = make([]*MinHeap, numCities)
		for j := range distIndex.Heaps[i] {
			h := make(MinHeap, 0)
			heap.Init(&h)
			distIndex.Heaps[i][j] = &h
		}
		distIndex.Allocated[i] = make([]bool, numCities)
	}
	return distIndex
}

func CreateDistanceIndex(numAgents, numCities int, distanceMatrix [][]float64, agents []*agent.Agent) *DistanceIndex {
	distIndex := NewDistanceIndex(numAgents, numCities)
	for agentID, agent := range agents {
		for _, allocatedCity := range agent.AllocatedCities {
			distIndex.Allocated[agentID][allocatedCity] = true
			for city := 0; city < numCities; city++ {
				entry := DistanceEntry{
					Distance: distanceMatrix[city][allocatedCity],
					CityID:   allocatedCity,
				}
				heap.Push(distIndex.Heaps[agentID][city], entry)
			}
		}
	}
	return distIndex
}
