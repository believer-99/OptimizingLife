package algorithm

import (
	"sync"

	"github.com/believer-99/MTP/agent"
	"github.com/believer-99/MTP/config"
	"github.com/believer-99/MTP/heuristics"
	"github.com/believer-99/MTP/problem"
)

// ACOPolicy routes one cluster with Ant Colony System, no reallocation of shared cities.
// The pheromone matrix is cluster-local (equivalent to the legacy global one, which only
// ever touched entries between the agent's own cities, but far cheaper).
type ACOPolicy struct {
	Params *config.ACSParams
	Tau0   float64
}

func (ACOPolicy) Name() string { return "aco" }

func (a ACOPolicy) Route(cities []int, dist [][]float64) ([]int, float64, error) {
	n := len(cities)
	if n <= 1 {
		return append([]int(nil), cities...), 0, nil
	}
	sub := make([][]float64, n)
	cityMap := make(map[int]int, n)
	for i := range sub {
		cityMap[i] = i
		sub[i] = make([]float64, n)
		for j := range sub[i] {
			sub[i][j] = dist[cities[i]][cities[j]]
		}
	}
	tsp := problem.NewTSP(sub, "", "cluster", n)
	tau0 := a.Tau0
	if tau0 <= 0 {
		_, nnLen := heuristics.BestNearestNeighbor(cities, dist)
		if nnLen > 0 {
			tau0 = 1.0 / (float64(n) * nnLen)
		} else {
			tau0 = 0.1
		}
	}
	ph := agent.NewPheromone(n, tau0)
	var best []int
	bestLen := 0.0
	for it := 0; it < a.Params.NumIterations; it++ {
		r, l := SolveTSP(tsp, a.Params, ph, cityMap)
		if best == nil || l < bestLen {
			best, bestLen = r, l
		}
	}
	global := make([]int, n)
	for i, c := range best {
		global[i] = cities[c]
	}
	return global, bestLen, nil
}

// TwoOptPolicy polishes the tours of an inner policy with 2-opt (best improvement).
type TwoOptPolicy struct {
	Inner   RoutePolicy
	MaxIter int
}

func (t TwoOptPolicy) Name() string { return t.Inner.Name() + "+2opt" }

func (t TwoOptPolicy) Route(cities []int, dist [][]float64) ([]int, float64, error) {
	r, l, err := t.Inner.Route(cities, dist)
	if err != nil {
		return nil, 0, err
	}
	r2, l2 := heuristics.TwoOptBestImprovement(append([]int(nil), r...), l, dist, t.MaxIter)
	return r2, l2, nil
}

// CachedPolicy memoises an expensive policy so a wrapper (e.g. TwoOptPolicy) can reuse its tours.
type CachedPolicy struct {
	Inner RoutePolicy
	mu    sync.Mutex
	cache map[string]cachedRoute
}

type cachedRoute struct {
	route  []int
	length float64
}

func NewCachedPolicy(p RoutePolicy) *CachedPolicy {
	return &CachedPolicy{Inner: p, cache: map[string]cachedRoute{}}
}

func (c *CachedPolicy) Name() string { return c.Inner.Name() }

func (c *CachedPolicy) Route(cities []int, dist [][]float64) ([]int, float64, error) {
	k := ClusterKey(cities)
	c.mu.Lock()
	v, ok := c.cache[k]
	c.mu.Unlock()
	if ok {
		return append([]int(nil), v.route...), v.length, nil
	}
	r, l, err := c.Inner.Route(cities, dist)
	if err != nil {
		return nil, 0, err
	}
	c.mu.Lock()
	c.cache[k] = cachedRoute{append([]int(nil), r...), l}
	c.mu.Unlock()
	return append([]int(nil), r...), l, nil
}
