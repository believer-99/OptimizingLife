package algorithm

import (
	"fmt"

	"github.com/believer-99/MTP/heuristics"
)

// RoutePolicy produces a closed tour over one cluster.
// cities are global city ids; dist is the full (global) distance matrix.
// The returned route must be a permutation of cities.
type RoutePolicy interface {
	Name() string
	Route(cities []int, dist [][]float64) (route []int, length float64, err error)
}

// NearestNeighborPolicy is the greedy baseline (best over all start cities).
type NearestNeighborPolicy struct{}

func (NearestNeighborPolicy) Name() string { return "nearest-neighbor" }

func (NearestNeighborPolicy) Route(cities []int, dist [][]float64) ([]int, float64, error) {
	r, l := heuristics.BestNearestNeighbor(cities, dist)
	return r, l, nil
}

// validateRoute checks that route visits every city of `cities` exactly once.
func validateRoute(route, cities []int) error {
	if len(route) != len(cities) {
		return fmt.Errorf("route has %d cities, cluster has %d", len(route), len(cities))
	}
	want := make(map[int]bool, len(cities))
	for _, c := range cities {
		want[c] = true
	}
	for _, c := range route {
		if !want[c] {
			return fmt.Errorf("city %d is not in the cluster or is repeated", c)
		}
		delete(want, c)
	}
	return nil
}
