package heuristics

import "math"

// NearestNeighbor builds a closed tour over `cities` (global ids) greedily:
// from `start` (an element of cities) always move to the closest unvisited city.
func NearestNeighbor(cities []int, dist [][]float64, start int) []int {
	n := len(cities)
	if n == 0 {
		return nil
	}
	visited := make([]bool, n)
	route := make([]int, 0, n)
	cur := start
	for i, c := range cities {
		if c == start {
			visited[i] = true
		}
	}
	route = append(route, cur)
	for len(route) < n {
		best, bestD := -1, math.MaxFloat64
		for i, c := range cities {
			if !visited[i] && dist[cur][c] < bestD {
				best, bestD = i, dist[cur][c]
			}
		}
		visited[best] = true
		cur = cities[best]
		route = append(route, cur)
	}
	return route
}

// ClosedLength is the length of a closed tour over global ids.
func ClosedLength(route []int, dist [][]float64) float64 {
	if len(route) <= 1 {
		return 0
	}
	l := dist[route[len(route)-1]][route[0]]
	for i := 0; i < len(route)-1; i++ {
		l += dist[route[i]][route[i+1]]
	}
	return l
}

// BestNearestNeighbor tries every city as the start and returns the shortest tour.
func BestNearestNeighbor(cities []int, dist [][]float64) ([]int, float64) {
	var best []int
	bestL := math.MaxFloat64
	for _, s := range cities {
		r := NearestNeighbor(cities, dist, s)
		if l := ClosedLength(r, dist); l < bestL {
			best, bestL = r, l
		}
	}
	if best == nil {
		return nil, 0
	}
	return best, bestL
}
