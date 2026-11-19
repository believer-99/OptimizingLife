package heuristics

import (
	"github.com/believer-99/MTP/agent"
)

// DefaultTwoOptMaxIterations is the fallback cap on 2-opt passes if not specified.
const DefaultTwoOptMaxIterations = 100

// CalculateRouteLength calculates the total cyclic tour length of a route given a distance matrix.
// The tour starts at route[0], visits each city in order, and returns to route[0].
func CalculateRouteLength(route []int, dist [][]float64) float64 {
	n := len(route)
	if n <= 1 {
		return 0.0
	}
	total := 0.0
	for i := 0; i < n-1; i++ {
		total += dist[route[i]][route[i+1]]
	}
	total += dist[route[n-1]][route[0]]
	return total
}

// ReverseSubsegment performs an in-place reversal of the route segment from index start to end inclusive.
// It uses a two-pointer approach to avoid any heap allocations.
func ReverseSubsegment(route []int, start, end int) {
	for start < end {
		route[start], route[end] = route[end], route[start]
		start++
		end--
	}
}

// EvaluateTwoOptDelta computes the change in tour length if edges (route[i], route[i+1])
// and (route[j], route[(j+1)%n]) are replaced with (route[i], route[j]) and (route[i+1], route[(j+1)%n]).
// A negative delta indicates a length reduction (improvement).
func EvaluateTwoOptDelta(route []int, i, j, n int, dist [][]float64) float64 {
	u := route[i]
	v := route[i+1]
	w := route[j]
	x := route[(j+1)%n]

	// Current edges cost
	currentCost := dist[u][v] + dist[w][x]
	// Reconnected edges cost after reversing [i+1, j]
	newCost := dist[u][w] + dist[v][x]

	return newCost - currentCost
}

// TwoOptBestImprovement executes 2-opt local search on a tour using the Best Improvement strategy.
// In each pass, it evaluates all non-adjacent edge pairs (i, j) and applies the swap that yields
// the maximum reduction in tour length.
//
// Stopping criteria:
// 1. Local Optimum: Stops when no 2-opt swap yields an improvement (delta < -1e-9).
// 2. Max Iteration Cap: Stops if the number of improving passes reaches maxIterations.
//
// Parameters:
//   - route: Slice of city indices representing the tour
//   - currentLength: Current length of the tour (if <= 0, computed automatically)
//   - dist: Distance matrix where dist[u][v] is the distance between city u and city v
//   - maxIterations: Maximum number of improving passes (uses DefaultTwoOptMaxIterations if <= 0)
//
// Returns:
//   - []int: The optimized route
//   - float64: The optimized route length
func TwoOptBestImprovement(route []int, currentLength float64, dist [][]float64, maxIterations int) ([]int, float64) {
	n := len(route)
	if n < 4 {
		// Cannot perform non-adjacent 2-opt swap with fewer than 4 cities
		if currentLength <= 0 && n > 1 {
			currentLength = CalculateRouteLength(route, dist)
		}
		res := make([]int, n)
		copy(res, route)
		return res, currentLength
	}

	if maxIterations <= 0 {
		maxIterations = DefaultTwoOptMaxIterations
	}

	// Work on a copy of the route to avoid mutating caller's slice unexpectedly
	optRoute := make([]int, n)
	copy(optRoute, route)

	if currentLength <= 0 {
		currentLength = CalculateRouteLength(optRoute, dist)
	}

	iteration := 0
	for iteration < maxIterations {
		bestDelta := 0.0
		bestI := -1
		bestJ := -1

		// Iterate over all pairs of non-adjacent edges (i, i+1) and (j, (j+1)%n).
		// Edge 1: i -> i+1 (where 0 <= i < n-2)
		// Edge 2: j -> (j+1)%n (where i+2 <= j < n)
		// Special case: if i == 0, edge 2 cannot be (n-1, 0) because they share endpoint 0.
		for i := 0; i < n-2; i++ {
			jLimit := n - 1
			if i == 0 {
				jLimit = n - 2
			}
			for j := i + 2; j <= jLimit; j++ {
				delta := EvaluateTwoOptDelta(optRoute, i, j, n, dist)
				if delta < bestDelta-1e-9 {
					bestDelta = delta
					bestI = i
					bestJ = j
				}
			}
		}

		// If no improving move was found during this full pass, local optimum is reached
		if bestDelta >= -1e-9 || bestI == -1 {
			break
		}

		// Apply the best improving 2-opt move (reverse segment [bestI+1, bestJ])
		ReverseSubsegment(optRoute, bestI+1, bestJ)
		currentLength += bestDelta
		iteration++
	}

	// Recompute exact route length to prevent any floating-point accumulation inaccuracy
	finalLength := CalculateRouteLength(optRoute, dist)
	return optRoute, finalLength
}

// TwoOptFirstImprovement executes 2-opt local search on a tour using the First Improvement strategy.
// It applies a 2-opt swap as soon as an improving move is encountered.
func TwoOptFirstImprovement(route []int, currentLength float64, dist [][]float64, maxIterations int) ([]int, float64) {
	n := len(route)
	if n < 4 {
		if currentLength <= 0 && n > 1 {
			currentLength = CalculateRouteLength(route, dist)
		}
		res := make([]int, n)
		copy(res, route)
		return res, currentLength
	}

	if maxIterations <= 0 {
		maxIterations = DefaultTwoOptMaxIterations
	}

	optRoute := make([]int, n)
	copy(optRoute, route)

	if currentLength <= 0 {
		currentLength = CalculateRouteLength(optRoute, dist)
	}

	iteration := 0
	improved := true
	for improved && iteration < maxIterations {
		improved = false
		for i := 0; i < n-2; i++ {
			jLimit := n - 1
			if i == 0 {
				jLimit = n - 2
			}
			for j := i + 2; j <= jLimit; j++ {
				delta := EvaluateTwoOptDelta(optRoute, i, j, n, dist)
				if delta < -1e-9 {
					ReverseSubsegment(optRoute, i+1, j)
					currentLength += delta
					improved = true
					iteration++
					break
				}
			}
			if improved {
				break
			}
		}
	}

	finalLength := CalculateRouteLength(optRoute, dist)
	return optRoute, finalLength
}

// AgentTwoOpt is a dedicated helper that performs 2-opt search on an agent's route.
// It uses Best Improvement with a local-optimum stopping criteria and max iteration cap.
// It returns the updated best route and updated best route length.
func AgentTwoOpt(ag *agent.Agent, route []int, routeLength float64, dist [][]float64, maxIterations int) ([]int, float64) {
	return TwoOptBestImprovement(route, routeLength, dist, maxIterations)
}
