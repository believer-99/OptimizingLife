package algorithm

import (
	"math"

	readDatset "github.com/believer-99/MTP/dataset/readDataset"
)

// ClusterCitiesByCentroid clusters each city to its nearest centroid.
// It returns a list of clusters, where each cluster is a list of 0-based city IDs.
func ClusterCitiesByCentroid(cityCoords []readDatset.CoordPair, centroids []Coord) [][]int {
	clusters := make([][]int, len(centroids))

	for cityIdx, city := range cityCoords {
		minDist := math.MaxFloat64
		nearestCentroidIdx := -1

		for i, centroid := range centroids {
			dist := distance(city, centroid)
			if dist < minDist {
				minDist = dist
				nearestCentroidIdx = i
			}
		}

		if nearestCentroidIdx != -1 {
			clusters[nearestCentroidIdx] = append(clusters[nearestCentroidIdx], cityIdx)
		}
	}
	return clusters
}

func CalculateOriginalGreedyBestSolutionForClusters(clusters [][]int, dist [][]float64) []float64 {
	tau0Values := make([]float64, len(clusters))
	// Calculate the greedy best solution for each cluster and store the result
	// in tau0Values (tau0 = 1 / (n * L_nn))
	for i := 0; i < len(clusters); i++ {
		tempCities := clusters[i]
		n := len(tempCities)
		if n <= 1 {
			tau0Values[i] = 0.1
			continue
		}

		visited := make(map[int]bool, n)
		startCity := tempCities[0]
		currCity := startCity
		visited[currCity] = true

		bestRouteLengthForCluster := 0.0

		for step := 1; step < n; step++ {
			nearestCity := -1
			nearestCityDistance := math.MaxFloat64
			for _, nextCity := range tempCities {
				if !visited[nextCity] {
					d := dist[currCity][nextCity]
					if d < nearestCityDistance {
						nearestCityDistance = d
						nearestCity = nextCity
					}
				}
			}
			if nearestCity != -1 {
				visited[nearestCity] = true
				bestRouteLengthForCluster += nearestCityDistance
				currCity = nearestCity
			}
		}

		// Close the tour back to the starting city
		bestRouteLengthForCluster += dist[currCity][startCity]

		denominator := float64(n) * bestRouteLengthForCluster
		if denominator > 0 {
			tau0Values[i] = 1.0 / denominator
		} else {
			tau0Values[i] = 0.1
		}
	}
	return tau0Values
}

func distance(city readDatset.CoordPair, centroid Coord) float64 {
	dx := city.X - centroid.X
	dy := city.Y - centroid.Y
	return math.Sqrt(dx*dx + dy*dy)
}
