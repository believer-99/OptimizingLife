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
	// in tau0Values and BestRouteLength in BestRouteLengthForCluster
	for i := 0; i < len(clusters); i++ {
		BestRouteLengthForCluster := 0.0
		bestRouteOfCluster := make([]int, 0)
		tempCities := clusters[i]
		visited := make(map[int]bool, len(tempCities))
		// Find the nearest neighbour of the first city in the cluster
		for cityIdx := 0; cityIdx < len(tempCities); cityIdx++ {
			currCity := tempCities[cityIdx]
			nearestCity := -1
			nearestCityDistance := math.MaxFloat64
			for cityIdx1 := 0; cityIdx1 < len(tempCities); cityIdx1++ {
				if !visited[cityIdx1] {
					distBetweenCities := dist[currCity][cityIdx1]
					if distBetweenCities < nearestCityDistance {
						nearestCityDistance = distBetweenCities
						nearestCity = cityIdx1
					}
				}
			}
			bestRouteOfCluster = append(bestRouteOfCluster, nearestCity)
			visited[nearestCity] = true
			BestRouteLengthForCluster += nearestCityDistance
		}
		denominator := (float64(len(clusters[i]))) * (BestRouteLengthForCluster)
		tau0Values[i] = 1.0 / denominator
	}
	return tau0Values
}

func distance(city readDatset.CoordPair, centroid Coord) float64 {
	dx := city.X - centroid.X
	dy := city.Y - centroid.Y
	return math.Sqrt(dx*dx + dy*dy)
}
