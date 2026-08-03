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

func distance(city readDatset.CoordPair, centroid Coord) float64 {
	dx := city.X - centroid.X
	dy := city.Y - centroid.Y
	return math.Sqrt(dx*dx + dy*dy)
}
