package algorithm

import (
	"fmt"
	"io"
	"log"
	"math"
	"os"

	readDatset "github.com/believer-99/MTP/dataset/readDataset"
	"github.com/lhhong/go-fcm/fcm"
)

type Coord struct {
	X float64
	Y float64
}

// To implement Interface containing Multiply, Add and Norm
// Custom operators can be defined for different data types
type FcmCoord Coord

// Multiplying a data point with a scalar weight
func (p FcmCoord) Multiply(weight float64) fcm.Interface {
	return FcmCoord{
		X: weight * p.X,
		Y: weight * p.Y,
	}
}

// Adding 2 data points together
func (p FcmCoord) Add(p2I fcm.Interface) fcm.Interface {
	p2 := p2I.(FcmCoord)
	return FcmCoord{
		X: p2.X + p.X,
		Y: p2.Y + p.Y,
	}
}

// Evaluating distance measure between 2 data points
func (p FcmCoord) Norm(p2I fcm.Interface) float64 {
	p2 := p2I.(FcmCoord)
	xDiff := p.X - p2.X
	yDiff := p.Y - p2.Y
	return math.Sqrt(math.Pow(xDiff, 2.0) + math.Pow(yDiff, 2.0))
}

// ClusterCities converts parsed city coordinates into FCM input points and
// returns the resulting centroids plus the fuzzy membership weights.
func ClusterFCM(cityCoords []readDatset.CoordPair, numCentroids int) ([]Coord, [][]float64, error) {
	if len(cityCoords) == 0 {
		return nil, nil, fmt.Errorf("no city coordinates provided")
	}
	if numCentroids <= 0 {
		return nil, nil, fmt.Errorf("numCentroids must be positive")
	}
	if numCentroids > len(cityCoords) {
		return nil, nil, fmt.Errorf("numCentroids %d exceeds number of cities %d", numCentroids, len(cityCoords))
	}

	points := make([]fcm.Interface, 0, len(cityCoords))
	for _, city := range cityCoords {
		points = append(points, FcmCoord{X: city.X, Y: city.Y})
	}

	log.SetOutput(io.Discard)
	centroids, memValues := fcm.Cluster(points, 3.0, 1e-6, numCentroids)
	log.SetOutput(os.Stderr)
	result := make([]Coord, 0, len(centroids))
	for _, centroid := range centroids {
		coord, ok := centroid.(FcmCoord)
		if !ok {
			return nil, nil, fmt.Errorf("unexpected centroid type %T", centroid)
		}
		result = append(result, Coord(coord))
	}

	return result, memValues, nil
}
