package readDatset

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
)

type CoordPair struct {
	X float64
	Y float64
}

func ParseOneTSPInstance(instanceName string) (dist [][]float64, edgeWeightType string, numCities int, TSPName string, bestSolution float64, err error) {
	file, err := os.Open("dataset/TSPLIB/" + instanceName + ".tsp")
	if err != nil {
		fmt.Println("Error while opening file (Check Instance Name Again!):", err)
		return
	}
	defer file.Close()
	scanner := bufio.NewScanner(file)
	// To check for start of city coordinates
	readingNodes := false
	var cityCoords []CoordPair

	for scanner.Scan() {
		// remove extra white spaces
		line := strings.TrimSpace(scanner.Text())

		if line == "" {
			continue
		}
		// The coordinates start
		if line == "NODE_COORD_SECTION" {
			readingNodes = true
			continue
		}

		if line == "EOF" {
			break
		}

		if !readingNodes {
			// Name: d657
			parts := strings.SplitN(line, ":", 2)
			if len(parts) < 2 {
				continue
			}

			key := strings.TrimSpace(parts[0])
			value := strings.TrimSpace(parts[1])

			switch key {
			case "NAME":
				TSPName = value
			// not storing Type = TSP and comment (not required)
			case "TYPE":
				continue
			case "COMMENT":
				continue
			case "DIMENSION":
				numCities, _ = strconv.Atoi(value)
				cityCoords = make([]CoordPair, numCities)
			case "EDGE_WEIGHT_TYPE":
				// Euclidean or Ceil Euclidean or Matrix or Geo or Special distance function
				edgeWeightType = value
			}
		} else {
			var cityNo int
			var x, y float64
			fmt.Sscanf(line, "%d %f %f", &cityNo, &x, &y)
			cityCoords[cityNo-1] = CoordPair{x, y}
		}
	}
	dist = computeDistanceMatrix(cityCoords)
	bestSolution, err = readSolutionForTSPInstance(instanceName)
	return
}

func computeDistanceMatrix(cityCoords []CoordPair) (dist [][]float64) {
	n := len(cityCoords)

	dist = make([][]float64, n)
	for i := range n {
		dist[i] = make([]float64, n)
	}

	for i := range n {
		for j := range n {
			dx := cityCoords[i].X - cityCoords[j].X
			dy := cityCoords[i].Y - cityCoords[j].Y

			dist[i][j] = math.Sqrt(dx*dx + dy*dy)
		}
	}
	return
}

func readSolutionForTSPInstance(instanceName string) (bestSolution float64, err error) {
	file, err := os.Open("dataset/solutions/TSP/solutions.txt")
	if err != nil {
		fmt.Println("Error while opening file (Check Instance Name Again!):", err)
		return
	}
	defer file.Close()
	scanner := bufio.NewScanner(file)

	for scanner.Scan() {
		// remove extra white spaces
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		parts := strings.SplitN(line, ":", 2)
		if len(parts) < 2 {
			continue
		}

		key := strings.TrimSpace(parts[0])
		value := strings.TrimSpace(parts[1])
		if key == instanceName {
			bestSolution, err = strconv.ParseFloat(value, 64)
			if err != nil {
				fmt.Println("Error while Parsing bestRouteLength in Solutions")
				break
			}
			return
		}
	}
	return math.MaxFloat64, err
}
