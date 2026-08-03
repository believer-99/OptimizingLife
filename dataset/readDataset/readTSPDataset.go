package readDatset

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
)

// CoordPair holds the 2D Cartesian coordinates of a single city.
type CoordPair struct {
	X float64
	Y float64
}

// ParseOneTSPInstance is the top-level entry point.
// It orchestrates two sub-tasks:
//   1. readTSPInstanceData  — locates the .tsp file, reads DIMENSION,
//      EDGE_WEIGHT_TYPE and node coordinates, then builds the distance matrix.
//   2. readSolutionForTSPInstance — looks up the known optimal tour length
//      from the solutions file.

func ParseOneTSPInstance(instanceName string) (
	dist [][]float64,
	cityCoords []CoordPair,
	edgeWeightType string,
	numCities int,
	TSPName string,
	bestSolution float64,
	err error,
) {
	dist, cityCoords, edgeWeightType, numCities, TSPName, err = readTSPInstanceData(instanceName)
	if err != nil {
		return
	}
	bestSolution, err = readSolutionForTSPInstance(instanceName)
	return
}

// readTSPInstanceData locates dataset/TSPLIB/<instanceName>.tsp,
// reads the header fields (NAME, DIMENSION, EDGE_WEIGHT_TYPE) and
// the NODE_COORD_SECTION, then builds and returns the distance matrix.
func readTSPInstanceData(instanceName string) (
	dist [][]float64,
	cityCoords []CoordPair,
	edgeWeightType string,
	numCities int,
	TSPName string,
	err error,
) {
	tspFilePath := "dataset/TSPLIB/" + instanceName + ".tsp"
	if _, statErr := os.Stat(tspFilePath); os.IsNotExist(statErr) {
		err = fmt.Errorf("no such known TSP problem: %q (file %q not found in dataset/TSPLIB)", instanceName, tspFilePath)
		return
	}
	file, err := os.Open(tspFilePath)
	if err != nil {
		err = fmt.Errorf("error opening TSP file %q: %w", tspFilePath, err)
		return
	}
	defer file.Close()

	// bufio.Scanner reads one line at a time without loading the whole file
	scanner := bufio.NewScanner(file)
	readingNodes := false

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		if line == "NODE_COORD_SECTION" {
			readingNodes = true
			continue
		}
		if line == "EOF" {
			break
		}
		if !readingNodes {
			parts := strings.SplitN(line, ":", 2)
			if len(parts) < 2 {
				continue
			}
			key := strings.TrimSpace(parts[0])
			value := strings.TrimSpace(parts[1])

			switch key {
			case "NAME":
				TSPName = value
			case "DIMENSION":
				numCities, _ = strconv.Atoi(value)
				cityCoords = make([]CoordPair, numCities)
			case "EDGE_WEIGHT_TYPE":
				edgeWeightType = value
			}
		} else {
			// The index is 1-based in TSPLIB, so we store at cityNo-1.
			var cityNo int
			var x, y float64
			fmt.Sscanf(line, "%d %f %f", &cityNo, &x, &y)
			cityCoords[cityNo-1] = CoordPair{x, y}
		}
	}
	if err = scanner.Err(); err != nil {
		err = fmt.Errorf("error reading TSP file %q: %w", tspFilePath, err)
		return
	}

	dist = computeDistanceMatrix(cityCoords, edgeWeightType)
	return
}

// The matrix is symmetric (dist[i][j] == dist[j][i]), so we only compute
// the upper triangle and mirror it — roughly halving the work from n²
// multiplications+sqrt calls to n*(n-1)/2.
// dist[i][i] is always 0 (zero-value from make), so we skip the diagonal.
func computeDistanceMatrix(cityCoords []CoordPair, edgeWeightType string) (dist [][]float64) {
	n := len(cityCoords)
	dist = make([][]float64, n)
	for i := range n {
		dist[i] = make([]float64, n)
	}

	for i := range n {
		for j := i + 1; j < n; j++ {
			dx := cityCoords[i].X - cityCoords[j].X
			dy := cityCoords[i].Y - cityCoords[j].Y
			euclidean := math.Sqrt(dx*dx + dy*dy)

			var d float64
			switch edgeWeightType {
			case "CEIL_2D":
				d = math.Ceil(euclidean)
			default:
				d = euclidean
			}
			dist[i][j] = d
			dist[j][i] = d
		}
	}
	return
}

// readSolutionForTSPInstance scans dataset/solutions/TSP/solutions
// (a plain text file, no extension) and returns the known optimal tour
// length for the given instance.
func readSolutionForTSPInstance(instanceName string) (bestSolution float64, err error) {
	solutionFilePath := "dataset/solutions/TSP/solutions"
	file, err := os.Open(solutionFilePath)
	if err != nil {
		err = fmt.Errorf("error opening solutions file %q: %w", solutionFilePath, err)
		return
	}
	defer file.Close()

	scanner := bufio.NewScanner(file)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		parts := strings.SplitN(line, ":", 2)
		if len(parts) < 2 {
			continue
		}

		key := strings.TrimSpace(parts[0])
		if !strings.EqualFold(key, instanceName) {
			continue
		}
		valueField := strings.TrimSpace(parts[1])
		tokens := strings.Fields(valueField)
		if len(tokens) == 0 {
			err = fmt.Errorf("solution entry for %q has no numeric value", instanceName)
			return
		}

		bestSolution, err = strconv.ParseFloat(tokens[0], 64)
		if err != nil {
			err = fmt.Errorf("cannot parse solution value %q for instance %q: %w", tokens[0], instanceName, err)
		}
		return
	}

	if scanErr := scanner.Err(); scanErr != nil {
		err = fmt.Errorf("error reading solutions file: %w", scanErr)
		return
	}
	bestSolution = math.MaxFloat64 // If solution is not found in the file, return Huge value
	return
}
