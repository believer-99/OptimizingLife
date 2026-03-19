package readDatset

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
)

// currently only focusing on reading one TSP problem at a time and returning its distance matrix, best route and total distance
func ReadOneTSPInstanceId(instanceId int) (numCities int, dist [][]float64, bestRouteLength float64, err error) {
	file, err := os.Open("dataset/TSPLIB/tsp_dataset.csv")
	if err != nil {
		fmt.Println("Error while opening file:", err)
		return
	}
	defer file.Close()
	reader := csv.NewReader(file)
	reader.Read() // Skip header row
	// linear scan for instanceId --> may not be the best but okay
	for {
		rowData, err := reader.Read()
		if err == io.EOF {
			fmt.Println("End of File error!")
			return 0, nil, 0.0, err
		}
		if err != nil {
			fmt.Println(" Error while reading the file!")
			return 0, nil, 0.0, err
		}
		rowInstanceId, err := strconv.Atoi(rowData[0])
		if err != nil {
			return 0, nil, 0.0, err
		}
		if rowInstanceId == instanceId {
			numCities, dist, bestRouteLength, err = extractDataFromInstanceIdRow(rowData)
			if err != nil {
				return 0, nil, 0.0, err // Propagate the error instead of crashing
			}
			break
		}
	}
	return numCities, dist, bestRouteLength, nil
}

func extractDataFromInstanceIdRow(row []string) (numCities int, dist [][]float64, bestRouteLength float64, err error) {
	numCities, err = strconv.Atoi(row[1])
	if err != nil {
		return 0, nil, 0.0, err
	}
	distStr := row[3]
	err = json.Unmarshal([]byte(distStr), &dist) // treating distMatrix String as Json , then parsing it as bytes due to mutability and then mapping it to dist
	if err != nil {
		return 0, nil, 0.0, fmt.Errorf("matrix parse error: %w", err)
	}
	// row[4] --> best route category - need to figure out what
	bestRouteLength, err = strconv.ParseFloat(row[5], 64)
	if err != nil {
		return 0, nil, 0.0, err
	}
	return numCities, dist, bestRouteLength, nil
}

func ReadOneTSPInstance(instanceName string) (numCities int, dist [][]float64, bestRouteLength float64, err error) {
	file, err := os.Open("dataset/TSPLIB/tsp_instances_dataset.csv")
	if err != nil {
		fmt.Println("Error while opening file:", err)
		return
	}
	defer file.Close()
	reader := csv.NewReader(file)
	reader.Read() // Skip header row
	// linear scan for instance name
	for {
		rowData, err := reader.Read()
		if err == io.EOF {
			fmt.Println("End of File error!")
			return 0, nil, 0.0, err
		}
		if err != nil {
			fmt.Println(" Error while reading the file!")
			return 0, nil, 0.0, err
		}
		rowInstanceId := rowData[0]
		if rowInstanceId == instanceName {
			numCities, dist, bestRouteLength, err = extractDataFromTSPInstanceRow(rowData)
			if err != nil {
				return 0, nil, 0.0, err // Propagate the error instead of crashing
			}
			break
		}
	}
	return numCities, dist, bestRouteLength, err
}

func extractDataFromTSPInstanceRow(row []string) (numCities int, dist [][]float64, bestRouteLength float64, err error) {
	numCities, err = strconv.Atoi(row[1])
	if err != nil {
		return 0, nil, 0.0, err
	}
	bestRouteLength, err = strconv.ParseFloat(row[2], 64)
	if err != nil {
		return 0, nil, 0.0, err
	}
	// row[3] --> best route category - need to figure out what
	// from row[4] till row[4+(numCities)*2 - 1] are the city coordinates
	cnt := 4
	cityCoords := make([][]float64, numCities)
	for i := range numCities {
		cityCoords[i] = make([]float64, 2)
	}
	for city := 1; city <= numCities; city++ {
		rowValue, err := strconv.ParseFloat(row[cnt], 64)
		if err != nil {
			return 0, nil, 0.0, err
		}
		cnt++
		colValue, err := strconv.ParseFloat(row[cnt], 64)
		if err != nil {
			return 0, nil, 0.0, err
		}
		cnt++
		cityCoords[city][0] = rowValue
		cityCoords[city][1] = colValue
	}
	// calculate distance matrix
	dist = make([][]float64, numCities)
	for i := 0; i < numCities; i++ {
		dist[i] = make([]float64, numCities)
		for j := i + 1; j < numCities; j++ {
			d := math.Hypot(cityCoords[i][0]-cityCoords[j][0], cityCoords[i][1]-cityCoords[j][1]) // calculating hypotenuse as the best way to efficiently compute sqrt
			dist[i][j] = d
			dist[j][i] = d // Mirroring optimization
		}
	}
	return numCities, dist, bestRouteLength, nil
}
