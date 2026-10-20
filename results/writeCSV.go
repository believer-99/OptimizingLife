package results

import (
	"encoding/csv"
	"fmt"
	"os"
	"path/filepath"
)

// InstanceStats holds data for calculating summary statistics
type InstanceStats struct {
	NumCities       int
	NumSharedCities int
	Lengths         []float64
}

// SetupRawResultsCSV creates the file and writes the header
func SetupRawResultsCSV(filePath string) (*os.File, *csv.Writer, error) {
	if err := os.MkdirAll(filepath.Dir(filePath), os.ModePerm); err != nil {
		return nil, nil, err
	}
	file, err := os.Create(filePath)
	if err != nil {
		return nil, nil, err
	}
	writer := csv.NewWriter(file)
	writer.Write([]string{"InstanceName", "RunID", "NumCities", "NumAgents", "NumSharedCities", "BestRouteLength", "Error"})
	writer.Flush()
	return file, writer, nil
}

// WriteRawResult writes a single run's result to the CSV
func WriteRawResult(writer *csv.Writer, instanceName string, runID, numCities, numAgents, numSharedCities int, bestRouteLen float64, errStr string) {
	writer.Write([]string{
		instanceName,
		fmt.Sprintf("%d", runID),
		fmt.Sprintf("%d", numCities),
		fmt.Sprintf("%d", numAgents),
		fmt.Sprintf("%d", numSharedCities),
		fmt.Sprintf("%f", bestRouteLen),
		errStr,
	})
	writer.Flush()
}

// WriteSummaryCSV writes the aggregated summary to a CSV file
func WriteSummaryCSV(filePath string, numAgents int, instances []string, summaryData map[string]*InstanceStats) error {
	if err := os.MkdirAll(filepath.Dir(filePath), os.ModePerm); err != nil {
		return err
	}
	file, err := os.Create(filePath)
	if err != nil {
		return err
	}
	defer file.Close()

	writer := csv.NewWriter(file)
	defer writer.Flush()

	writer.Write([]string{"InstanceName", "NumCities", "NumAgents", "NumSharedCities", "BestRouteLength_Min", "BestRouteLength_Mean"})

	for _, instance := range instances {
		stats, exists := summaryData[instance]
		if !exists || len(stats.Lengths) == 0 {
			continue // Skip instances that failed entirely
		}

		// Calculate Min (Best) and Mean
		min := stats.Lengths[0]
		sum := 0.0
		for _, l := range stats.Lengths {
			if l < min {
				min = l
			}
			sum += l
		}
		mean := sum / float64(len(stats.Lengths))

		writer.Write([]string{
			instance,
			fmt.Sprintf("%d", stats.NumCities),
			fmt.Sprintf("%d", numAgents),
			fmt.Sprintf("%d", stats.NumSharedCities),
			fmt.Sprintf("%f", min),
			fmt.Sprintf("%f", mean),
		})
	}
	return nil
}
