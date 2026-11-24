package main

import (
	"fmt"
	"io"
	"log"
	"os"
	"sync"
	"time"

	"github.com/believer-99/MTP/algorithm"
	"github.com/believer-99/MTP/config"
	readDatset "github.com/believer-99/MTP/dataset/readDataset"
	"github.com/believer-99/MTP/problem"
	"github.com/believer-99/MTP/results"
)

var appLog = log.New(os.Stdout, "", log.LstdFlags)

// Job represents a single execution of the MATSP solver for a specific instance.
type Job struct {
	InstanceName string
	RunID        int
	NumAgents    int
}

// Result captures the output of a single Job.
type Result struct {
	InstanceName    string
	RunID           int
	NumCities       int
	NumAgents       int
	NumSharedCities int
	BestRouteLen    float64
	Error           error
}

func solveMATSPInstance(job Job, params *config.ACSParams) Result {
	res := Result{
		InstanceName: job.InstanceName,
		RunID:        job.RunID,
		NumAgents:    job.NumAgents,
	}

	dist, cityCoords, edgeWeightType, numCities, TSPName, _, err := readDatset.ParseOneTSPInstance(job.InstanceName)
	if err != nil {
		res.Error = fmt.Errorf("parsing error: %w", err)
		return res
	}
	res.NumCities = numCities

	centroids, memValues, err := algorithm.ClusterFCM(cityCoords, job.NumAgents)
	if err != nil {
		res.Error = fmt.Errorf("clustering error: %w", err)
		return res
	}

	matsp := problem.NewMATSP(dist, edgeWeightType, TSPName, numCities, job.NumAgents)
	sharedCities, _ := algorithm.CalculateSharedCities(matsp, memValues)
	res.NumSharedCities = len(sharedCities)
	clusters := algorithm.ClusterCitiesByCentroid(cityCoords, centroids)
	tau0Values := algorithm.CalculateOriginalGreedyBestSolutionForClusters(clusters, dist)
	agents, cityMaps, CityAgentMap := algorithm.AgentClusterAllocation(clusters, numCities, tau0Values)
	distIndex := algorithm.CreateDistanceIndex(job.NumAgents, numCities, dist, agents)

	_, bestRouteLength := algorithm.SolveMATSP(matsp, agents, cityMaps, params, sharedCities, CityAgentMap, distIndex, job.RunID, algorithm.NearestNeighborPolicy{})
	res.BestRouteLen = bestRouteLength

	return res
}

// worker is a goroutine that constantly pulls jobs from the jobs channel, executes them,
// and sends the output to the results channel.
func worker(id int, jobs <-chan Job, resultsChan chan<- Result, params *config.ACSParams, wg *sync.WaitGroup, runsPerInstance int) {
	defer wg.Done()
	for job := range jobs {
		appLog.Printf("Worker %d starting job: %s (Run %d/%d)\n", id, job.InstanceName, job.RunID, runsPerInstance)
		startTime := time.Now()

		res := solveMATSPInstance(job, params)

		appLog.Printf("Worker %d finished job: %s (Run %d/%d) in %v\n", id, job.InstanceName, job.RunID, runsPerInstance, time.Since(startTime))
		resultsChan <- res
	}
}

func main() {
	// Disable default logger to silence FCM epsilon logs
	log.SetOutput(io.Discard)

	// The 15 instances in the base paper
	// instances := []string{
	// 	"d657", "u724", "dsj1000", "pr1002", "u1060",
	// 	"d1291", "rl1304", "rl1323", "nrw1379", "vm1748",
	// 	"rl1889", "u1817", "u2152", "pr2392", "pcb3038",
	// }
	instances := []string{
		"d657", "pr1002",
		"rl1889", "pcb3038",
	}

	runsPerInstance := 5
	numAgents := 10
	maxWorkers := 5

	// Global ACO params
	params := config.NewACSParams(1.00, 3.00, 0.07, 0.06, 0.60, 30, 100, 0.3)

	allRunsFile, allRunsWriter, err := results.SetupRawResultsCSV("results/results_all_runs_ProposedPheromoneTransfer.csv")
	if err != nil {
		appLog.Fatalf("Failed to setup raw results CSV: %v", err)
	}
	defer allRunsFile.Close()

	totalJobs := len(instances) * runsPerInstance

	// Create buffered channels
	jobs := make(chan Job, totalJobs)
	resultsChan := make(chan Result, totalJobs)

	var wg sync.WaitGroup

	// 2. Start the Worker Pool
	for w := 1; w <= maxWorkers; w++ {
		wg.Add(1)
		go worker(w, jobs, resultsChan, params, &wg, runsPerInstance)
	}

	// 3. Dispatch all jobs into the channel
	for _, instance := range instances {
		for r := 1; r <= runsPerInstance; r++ {
			jobs <- Job{
				InstanceName: instance,
				RunID:        r,
				NumAgents:    numAgents,
			}
		}
	}
	// Close the jobs channel to signal to the workers that no more jobs are coming.
	close(jobs)

	// 4. Start a goroutine to wait for all workers to finish, then close the results channel
	go func() {
		wg.Wait()
		close(resultsChan)
	}()

	summaryData := make(map[string]*results.InstanceStats)
	completedJobs := 0

	// 5. Collect results sequentially on the main thread
	// This loop will run until the results channel is closed (which happens when all workers finish)
	for res := range resultsChan {
		completedJobs++
		appLog.Printf("Progress: %d/%d (%.1f%%) | Result for %s (Run %d): %f | SharedCities: %d",
			completedJobs, totalJobs, float64(completedJobs)/float64(totalJobs)*100,
			res.InstanceName, res.RunID, res.BestRouteLen, res.NumSharedCities)

		errStr := ""
		if res.Error != nil {
			errStr = res.Error.Error()
		}

		// Write to raw CSV immediately using the new package
		results.WriteRawResult(allRunsWriter, res.InstanceName, res.RunID, res.NumCities, res.NumAgents, res.NumSharedCities, res.BestRouteLen, errStr)

		// Store data in memory for summary calculations, ignoring failed runs
		if res.Error == nil {
			if _, exists := summaryData[res.InstanceName]; !exists {
				summaryData[res.InstanceName] = &results.InstanceStats{
					NumCities:       res.NumCities,
					NumSharedCities: res.NumSharedCities,
					Lengths:         make([]float64, 0, runsPerInstance),
				}
			}
			summaryData[res.InstanceName].Lengths = append(summaryData[res.InstanceName].Lengths, res.BestRouteLen)
		}
	}

	// 6. Write the summary CSV file using the new package
	err = results.WriteSummaryCSV("results/results_summary_ProposedPheromoneTransfer.csv", numAgents, instances, summaryData)
	if err != nil {
		appLog.Fatalf("Failed to write summary CSV: %v", err)
	}

	fmt.Println("\nAll runs completed successfully. Results written to 'results/results_all_runs.csv' and 'results/results_summary.csv'")
}
