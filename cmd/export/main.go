// Command export runs FCM clustering and dumps every cluster (plus shared-city
// memberships for MATSP reallocation) for the Python RL side.
//
// Layout: <out>/<instance>/run<R>/meta.json  and  cluster_<k>.bin
// cluster_<k>.bin = n*n little-endian float64 distances, row-major, local indices
// meta.json lists per-cluster global city ids/coords plus global coords, centroids,
// shared_cities, and shared_memberships for MATSP reallocation.
package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/believer-99/MTP/algorithm"
	readDatset "github.com/believer-99/MTP/dataset/readDataset"
	"github.com/believer-99/MTP/problem"
)

type clusterMeta struct {
	ID     int          `json:"id"`
	Size   int          `json:"size"`
	File   string       `json:"file"`
	Cities []int        `json:"cities"`
	Coords [][2]float64 `json:"coords"`
}

type instanceMeta struct {
	Instance          string               `json:"instance"`
	EdgeWeightType    string               `json:"edge_weight_type"`
	NumCities         int                  `json:"num_cities"`
	NumAgents         int                  `json:"num_agents"`
	Run               int                  `json:"run"`
	Coords            [][2]float64         `json:"coords"`
	Centroids         [][2]float64         `json:"centroids"`
	SharedCities      map[string][]int     `json:"shared_cities"`
	SharedMemberships map[string][]float64 `json:"shared_memberships"`
	Clusters          []clusterMeta        `json:"clusters"`
}

func writeMatrix(path string, dist [][]float64, ids []int) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	buf := make([]byte, 8)
	for _, i := range ids {
		for _, j := range ids {
			binary.LittleEndian.PutUint64(buf, math.Float64bits(dist[i][j]))
			if _, err := f.Write(buf); err != nil {
				return err
			}
		}
	}
	return nil
}

func main() {
	log.SetOutput(io.Discard) // silence FCM logs
	instancesFlag := flag.String("instances", "d657,pr1002,rl1889,pcb3038", "comma-separated TSPLIB instance names")
	numAgents := flag.Int("agents", 10, "number of clusters (agents)")
	runs := flag.Int("runs", 1, "independent FCM runs per instance (FCM is randomised)")
	out := flag.String("out", "rl/data", "output directory")
	flag.Parse()

	for _, name := range strings.Split(*instancesFlag, ",") {
		for r := 1; r <= *runs; r++ {
			dist, coords, ewt, n, _, _, err := readDatset.ParseOneTSPInstance(name)
			if err != nil {
				fmt.Fprintf(os.Stderr, "%s: parse error: %v\n", name, err)
				break
			}
			centroids, memValues, err := algorithm.ClusterFCM(coords, *numAgents)
			if err != nil {
				fmt.Fprintf(os.Stderr, "%s: fcm error: %v\n", name, err)
				continue
			}
			clusters := algorithm.ClusterCitiesByCentroid(coords, centroids)
			matsp := problem.NewMATSP(dist, ewt, name, n, *numAgents)
			sharedCities, _ := algorithm.CalculateSharedCities(matsp, memValues)

			dir := filepath.Join(*out, name, fmt.Sprintf("run%d", r))
			if err := os.MkdirAll(dir, 0o755); err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}

			allCoords := make([][2]float64, n)
			for i := 0; i < n; i++ {
				allCoords[i] = [2]float64{coords[i].X, coords[i].Y}
			}
			allCentroids := make([][2]float64, len(centroids))
			for k, c := range centroids {
				allCentroids[k] = [2]float64{c.X, c.Y}
			}
			scJSON := make(map[string][]int, len(sharedCities))
			smJSON := make(map[string][]float64, len(sharedCities))
			for cityID, agentIDs := range sharedCities {
				key := strconv.Itoa(cityID)
				scJSON[key] = agentIDs
				mems := make([]float64, len(agentIDs))
				for i, agID := range agentIDs {
					mems[i] = memValues[agID][cityID]
				}
				smJSON[key] = mems
			}

			meta := instanceMeta{
				Instance:          name,
				EdgeWeightType:    ewt,
				NumCities:         n,
				NumAgents:         *numAgents,
				Run:               r,
				Coords:            allCoords,
				Centroids:         allCentroids,
				SharedCities:      scJSON,
				SharedMemberships: smJSON,
			}
			sizes := make([]int, 0, len(clusters))
			for k, c := range clusters {
				ids := append([]int(nil), c...)
				sort.Ints(ids)
				file := fmt.Sprintf("cluster_%d.bin", k)
				if err := writeMatrix(filepath.Join(dir, file), dist, ids); err != nil {
					fmt.Fprintln(os.Stderr, err)
					os.Exit(1)
				}
				cm := clusterMeta{ID: k, Size: len(ids), File: file, Cities: ids}
				for _, id := range ids {
					cm.Coords = append(cm.Coords, [2]float64{coords[id].X, coords[id].Y})
				}
				meta.Clusters = append(meta.Clusters, cm)
				sizes = append(sizes, len(ids))
			}
			b, _ := json.MarshalIndent(meta, "", " ")
			if err := os.WriteFile(filepath.Join(dir, "meta.json"), b, 0o644); err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			sort.Ints(sizes)
			fmt.Printf("%-9s run%-2d n=%-5d shared=%-4d cluster sizes (sorted): %v\n",
				name, r, n, len(sharedCities), sizes)
		}
	}
}
