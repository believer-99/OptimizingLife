// Command compare runs the same exported FCM clusters through several RoutePolicies
// (NN, RL, ACO, ACO+2opt; no shared-city reallocation) and prints total tour lengths.
package main

import (
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"time"

	"github.com/believer-99/MTP/agent"
	"github.com/believer-99/MTP/algorithm"
	"github.com/believer-99/MTP/config"
	readDatset "github.com/believer-99/MTP/dataset/readDataset"
	"github.com/believer-99/MTP/problem"
)

type row struct {
	run                       string
	nn, rl, aco, acoOpt, rlOp float64
	pyTotal                   float64
	acoTime, acoOptTime       time.Duration
	err                       error
}

func total(m *problem.MATSP, ag []*agent.Agent, p algorithm.RoutePolicy) float64 {
	_, l := algorithm.SolveMATSP(m, ag, nil, nil, nil, nil, nil, 0, p)
	return l
}

func main() {
	log.SetOutput(io.Discard)
	data := flag.String("data", "rl/data", "export directory")
	routes := flag.String("routes", "routes_a2c_mlp.json", "RL routes file name inside each run dir")
	instances := flag.String("instances", "", "comma list; empty = all found")
	workers := flag.Int("workers", 6, "parallel runs")
	ants := flag.Int("ants", 30, "ACO ants per iteration")
	iters := flag.Int("iters", 100, "ACO iterations")
	adaptiveTau0 := flag.Bool("adaptive-tau0", false, "use standard ACS tau0 = 1/(n*L_nn) per cluster instead of fixed 0.1")
	flag.Parse()

	dirs, _ := filepath.Glob(filepath.Join(*data, "*", "run*"))
	sort.Strings(dirs)
	params := config.NewACSParams(1.00, 3.00, 0.07, 0.06, 0.60, *ants, *iters, 0.3)
	wallStart := time.Now()

	rows := make([]row, len(dirs))
	var wg sync.WaitGroup
	sem := make(chan struct{}, *workers)
	for i, d := range dirs {
		wg.Add(1)
		go func(i int, d string) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			r := &rows[i]
			r.run = filepath.Base(filepath.Dir(d)) + "/" + filepath.Base(d)
			if *instances != "" && !contains(*instances, filepath.Base(filepath.Dir(d))) {
				r.err = fmt.Errorf("skipped")
				return
			}
			run, err := algorithm.LoadExportedRun(d)
			if err != nil {
				r.err = err
				return
			}
			dist, _, ewt, n, name, _, err := readDatset.ParseOneTSPInstance(run.Instance)
			if err != nil {
				r.err = err
				return
			}
			m := problem.NewMATSP(dist, ewt, name, n, len(run.Clusters))
			var ag []*agent.Agent
			for k, c := range run.Clusters {
				ag = append(ag, agent.NewAgent(k, len(c), c, 0, nil))
			}
			r.nn = total(m, ag, algorithm.NearestNeighborPolicy{})
			rl, err := algorithm.LoadRLPolicy(filepath.Join(d, *routes))
			if err != nil {
				r.err = err
				return
			}
			r.rl, r.pyTotal = total(m, ag, rl), rl.PythonTotal
			rlOpt := algorithm.TwoOptPolicy{Inner: rl, MaxIter: 100}
			r.rlOp = total(m, ag, rlOpt)
			t0 := time.Now()
			tau0 := 0.1
			if *adaptiveTau0 {
				tau0 = 0 // signals ACOPolicy to compute 1/(n * L_nn) per cluster
			}
			aco := algorithm.NewCachedPolicy(algorithm.ACOPolicy{Params: params, Tau0: tau0})
			r.aco = total(m, ag, aco)
			r.acoTime = time.Since(t0)
			t1 := time.Now()
			r.acoOpt = total(m, ag, algorithm.TwoOptPolicy{Inner: aco, MaxIter: 100})
			r.acoOptTime = r.acoTime + time.Since(t1)
			fmt.Fprintf(os.Stderr, "done %s (ACO %v, ACO+2opt %v)\n", r.run, r.acoTime.Round(time.Millisecond), r.acoOptTime.Round(time.Millisecond))
		}(i, d)
	}
	wg.Wait()

	fmt.Printf("%-14s %9s %9s %9s %9s %9s %9s | %7s %7s %7s | %8s %8s\n",
		"run", "NN", "RL", "RL+2opt", "ACO", "ACO+2opt", "py-RL", "RL/NN", "RL/ACO", "RL2/AC2", "t_ACO", "t_AC2")
	for _, r := range rows {
		if r.err != nil {
			if r.err.Error() != "skipped" {
				fmt.Printf("%-14s error: %v\n", r.run, r.err)
			}
			continue
		}
		parity := ""
		if math.Abs(r.rl-r.pyTotal) > 1e-6*r.rl {
			parity = "  PARITY MISMATCH"
		}
		fmt.Printf("%-14s %9.0f %9.0f %9.0f %9.0f %9.0f %9.0f | %7.3f %7.3f %7.3f | %8v %8v%s\n",
			r.run, r.nn, r.rl, r.rlOp, r.aco, r.acoOpt, r.pyTotal, r.rl/r.nn, r.rl/r.aco, r.rlOp/r.acoOpt,
			r.acoTime.Round(100*time.Millisecond), r.acoOptTime.Round(100*time.Millisecond), parity)
	}
	fmt.Printf("\nTotal wall-clock time (ants=%d, iters=%d, adaptive_tau0=%v, workers=%d): %v\n",
		*ants, *iters, *adaptiveTau0, *workers, time.Since(wallStart).Round(100*time.Millisecond))
}

func contains(list, s string) bool {
	for _, x := range splitComma(list) {
		if x == s {
			return true
		}
	}
	return false
}

func splitComma(s string) []string {
	var out []string
	cur := ""
	for _, c := range s {
		if c == ',' {
			out = append(out, cur)
			cur = ""
		} else {
			cur += string(c)
		}
	}
	return append(out, cur)
}
