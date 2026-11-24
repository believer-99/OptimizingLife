package algorithm

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/believer-99/MTP/heuristics"
)

// ClusterKey identifies a cluster by its sorted global city ids.
func ClusterKey(cities []int) string {
	c := append([]int(nil), cities...)
	sort.Ints(c)
	parts := make([]string, len(c))
	for i, v := range c {
		parts[i] = strconv.Itoa(v)
	}
	return strings.Join(parts, ",")
}

// ExportedRun is a clustering written by cmd/export (rl/data/<inst>/run<R>/meta.json).
type ExportedRun struct {
	Instance string
	Clusters [][]int // global city ids per cluster
}

func LoadExportedRun(dir string) (*ExportedRun, error) {
	b, err := os.ReadFile(filepath.Join(dir, "meta.json"))
	if err != nil {
		return nil, err
	}
	var m struct {
		Instance string `json:"instance"`
		Clusters []struct {
			Cities []int `json:"cities"`
		} `json:"clusters"`
	}
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	r := &ExportedRun{Instance: m.Instance}
	for _, c := range m.Clusters {
		r.Clusters = append(r.Clusters, c.Cities)
	}
	return r, nil
}

// RLPolicy serves routes computed offline by the Python model (routes JSON).
type RLPolicy struct {
	routes map[string][]int
	// PythonTotal is the total tour length Python reported (used for the parity check).
	PythonTotal float64
}

func LoadRLPolicy(routesFile string) (*RLPolicy, error) {
	b, err := os.ReadFile(routesFile)
	if err != nil {
		return nil, err
	}
	var f struct {
		Total    float64 `json:"total"`
		Clusters []struct {
			Route []int `json:"route"`
		} `json:"clusters"`
	}
	if err := json.Unmarshal(b, &f); err != nil {
		return nil, err
	}
	p := &RLPolicy{routes: map[string][]int{}, PythonTotal: f.Total}
	for _, c := range f.Clusters {
		p.routes[ClusterKey(c.Route)] = c.Route
	}
	return p, nil
}

func (p *RLPolicy) Name() string { return "rl-a2c-mlp" }

func (p *RLPolicy) Route(cities []int, dist [][]float64) ([]int, float64, error) {
	r, ok := p.routes[ClusterKey(cities)]
	if !ok {
		return nil, 0, fmt.Errorf("no RL route for this cluster (was the run exported with the same clustering?)")
	}
	return r, heuristics.ClosedLength(r, dist), nil
}
