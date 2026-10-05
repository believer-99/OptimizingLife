package results

import (
	"fmt"
	"os"
	"path/filepath"

	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/plotutil"
	"gonum.org/v1/plot/vg"
)

type TransferTracking struct {
	AgentID                    int
	PredictedRoute             []int
	PredictedRouteLength       float64
	ActualRouteLengths         []float64
	Converged                  bool
	TransferredCity            int
	StartIteration             int
	ConvergenceIteration       int
	ActualConvergedRoute       []int
	ActualConvergedRouteLength float64
}

func PlotConvergence(instanceName string, runID int, t *TransferTracking) error {
	diff := t.PredictedRouteLength - t.ActualConvergedRouteLength
	diffStr := fmt.Sprintf("Diff: %.2f", diff)

	fmt.Printf("--- Transfer Tracking Converged! Agent: %d, City: %d ---\n", t.AgentID, t.TransferredCity)
	fmt.Printf("Predicted Length: %.2f, Actual: %.2f (%s)\n", t.PredictedRouteLength, t.ActualConvergedRouteLength, diffStr)

	routesSame := len(t.PredictedRoute) == len(t.ActualConvergedRoute)
	if routesSame {
		for i, city := range t.PredictedRoute {
			if city != t.ActualConvergedRoute[i] {
				routesSame = false
				break
			}
		}
	}

	if !routesSame {
		fmt.Printf("Predicted Route: %v\n", t.PredictedRoute)
		fmt.Printf("Actual Route:    %v\n", t.ActualConvergedRoute)
	} else {
		fmt.Println("The actual route exactly matches the predicted route.")
	}
	fmt.Println("---------------------------------------------------------")

	p := plot.New()
	p.Title.Text = fmt.Sprintf("Convergence of Agent %d after getting city %d\n(Predicted vs Actual)\nRun %d - %s", t.AgentID, t.TransferredCity, runID, instanceName)
	p.X.Label.Text = "Iterations Since Transfer"
	p.Y.Label.Text = "Route Length"

	// Actual points
	pts := make(plotter.XYs, len(t.ActualRouteLengths))
	for i, length := range t.ActualRouteLengths {
		pts[i].X = float64(i + 1)
		pts[i].Y = length
	}

	// Predicted line (horizontal)
	predPts := make(plotter.XYs, len(t.ActualRouteLengths))
	for i := range t.ActualRouteLengths {
		predPts[i].X = float64(i + 1)
		predPts[i].Y = t.PredictedRouteLength
	}

	err := plotutil.AddLinePoints(p,
		"Actual Route Length", pts,
		"Predicted Route Length", predPts,
	)
	if err != nil {
		return err
	}

	outDir := "results"
	if err := os.MkdirAll(outDir, os.ModePerm); err != nil {
		return err
	}

	fileName := fmt.Sprintf("%s_run_%d_agent_%d_city_%d_convergence.png", instanceName, runID, t.AgentID, t.TransferredCity)
	outPath := filepath.Join(outDir, fileName)
	if err := p.Save(6*vg.Inch, 4*vg.Inch, outPath); err != nil {
		return err
	}

	return nil
}
