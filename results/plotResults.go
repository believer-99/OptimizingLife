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

// PlotIterationResults plots the best route length over iterations.
func PlotIterationResults(instanceName string, runID int, bestRouteLengths []float64) error {
	p := plot.New()

	p.Title.Text = fmt.Sprintf("Best Route Length vs Iteration (%s - Run %d)", instanceName, runID)
	p.X.Label.Text = "Iteration Number"
	p.Y.Label.Text = "Best Route Length"

	pts := make(plotter.XYs, len(bestRouteLengths))
	for i, length := range bestRouteLengths {
		pts[i].X = float64(i + 1)
		pts[i].Y = length
	}

	err := plotutil.AddLinePoints(p,
		"Best Route Length", pts,
	)
	if err != nil {
		return err
	}

	outDir := "results"
	if err := os.MkdirAll(outDir, os.ModePerm); err != nil {
		return err
	}

	outPath := filepath.Join(outDir, fmt.Sprintf("%s_run_%d_iteration_plot_ProposedPheromoneTransfer.png", instanceName, runID))
	if err := p.Save(6*vg.Inch, 4*vg.Inch, outPath); err != nil {
		return err
	}

	return nil
}
