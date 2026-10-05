package results

import (
	"fmt"
	"math"
	"os"
	"path/filepath"

	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/plotutil"
	"gonum.org/v1/plot/vg"
)

type ticker20 struct{}

func (t ticker20) Ticks(min, max float64) []plot.Tick {
	var ticks []plot.Tick
	start := int(math.Floor(min/20)) * 20
	if float64(start) < min {
		start += 20
	}
	for i := start; float64(i) <= max; i += 20 {
		ticks = append(ticks, plot.Tick{Value: float64(i), Label: fmt.Sprintf("%d", i)})
	}
	return ticks
}

// PlotIterationResults plots the best route length over iterations.
func PlotIterationResults(instanceName string, runID int, bestRouteLengths []float64) error {
	p := plot.New()

	p.Title.Text = fmt.Sprintf("Best Route Length vs Iteration (%s - Run %d)", instanceName, runID)
	p.X.Label.Text = "Iteration Number"
	p.Y.Label.Text = "Best Route Length"

	// Add a custom ticker and a grid for clear distinguishment every 20 iterations
	p.X.Tick.Marker = ticker20{}
	p.Add(plotter.NewGrid())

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

	// Zoom in the Y-axis by setting min and max, ignoring the initial large values
	if len(bestRouteLengths) > 0 {
		minY := bestRouteLengths[0]

		startIndex := 0
		if len(bestRouteLengths) > 20 {
			startIndex = len(bestRouteLengths) / 10 // ignore first 10%
		}

		maxY := bestRouteLengths[startIndex]
		minY = bestRouteLengths[startIndex]

		for i := 0; i < len(bestRouteLengths); i++ {
			if bestRouteLengths[i] < minY {
				minY = bestRouteLengths[i]
			}
			if i >= startIndex && bestRouteLengths[i] > maxY {
				maxY = bestRouteLengths[i]
			}
		}

		margin := (maxY - minY) * 0.1
		if margin == 0 {
			margin = minY * 0.01
		}
		p.Y.Min = minY - margin
		p.Y.Max = maxY + margin
	}

	outDir := "results"
	if err := os.MkdirAll(outDir, os.ModePerm); err != nil {
		return err
	}

	outPath := filepath.Join(outDir, fmt.Sprintf("%s_run_%d_iteration_plot_MasterSlave_V2.png", instanceName, runID))
	if err := p.Save(6*vg.Inch, 4*vg.Inch, outPath); err != nil {
		return err
	}

	return nil
}
