package heuristics

import "github.com/believer-99/MTP/problem"

type Heuristics struct {
	Eta float64 // 1/dist(i,j)^Beta for the pseudo probabilistic part of Ant route creation (choosing city)
}

// Getter to change the heuristic for every problem - currently not required
// func NewHeuristics(eta float64) (heuristic *Heuristics) {
// 	return &Heuristics{
// 		Eta: eta,
// 	}
// }

func GetEta(tsp *problem.TSP, i int, j int) float64 {
	return 1 / (tsp.GetDistance(i, j))
}
