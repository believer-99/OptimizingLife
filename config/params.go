package config

type ACSParams struct {
	Alpha float64 // pheromone power
	Beta  float64 // heuristic power
	Phi   float64 // in local update, the pheromone decay coefficient
	Rho   float64 // in global update, the pheromone decay coefficient
	Q0    float64 // q<q0 --> exploitation, q>=q0 --> exploration
	Kappa float64 // in shared cities allocation, the pheromone transfer coefficient

	NumAnts       int
	NumIterations int
}

// To create a separate instance of parameters for usage in TSP
func NewACSParams(alpha float64, beta float64, phi float64, rho float64, qo float64, numAnts int, numIterations int, kappa float64) (params *ACSParams) {
	return &ACSParams{
		Alpha:         alpha,
		Beta:          beta,
		Phi:           phi,
		Rho:           rho,
		Q0:            qo,
		NumAnts:       numAnts,
		NumIterations: numIterations,
		Kappa:         kappa,
	}
}
