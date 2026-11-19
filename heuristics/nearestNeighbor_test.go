package heuristics

import "testing"

func TestNearestNeighbor(t *testing.T) {
	// 4 cities on a line at x=0,1,2,3 (global ids 10..13 inside an 14-city matrix)
	d := make([][]float64, 14)
	for i := range d {
		d[i] = make([]float64, 14)
		for j := range d[i] {
			d[i][j] = float64(abs(i - j))
		}
	}
	cities := []int{10, 11, 12, 13}
	r := NearestNeighbor(cities, d, 10)
	want := []int{10, 11, 12, 13}
	for i := range want {
		if r[i] != want[i] {
			t.Fatalf("got %v want %v", r, want)
		}
	}
	if l := ClosedLength(r, d); l != 6 {
		t.Fatalf("length %v want 6", l)
	}
	if _, l := BestNearestNeighbor(cities, d); l != 6 {
		t.Fatalf("best length %v want 6", l)
	}
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}
