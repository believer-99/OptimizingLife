package algorithm

import "testing"

func TestValidateRoute(t *testing.T) {
	cities := []int{3, 5, 9}
	if err := validateRoute([]int{9, 3, 5}, cities); err != nil {
		t.Fatal(err)
	}
	for _, bad := range [][]int{{3, 5}, {3, 3, 5}, {3, 5, 7}} {
		if validateRoute(bad, cities) == nil {
			t.Fatalf("expected error for %v", bad)
		}
	}
}
