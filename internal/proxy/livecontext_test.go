package proxy

import "testing"

func TestLiveContext(t *testing.T) {
	for _, c := range []struct{ admitted, est, final, want int }{
		{0, 0, 900, 900},         // limiter unavailable: the request alone
		{5000, 1000, 1500, 5500}, // grew past its estimate
		{5000, 1000, 400, 5000},  // smaller than estimated: the admitted total stands
		{1000, 1000, 3000, 3000}, // alone
		{0, 1000, 0, 0},          // failed before any usage
	} {
		if got := liveContext(c.admitted, c.est, c.final); got != c.want {
			t.Errorf("liveContext(%d, %d, %d) = %d, want %d", c.admitted, c.est, c.final, got, c.want)
		}
	}
}
