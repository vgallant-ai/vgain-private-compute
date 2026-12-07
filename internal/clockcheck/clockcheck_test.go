package clockcheck

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"os"
	"strings"
	"testing"
	"time"
)

func fake(offs map[string]time.Duration) func(context.Context, string) (time.Duration, error) {
	return func(_ context.Context, s string) (time.Duration, error) {
		o, ok := offs[s]
		if !ok {
			return 0, errors.New("no answer")
		}
		return o, nil
	}
}

func TestCheck(t *testing.T) {
	servers := []string{"a", "b", "c"}
	cases := []struct {
		name string
		offs map[string]time.Duration
		ok   bool
	}{
		{"all close", map[string]time.Duration{"a": 30 * time.Second, "b": 31 * time.Second, "c": 29 * time.Second}, true},
		{"one liar outvoted", map[string]time.Duration{"a": 30 * time.Second, "b": 31 * time.Second, "c": -time.Hour}, true},
		{"two of three answer", map[string]time.Duration{"a": time.Second, "c": 2 * time.Second}, true},
		{"only one answers", map[string]time.Duration{"a": time.Second}, false},
		{"clock far back", map[string]time.Duration{"a": 2 * time.Hour, "b": 2 * time.Hour, "c": 2 * time.Hour}, false},
		{"clock ahead", map[string]time.Duration{"a": -61 * time.Second, "b": -61 * time.Second}, false},
	}
	for _, tc := range cases {
		c := &Checker{Servers: servers, Query: fake(tc.offs)}
		err := c.Check(context.Background())
		if (err == nil) != tc.ok || c.OK() != tc.ok || c.Last().OK != tc.ok {
			t.Fatalf("%s: err %v OK %v", tc.name, err, c.OK())
		}
	}
}

// A pass lasts Grace; servers going quiet keeps it until then, but servers
// that answer with a bad offset end it at once.
func TestGraceAndFailFast(t *testing.T) {
	offs := map[string]time.Duration{"a": 0, "b": 0}
	c := &Checker{Servers: []string{"a", "b"}, Grace: 80 * time.Millisecond, Query: fake(offs)}
	if c.OK() {
		t.Fatal("OK before any check")
	}
	if err := c.Check(context.Background()); err != nil {
		t.Fatal(err)
	}
	delete(offs, "a")
	delete(offs, "b")
	if c.Check(context.Background()) == nil || !c.OK() {
		t.Fatal("silence should keep the pass within Grace")
	}
	time.Sleep(100 * time.Millisecond)
	if c.OK() {
		t.Fatal("pass outlived Grace")
	}
	offs["a"], offs["b"] = 0, 0
	c.Check(context.Background())
	offs["a"], offs["b"] = time.Hour, time.Hour
	if c.Check(context.Background()) == nil || c.OK() {
		t.Fatal("a bad clock must fail at once")
	}
}

// Step moves a clock that a quorum agrees is off, then checks again; it
// never acts on a lone or split answer, or on a small offset.
func TestStep(t *testing.T) {
	cases := []struct {
		name    string
		offs    map[string]time.Duration
		step    time.Duration // 0: no step
		ok      bool
		stepErr error
	}{
		{"booted 65 s behind", map[string]time.Duration{"a": 65 * time.Second, "b": 65100 * time.Millisecond, "c": 64900 * time.Millisecond}, 65 * time.Second, true, nil},
		{"ahead, one server silent", map[string]time.Duration{"a": -90 * time.Second, "c": -90 * time.Second}, -90 * time.Second, true, nil},
		{"one liar outvoted", map[string]time.Duration{"a": 70 * time.Second, "b": 70 * time.Second, "c": -time.Hour}, 70 * time.Second, true, nil},
		{"small offset left alone", map[string]time.Duration{"a": 500 * time.Millisecond, "b": 600 * time.Millisecond}, 0, true, nil},
		{"only one answers", map[string]time.Duration{"a": 2 * time.Hour}, 0, false, nil},
		{"two disagree", map[string]time.Duration{"a": 70 * time.Second, "c": 2 * time.Hour}, 0, false, nil},
		{"step refused", map[string]time.Duration{"a": 70 * time.Second, "b": 70 * time.Second}, 0, false, errors.New("operation not permitted")},
	}
	for _, tc := range cases {
		offs := map[string]time.Duration{}
		for k, v := range tc.offs {
			offs[k] = v
		}
		var got time.Duration
		c := &Checker{Servers: []string{"a", "b", "c"}, Query: fake(offs), Step: func(d time.Duration) error {
			if tc.stepErr != nil {
				return tc.stepErr
			}
			got += d
			for k := range offs { // our clock moved, so every server now sees it closer
				offs[k] -= d
			}
			return nil
		}}
		err := c.Check(context.Background())
		if got != tc.step || (err == nil) != tc.ok || c.OK() != tc.ok {
			t.Fatalf("%s: stepped %v, err %v", tc.name, got, err)
		}
		if (tc.step != 0) != (c.Last().Stepped != "") {
			t.Fatalf("%s: result %+v", tc.name, c.Last())
		}
		if tc.stepErr != nil && !strings.Contains(err.Error(), "stepping the clock failed") {
			t.Fatalf("%s: %v", tc.name, err)
		}
	}
}

// The real servers, when the network allows (VPC_TEST_NTS=1).
func TestLiveServers(t *testing.T) {
	if os.Getenv("VPC_TEST_NTS") == "" {
		t.Skip("VPC_TEST_NTS not set")
	}
	c := &Checker{Log: slog.New(slog.NewTextHandler(io.Discard, nil))}
	if err := c.Check(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Logf("%+v", c.Last())
}
