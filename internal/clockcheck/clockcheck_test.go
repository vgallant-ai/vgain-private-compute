package clockcheck

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"os"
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
