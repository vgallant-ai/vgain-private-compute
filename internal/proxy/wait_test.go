package proxy

import (
	"context"
	"io"
	"log/slog"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/vgallant-ai/vgain-private-compute/internal/gpuline"
	"github.com/vgallant-ai/vgain-private-compute/internal/limits"
)

// The GPU line's deadline counts from arrival (GPUWait); a request a peer
// passed on waits only HopGPUWait. Either way a full GPU answers 503
// server_overloaded with Retry-After. The limiter points at a closed port, so
// it fails open and only the GPU line decides.
func TestGPUWaitDeadlines(t *testing.T) {
	line := gpuline.New(gpuline.Config{MaxRunning: 1})
	hold, err := line.Acquire(context.Background(), "other", 1)
	if err != nil {
		t.Fatal(err)
	}
	defer hold.Release()
	p := &Proxy{
		Lim:  limits.New(redis.NewClient(&redis.Options{Addr: "127.0.0.1:1", MaxRetries: -1})),
		Line: line, Slot: "r00", PublicModel: "vgain/test", MaxBody: 1 << 20,
		Budget: 131072, MaxOutput: 32768, ImageTokens: 1500,
		QueueWait: 2 * time.Second, GPUWait: 400 * time.Millisecond, HopGPUWait: 100 * time.Millisecond,
		Log: slog.New(slog.NewTextHandler(io.Discard, nil)),
	}
	body := `{"model":"vgain/test","messages":[{"role":"user","content":"hi"}]}`
	cases := []struct {
		name     string
		c        Caller
		min, max time.Duration
	}{
		{"direct", Caller{Sub: "s1", Arrived: time.Now()}, 350 * time.Millisecond, 900 * time.Millisecond},
		{"arrived earlier", Caller{Sub: "s1", Arrived: time.Now().Add(-300 * time.Millisecond)}, 50 * time.Millisecond, 500 * time.Millisecond},
		{"hop", Caller{Sub: "s1", Arrived: time.Now().Add(-10 * time.Second), Hop: true}, 80 * time.Millisecond, 600 * time.Millisecond},
		{"no arrival time", Caller{Sub: "s1"}, 350 * time.Millisecond, 900 * time.Millisecond},
	}
	for _, tc := range cases {
		if tc.name == "arrived earlier" {
			tc.c.Arrived = time.Now().Add(-300 * time.Millisecond)
		}
		rec := httptest.NewRecorder()
		t0 := time.Now()
		p.ChatCompletions(rec, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body)), tc.c)
		d := time.Since(t0)
		if rec.Code != 503 || !strings.Contains(rec.Body.String(), "server_overloaded") {
			t.Fatalf("%s: got %d %s", tc.name, rec.Code, rec.Body.String())
		}
		if rec.Header().Get("Retry-After") != "5" {
			t.Fatalf("%s: Retry-After %q", tc.name, rec.Header().Get("Retry-After"))
		}
		if d < tc.min || d > tc.max {
			t.Fatalf("%s: waited %v, want %v..%v", tc.name, d, tc.min, tc.max)
		}
	}
}
