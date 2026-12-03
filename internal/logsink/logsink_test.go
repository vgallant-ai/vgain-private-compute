package logsink

import (
	"bytes"
	"io"
	"sync"
	"testing"
	"time"
)

// stuck is a destination that never returns, like a pipe nobody reads.
type stuck struct{ hold chan struct{} }

func (w stuck) Write(p []byte) (int, error) { <-w.hold; return len(p), nil }

func TestWriteNeverWaitsForAStuckDestination(t *testing.T) {
	w := stuck{make(chan struct{})}
	defer close(w.hold)
	s := New(w, 64<<10)
	line := bytes.Repeat([]byte("x"), 205)
	done := make(chan struct{})
	go func() {
		for i := 0; i < 50_000; i++ { // ~10 MB, over 100 times the bound
			if n, err := s.Write(line); n != len(line) || err != nil {
				t.Errorf("Write = %d, %v", n, err)
				break
			}
		}
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("Write blocked behind a stuck destination")
	}
	if d := s.Dropped(); d < 9<<20 {
		t.Fatalf("dropped %d bytes, want nearly all of ~10 MB", d)
	}
}

type locked struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (l *locked) Write(p []byte) (int, error) { l.mu.Lock(); defer l.mu.Unlock(); return l.b.Write(p) }
func (l *locked) String() string              { l.mu.Lock(); defer l.mu.Unlock(); return l.b.String() }

func TestForwardsInOrderAndReportsDrops(t *testing.T) {
	var out locked
	s := New(&out, 1<<20)
	for _, l := range []string{"a\n", "b\n", "c\n"} {
		io.WriteString(s, l)
	}
	waitFor(t, func() bool { return out.String() == "a\nb\nc\n" })

	// Fill the bound behind a stuck destination, then free it: the next
	// forwarded output starts with a note of how much was dropped.
	w := stuck{make(chan struct{})}
	s2 := New(io.MultiWriter(w, &out), 10)
	io.WriteString(s2, "0123456789") // taken by the forwarder, which then sticks
	waitFor(t, func() bool { s2.mu.Lock(); defer s2.mu.Unlock(); return len(s2.q) == 0 })
	io.WriteString(s2, "dropped") // the stuck chunk still counts: no room
	close(w.hold)
	waitFor(t, func() bool { s2.mu.Lock(); defer s2.mu.Unlock(); return s2.size == 0 })
	io.WriteString(s2, "next\n")
	waitFor(t, func() bool {
		return bytes.HasSuffix([]byte(out.String()), []byte("{\"level\":\"WARN\",\"msg\":\"logsink: output dropped\",\"bytes\":7}\nnext\n"))
	})
}

func waitFor(t *testing.T, ok func() bool) {
	t.Helper()
	for end := time.Now().Add(5 * time.Second); time.Now().Before(end); time.Sleep(5 * time.Millisecond) {
		if ok() {
			return
		}
	}
	t.Fatal("condition not met in 5 s")
}
