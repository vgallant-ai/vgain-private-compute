// Package logsink keeps an enclave's own output from ever blocking it.
//
// The production Kata policy denies ReadStreamRequest, so the host can never
// read a container's stdout or stderr, and nothing drains those pipes either:
// once about 94 KB is waiting, the next write blocks for good, and with it
// whatever goroutine or child process was writing (seen on a replica after
// about an hour, 3 Dec 2026). Capture swaps fds 1 and 2 for a pipe this
// process drains itself into a Sink: a byte-bounded queue that one goroutine
// forwards to the original stdout. When that goroutine is stuck the queue
// fills, and new output is dropped and counted, never waited on. This is the
// policy of Docker's non-blocking log mode (mode=non-blocking,
// max-buffer-size): output is best effort, the workload never stalls on it.
package logsink

import (
	"fmt"
	"io"
	"sync"
)

// DefaultMax is the queue bound: Docker's default max-buffer-size (1 MB).
const DefaultMax = 1 << 20

// Sink is an io.Writer that never blocks on its destination.
type Sink struct {
	mu      sync.Mutex
	ready   *sync.Cond
	q       [][]byte
	size    int // bytes queued, including the chunk being written
	max     int
	dropped uint64 // bytes refused because the queue was full
	out     io.Writer
}

// New starts a Sink that forwards to out, holding at most max bytes.
func New(out io.Writer, max int) *Sink {
	if max <= 0 {
		max = DefaultMax
	}
	s := &Sink{out: out, max: max}
	s.ready = sync.NewCond(&s.mu)
	go s.forward()
	return s
}

// Write queues a copy of p and returns at once. If p doesn't fit in what is
// left of the bound, it is dropped whole and counted. It never fails, so a
// logger never sees an error from it.
func (s *Sink) Write(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	s.mu.Lock()
	if s.size+len(p) > s.max {
		s.dropped += uint64(len(p))
		s.mu.Unlock()
		return len(p), nil
	}
	s.q = append(s.q, append([]byte(nil), p...))
	s.size += len(p)
	s.mu.Unlock()
	s.ready.Signal()
	return len(p), nil
}

// Dropped reports how many bytes have been dropped so far.
func (s *Sink) Dropped() uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.dropped
}

// forward is the only goroutine that touches out, so only it can block there.
func (s *Sink) forward() {
	var told uint64
	for {
		s.mu.Lock()
		for len(s.q) == 0 {
			s.ready.Wait()
		}
		b := s.q[0]
		s.q[0] = nil
		s.q = s.q[1:]
		d := s.dropped
		s.mu.Unlock()
		if d > told {
			fmt.Fprintf(s.out, "{\"level\":\"WARN\",\"msg\":\"logsink: output dropped\",\"bytes\":%d}\n", d-told)
			told = d
		}
		s.out.Write(b) //nolint:errcheck // best effort by design
		s.mu.Lock()
		s.size -= len(b)
		s.mu.Unlock()
	}
}
