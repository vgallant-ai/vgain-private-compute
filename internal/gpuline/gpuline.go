// Package gpuline is the GPU's waiting line.
//
// A request runs at once while the GPU has room: fewer than MaxRunning
// requests running and, if Capacity is set, their live context (prompt plus
// answer so far, in tokens) within it. Otherwise it waits in the line.
//
// The order of the line is the operator's. It publishes a rank per
// subscription (SetRanks), and when room frees the waiter with the lowest
// rank goes next; equal ranks go in arrival order, and a subscription the
// ranking leaves out ranks 0. With no ranking (none published, or too old)
// every rank is 0, so the line is first come, first served.
//
// The ranking decides only who waits longest when the GPU is full. It cannot
// admit more than the GPU has room for, reach a request's content, or shorten
// any request's own deadline. Selection is strict: the head waits for room
// rather than being overtaken by a smaller request, so a large prompt is
// never starved.
package gpuline

import (
	"context"
	"errors"
	"sync"
	"time"
)

type Config struct {
	Capacity   int64 // live-context tokens the GPU holds at once; 0 = no token limit
	MaxRunning int   // requests at once; 0 = no limit
}

type waiter struct {
	sub     string
	weight  int64
	seq     uint64
	since   time.Time
	ready   chan struct{}
	granted bool
}

type Line struct {
	cfg Config
	now func() time.Time

	mu      sync.Mutex
	used    int64
	running int
	seq     uint64
	q       []*waiter
	ranks   map[string]int64
}

func New(cfg Config) *Line { return &Line{cfg: cfg, now: time.Now} }

// ErrTimeout means the request waited until its deadline without room.
var ErrTimeout = errors.New("gpuline: waited too long")

// SetRanks replaces the operator's ranking; nil means arrival order.
func (l *Line) SetRanks(r map[string]int64) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.ranks = r
	l.dispatch()
}

// Busy reports whether new requests would wait (for the slot heartbeat, so
// a peer serves a request itself rather than pass it to a full GPU).
func (l *Line) Busy() bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	return len(l.q) > 0 || (l.cfg.MaxRunning > 0 && l.running >= l.cfg.MaxRunning)
}

// Waiter is one waiting request, as published for the operator's ranking.
type Waiter struct {
	SubscriptionID string `json:"subscription_id"`
	Tokens         int64  `json:"tokens"`    // the request's estimated live context
	WaitedMs       int64  `json:"waited_ms"` // a duration, so the reader needs no clock agreement
}

// Waiting lists the line in arrival order.
func (l *Line) Waiting() []Waiter {
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.now()
	out := make([]Waiter, 0, len(l.q))
	for _, w := range l.q {
		out = append(out, Waiter{SubscriptionID: w.sub, Tokens: w.weight, WaitedMs: now.Sub(w.since).Milliseconds()})
	}
	return out
}

func (l *Line) fits(w int64) bool {
	if l.cfg.MaxRunning > 0 && l.running >= l.cfg.MaxRunning {
		return false
	}
	return l.cfg.Capacity <= 0 || l.running == 0 || l.used+w <= l.cfg.Capacity
}

// Ticket is an admitted request's hold on the GPU.
type Ticket struct {
	l      *Line
	weight int64
	done   bool
}

// Acquire admits a request needing `weight` tokens of live context, waiting
// in line until ctx ends (ErrTimeout, or ctx.Err() if cancelled).
func (l *Line) Acquire(ctx context.Context, sub string, weight int64) (*Ticket, error) {
	l.mu.Lock()
	if len(l.q) == 0 && l.fits(weight) {
		l.grant(weight)
		l.mu.Unlock()
		return &Ticket{l: l, weight: weight}, nil
	}
	l.seq++
	w := &waiter{sub: sub, weight: weight, seq: l.seq, since: l.now(), ready: make(chan struct{})}
	l.q = append(l.q, w)
	l.dispatch()
	l.mu.Unlock()

	select {
	case <-w.ready:
		return &Ticket{l: l, weight: weight}, nil
	case <-ctx.Done():
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if w.granted { // granted while we were giving up: keep it
		return &Ticket{l: l, weight: weight}, nil
	}
	for i, x := range l.q {
		if x == w {
			l.q = append(l.q[:i], l.q[i+1:]...)
			break
		}
	}
	l.dispatch()
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return nil, ErrTimeout
	}
	return nil, ctx.Err()
}

func (l *Line) grant(w int64) {
	l.used += w
	l.running++
}

// dispatch admits waiters, lowest rank first (then arrival), while the head
// fits.
func (l *Line) dispatch() {
	for len(l.q) > 0 {
		best := 0
		br := l.ranks[l.q[0].sub]
		for i := 1; i < len(l.q); i++ {
			r := l.ranks[l.q[i].sub]
			if r < br || (r == br && l.q[i].seq < l.q[best].seq) {
				best, br = i, r
			}
		}
		w := l.q[best]
		if !l.fits(w.weight) {
			return // strict: the head waits for room
		}
		l.q = append(l.q[:best], l.q[best+1:]...)
		l.grant(w.weight)
		w.granted = true
		close(w.ready)
	}
}

// Grow sets the request's live context (prompt + answer so far). The GPU may
// go over capacity while requests grow; new admissions then wait.
func (t *Ticket) Grow(weight int64) {
	l := t.l
	l.mu.Lock()
	defer l.mu.Unlock()
	if t.done {
		return
	}
	d := weight - t.weight
	t.weight = weight
	l.used += d
	if d < 0 {
		l.dispatch()
	}
}

// Release returns the request's room. Safe to call twice.
func (t *Ticket) Release() {
	l := t.l
	l.mu.Lock()
	defer l.mu.Unlock()
	if t.done {
		return
	}
	t.done = true
	l.used -= t.weight
	l.running--
	l.dispatch()
}
