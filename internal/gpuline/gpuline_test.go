package gpuline

import (
	"context"
	"errors"
	"testing"
	"time"
)

func acquireAsync(l *Line, sub string, w int64) chan *Ticket {
	ch := make(chan *Ticket, 1)
	go func() {
		t, err := l.Acquire(context.Background(), sub, w)
		if err == nil {
			ch <- t
		}
	}()
	return ch
}

func waitQueued(t *testing.T, l *Line, n int) {
	t.Helper()
	for i := 0; i < 200; i++ {
		l.mu.Lock()
		q := len(l.q)
		l.mu.Unlock()
		if q == n {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("line never reached %d", n)
}

func next(t *testing.T, chs map[string]chan *Ticket) (string, *Ticket) {
	t.Helper()
	deadline := time.After(2 * time.Second)
	for {
		for name, ch := range chs {
			select {
			case tk := <-ch:
				delete(chs, name)
				return name, tk
			default:
			}
		}
		select {
		case <-deadline:
			t.Fatal("nobody admitted")
		case <-time.After(2 * time.Millisecond):
		}
	}
}

// With no ranking the line is first come, first served.
func TestArrivalOrderWithoutRanks(t *testing.T) {
	l := New(Config{MaxRunning: 1})
	hold, _ := l.Acquire(context.Background(), "x", 1)
	chs := map[string]chan *Ticket{}
	for i, sub := range []string{"a", "b", "c"} {
		chs[sub] = acquireAsync(l, sub, 1)
		waitQueued(t, l, i+1)
	}
	if !l.Busy() {
		t.Fatal("not busy with a line")
	}
	w := l.Waiting()
	if len(w) != 3 || w[0].SubscriptionID != "a" || w[2].SubscriptionID != "c" || w[0].Tokens != 1 {
		t.Fatalf("waiting %+v", w)
	}
	hold.Release()
	for _, want := range []string{"a", "b", "c"} {
		got, tk := next(t, chs)
		if got != want {
			t.Fatalf("admitted %s, want %s", got, want)
		}
		tk.Release()
	}
	if l.Busy() {
		t.Fatal("busy when empty")
	}
}

// The operator's ranks order the line, lowest first; an unranked
// subscription ranks 0; equal ranks go by arrival. Dropping the ranking
// returns to arrival order.
func TestRanksOrder(t *testing.T) {
	l := New(Config{MaxRunning: 1})
	hold, _ := l.Acquire(context.Background(), "x", 1)
	chs := map[string]chan *Ticket{}
	for i, sub := range []string{"heavy", "mid", "new", "mid2"} {
		chs[sub] = acquireAsync(l, sub, 1)
		waitQueued(t, l, i+1)
	}
	l.SetRanks(map[string]int64{"heavy": 900, "mid": 50, "mid2": 50})
	hold.Release()
	for _, want := range []string{"new", "mid", "mid2", "heavy"} {
		got, tk := next(t, chs)
		if got != want {
			t.Fatalf("admitted %s, want %s", got, want)
		}
		tk.Release()
	}

	hold, _ = l.Acquire(context.Background(), "x", 1)
	l.SetRanks(map[string]int64{"a": 9})
	for i, sub := range []string{"a", "b"} {
		chs[sub] = acquireAsync(l, sub, 1)
		waitQueued(t, l, i+1)
	}
	l.SetRanks(nil)
	hold.Release()
	if got, tk := next(t, chs); got != "a" {
		t.Fatalf("admitted %s, want a (arrival order once the ranking is gone)", got)
	} else {
		tk.Release()
	}
	_, tk := next(t, chs)
	tk.Release()
}

// The token capacity is strict: the head waits for room and a smaller
// request behind it is not admitted first; shrinking a ticket frees room.
func TestCapacityStrictAndGrow(t *testing.T) {
	l := New(Config{Capacity: 100})
	a, _ := l.Acquire(context.Background(), "a", 60)
	chs := map[string]chan *Ticket{"big": acquireAsync(l, "big", 70)}
	waitQueued(t, l, 1)
	chs["small"] = acquireAsync(l, "small", 10)
	waitQueued(t, l, 2)
	select { // strict: small (10) would fit, but big is ahead of it
	case <-chs["small"]:
		t.Fatal("small overtook the head")
	case <-time.After(50 * time.Millisecond):
	}
	a.Grow(20) // 20 + 70 + 10 fits: both go
	_, tb := next(t, chs)
	_, ts := next(t, chs)
	a.Release()
	a.Release() // twice is safe
	tb.Release()
	ts.Release()
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.used != 0 || l.running != 0 {
		t.Fatalf("used %d running %d after all released", l.used, l.running)
	}
}

// A waiter whose deadline passes leaves the line with ErrTimeout and does
// not hold up the others.
func TestTimeout(t *testing.T) {
	l := New(Config{MaxRunning: 1})
	hold, _ := l.Acquire(context.Background(), "x", 1)
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, err := l.Acquire(ctx, "a", 1); !errors.Is(err, ErrTimeout) {
		t.Fatalf("err %v", err)
	}
	if len(l.Waiting()) != 0 {
		t.Fatal("timed-out waiter still in line")
	}
	hold.Release()
	tk, err := l.Acquire(context.Background(), "b", 1)
	if err != nil {
		t.Fatal(err)
	}
	tk.Release()
}
