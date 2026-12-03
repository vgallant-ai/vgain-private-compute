package home

import (
	"context"
	"encoding/json"
	"log/slog"
	"strconv"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/vgallant-ai/vgain-private-compute/internal/gpuline"
)

// LineSync publishes this GPU's waiting line and reads the operator's
// ranking of it (package gpuline). The waiting line goes to Valkey as
// subscription IDs, estimated sizes and waiting times; nothing of a request's
// content. If the ranking can't be read for Stale, the line falls back to
// arrival order.
type LineSync struct {
	RDB      *redis.Client
	Self     string
	Waiting  func() []gpuline.Waiter
	SetRanks func(map[string]int64)
	Log      *slog.Logger
	Every    time.Duration // 1 s
	Stale    time.Duration // 10 s
}

const (
	waitKey = "vpc:wait:" // + slot: this GPU's waiting line, JSON
	rankKey = "vpc:rank"  // subscription → rank, written by the operator with a short expiry
)

func (f *LineSync) Run(ctx context.Context) {
	every, stale := f.Every, f.Stale
	if every <= 0 {
		every = time.Second
	}
	if stale <= 0 {
		stale = 10 * time.Second
	}
	tk := time.NewTicker(every)
	defer tk.Stop()
	lastOK, dropped := time.Now(), false
	for {
		if f.once(ctx, every) {
			lastOK, dropped = time.Now(), false
		} else if !dropped && time.Since(lastOK) > stale {
			f.SetRanks(nil)
			dropped = true
			f.Log.Warn("operator ranking unavailable, GPU line in arrival order")
		}
		select {
		case <-ctx.Done():
			return
		case <-tk.C:
		}
	}
}

// once publishes the line and applies the ranking; false if Valkey failed.
func (f *LineSync) once(ctx context.Context, every time.Duration) bool {
	ctx, cancel := context.WithTimeout(ctx, every)
	defer cancel()
	w := f.Waiting()
	var err error
	if len(w) == 0 {
		err = f.RDB.Del(ctx, waitKey+f.Self).Err()
	} else {
		b, _ := json.Marshal(w)
		err = f.RDB.Set(ctx, waitKey+f.Self, b, 5*every).Err()
	}
	if err != nil {
		f.Log.Warn("GPU line not published", "err", err)
	}
	m, err := f.RDB.HGetAll(ctx, rankKey).Result()
	if err != nil {
		f.Log.Warn("operator ranking not read", "err", err)
		return false
	}
	ranks := make(map[string]int64, len(m))
	for k, v := range m {
		if n, err := strconv.ParseInt(v, 10, 64); err == nil {
			ranks[k] = n
		}
	}
	f.SetRanks(ranks) // an expired ranking reads as empty: arrival order
	return true
}
