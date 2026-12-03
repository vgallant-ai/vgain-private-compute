// Package home keeps each subscription on one GPU.
//
//   - The table (subscription → slot) lives in Valkey. The operator assigns
//     it; a subscription without a home is served where it lands.
//   - Each slot heartbeats its pod address and whether its GPU line is busy.
//   - A request that lands on the other slot is passed home over TLS, after
//     the home enclave's attestation was checked against this enclave's own
//     measurements (Forwarder).
//   - If home is down or busy, the request is served where it landed: the
//     bounded-load rule of Mirrokni, Thorup and Zadimoghaddam, "Consistent
//     Hashing with Bounded Loads" (SODA 2018).
//
// Only subscription IDs, slot names, pod addresses and the waiting line's
// subscription IDs, sizes and waiting times go to Valkey (LineSync).
package home

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"time"

	"github.com/redis/go-redis/v9"
)

const (
	tableKey  = "vpc:home"
	slotKey   = "vpc:slot:"
	slotTTL   = 15 * time.Second
	beatEvery = 5 * time.Second
)

// Slot is one replica's heartbeat.
type Slot struct {
	Name string `json:"name"`
	Addr string `json:"addr"` // pod IP:port of its TLS listener
	Busy bool   `json:"busy"`
	At   int64  `json:"at"`
}

type Table struct {
	RDB   *redis.Client
	Self  string   // this slot, "r00"
	Addr  string   // this slot's pod IP:port
	Slots []string // every slot of the release, "r00", "r01"
	Busy  func() bool
	Log   *slog.Logger
}

// Heartbeat publishes this slot's address and load until ctx ends.
func (t *Table) Heartbeat(ctx context.Context) {
	tk := time.NewTicker(beatEvery)
	defer tk.Stop()
	for {
		b, _ := json.Marshal(Slot{Name: t.Self, Addr: t.Addr, Busy: t.Busy != nil && t.Busy(), At: time.Now().Unix()})
		cctx, cancel := context.WithTimeout(ctx, 2*time.Second)
		if err := t.RDB.Set(cctx, slotKey+t.Self, b, slotTTL).Err(); err != nil && ctx.Err() == nil {
			t.Log.Warn("heartbeat failed", "err", err)
		}
		cancel()
		select {
		case <-ctx.Done():
			return
		case <-tk.C:
		}
	}
}

// Live returns the slots with a current heartbeat.
func (t *Table) Live(ctx context.Context) (map[string]Slot, error) {
	keys := make([]string, len(t.Slots))
	for i, s := range t.Slots {
		keys[i] = slotKey + s
	}
	vals, err := t.RDB.MGet(ctx, keys...).Result()
	if err != nil {
		return nil, err
	}
	out := map[string]Slot{}
	for _, v := range vals {
		s, ok := v.(string)
		if !ok {
			continue
		}
		var sl Slot
		if json.Unmarshal([]byte(s), &sl) == nil && sl.Name != "" {
			out[sl.Name] = sl
		}
	}
	return out, nil
}

// Home returns the subscription's home slot ("" if none is assigned) and the
// live slots.
func (t *Table) Home(ctx context.Context, sub string) (string, map[string]Slot, error) {
	live, err := t.Live(ctx)
	if err != nil {
		return "", nil, err
	}
	h, err := t.RDB.HGet(ctx, tableKey, sub).Result()
	if errors.Is(err, redis.Nil) {
		return "", live, nil
	}
	if err != nil {
		return "", nil, err
	}
	return h, live, nil
}
