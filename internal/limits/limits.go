// Package limits enforces a subscription's live-context budget in Valkey.
//
// A subscription may have any number of requests running as long as their
// live context — prompt plus answer so far, in tokens — fits its budget
// (256K in the replica). It is a weighted semaphore: each running request holds a
// lease whose weight is its live context, and a new request is admitted when
// sum(weights) + its estimate <= budget. The weight grows as the answer
// streams (Update), so the budget tracks what the engine actually holds.
//
// Built on the counting semaphore of "Redis in Action" §6.3 (a sorted set of
// lease expiries, Redis TIME inside the script so gateway clock skew cannot
// matter, crashed holders expire on their own) with a hash of weights beside
// it — the same generalisation golang.org/x/sync/semaphore.Weighted makes of
// a counting semaphore. A request that does not fit waits (Acquire polls and
// is woken by local releases) until its deadline, then the caller refuses it.
package limits

import (
	"context"
	"sync"
	"time"

	"github.com/redis/go-redis/v9"
)

type Limiter struct {
	rdb *redis.Client

	mu      sync.Mutex
	changed chan struct{} // closed and replaced whenever a lease shrinks or ends
}

func New(rdb *redis.Client) *Limiter {
	return &Limiter{rdb: rdb, changed: make(chan struct{})}
}

// LeaseTTL bounds how long a lease outlives a crashed gateway. Holders
// refresh every LeaseTTL/3.
const LeaseTTL = 60 * time.Second

// poll is the fallback retry interval while waiting (leases held through
// another gateway do not wake local waiters).
const poll = 250 * time.Millisecond

func expKey(sub string) string { return "vpc:lc:{" + sub + "}:exp" }
func wKey(sub string) string   { return "vpc:lc:{" + sub + "}:w" }

// Expired leases are dropped from both structures first, then the live
// weights are summed. A lone request is always admitted (callers cap the
// estimate at the budget, so this only matters if the budget was lowered).
var acquireScript = redis.NewScript(`
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local dead = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', now)
if #dead > 0 then
  redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
  redis.call('HDEL', KEYS[2], unpack(dead))
end
local sum, n = 0, 0
for _, v in ipairs(redis.call('HVALS', KEYS[2])) do sum = sum + tonumber(v); n = n + 1 end
local w = tonumber(ARGV[2])
if n == 0 or sum + w <= tonumber(ARGV[1]) then
  local ttl = tonumber(ARGV[3])
  redis.call('ZADD', KEYS[1], now + ttl, ARGV[4])
  redis.call('HSET', KEYS[2], ARGV[4], w)
  redis.call('PEXPIRE', KEYS[1], ttl * 2)
  redis.call('PEXPIRE', KEYS[2], ttl * 2)
  return {1, sum + w, n + 1}
end
return {0, sum, n}
`)

// update refreshes a lease and (when ARGV[3] >= 0) sets its weight. It only
// touches a lease that still exists, so a late refresh after Release cannot
// resurrect it.
var updateScript = redis.NewScript(`
if not redis.call('ZSCORE', KEYS[1], ARGV[1]) then return 0 end
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local ttl = tonumber(ARGV[2])
redis.call('ZADD', KEYS[1], now + ttl, ARGV[1])
if tonumber(ARGV[3]) >= 0 then redis.call('HSET', KEYS[2], ARGV[1], ARGV[3]) end
redis.call('PEXPIRE', KEYS[1], ttl * 2)
redis.call('PEXPIRE', KEYS[2], ttl * 2)
return 1
`)

var releaseScript = redis.NewScript(`
redis.call('ZREM', KEYS[1], ARGV[1])
redis.call('HDEL', KEYS[2], ARGV[1])
return 1
`)

var inUseScript = redis.NewScript(`
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local live = redis.call('ZRANGEBYSCORE', KEYS[1], '(' .. now, '+inf')
local sum = 0
if #live > 0 then
  for _, v in ipairs(redis.call('HMGET', KEYS[2], unpack(live))) do
    if v then sum = sum + tonumber(v) end
  end
end
return {sum, #live}
`)

// State is a subscription's live context at one instant.
type State struct {
	InUse    int // tokens held by running requests
	Requests int // running requests
}

func (l *Limiter) try(ctx context.Context, sub string, budget, weight int, member string) (bool, State, error) {
	res, err := acquireScript.Run(ctx, l.rdb, []string{expKey(sub), wKey(sub)},
		budget, weight, LeaseTTL.Milliseconds(), member).Int64Slice()
	if err != nil {
		return false, State{}, err
	}
	return res[0] == 1, State{InUse: int(res[1]), Requests: int(res[2])}, nil
}

func (l *Limiter) wake() <-chan struct{} {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.changed
}

func (l *Limiter) notify() {
	l.mu.Lock()
	close(l.changed)
	l.changed = make(chan struct{})
	l.mu.Unlock()
}

// Acquire admits a request of `weight` tokens into the subscription's budget,
// waiting until ctx ends. ok=false with ctx's error means it never fitted;
// the returned State is the last one seen (for the refusal message). A
// Valkey error is returned as err (callers fail open).
func (l *Limiter) Acquire(ctx context.Context, sub string, budget, weight int, member string) (ok bool, st State, err error) {
	for {
		w := l.wake()
		ok, st, err = l.try(ctx, sub, budget, weight, member)
		if err != nil || ok {
			if err != nil && ctx.Err() != nil {
				return false, st, nil // deadline hit mid-call: a refusal, not an outage
			}
			return ok, st, err
		}
		t := time.NewTimer(poll)
		select {
		case <-ctx.Done():
			t.Stop()
			return false, st, nil
		case <-w:
		case <-t.C:
		}
		t.Stop()
	}
}

// Update sets a held lease's weight (the request's live context now) and
// extends it. weight < 0 only extends.
func (l *Limiter) Update(ctx context.Context, sub, member string, weight int) error {
	return updateScript.Run(ctx, l.rdb, []string{expKey(sub), wKey(sub)}, member, LeaseTTL.Milliseconds(), weight).Err()
}

// Release ends a lease and wakes local waiters.
func (l *Limiter) Release(ctx context.Context, sub, member string) error {
	err := releaseScript.Run(ctx, l.rdb, []string{expKey(sub), wKey(sub)}, member).Err()
	l.notify()
	return err
}

// InUse reports the subscription's live context now.
func (l *Limiter) InUse(ctx context.Context, sub string) (State, error) {
	res, err := inUseScript.Run(ctx, l.rdb, []string{expKey(sub), wKey(sub)}).Int64Slice()
	if err != nil {
		return State{}, err
	}
	return State{InUse: int(res[0]), Requests: int(res[1])}, nil
}

// Reset drops every lease of a subscription (admin action, e.g. after a crash).
func (l *Limiter) Reset(ctx context.Context, sub string) error {
	err := l.rdb.Del(ctx, expKey(sub), wKey(sub)).Err()
	l.notify()
	return err
}
