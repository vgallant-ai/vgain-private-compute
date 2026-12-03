// Package clockcheck checks the enclave's clock against Network Time
// Security servers (RFC 8915): NTP whose answers are authenticated with keys
// from a TLS 1.3 key exchange, so the host cannot forge or alter them.
//
// A TD's wall clock is set by the host at boot. The enclave relies on it to
// judge expiry: Intel's collateral, NVIDIA's attestation tokens, certificates
// and the signed key list. A host that set it far back could make expired or
// revoked material look current. So the clock is compared with several
// servers: at least Quorum must answer, and the median offset must be within
// MaxSkew. OK() is false until a check passes and once the last pass is older
// than Grace; callers then refuse the work that depends on time.
//
// The host can still delay or drop the exchange, which stops the service but
// reveals nothing (availability is not protected), and it can shift the
// clock by up to MaxSkew, which every expiry check here tolerates.
package clockcheck

import (
	"context"
	"fmt"
	"log/slog"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/beevik/nts"
)

// DefaultServers are public NTS servers run by three unrelated operators.
var DefaultServers = []string{"time.cloudflare.com", "nts.netnod.se", "ptbtime1.ptb.de"}

type Checker struct {
	Servers []string      // DefaultServers if empty
	Quorum  int           // answers needed (2)
	MaxSkew time.Duration // 60 s
	Every   time.Duration // between passes (15 min); a failed check retries after 30 s
	Grace   time.Duration // how long a pass counts (1 h)
	Query   func(ctx context.Context, server string) (time.Duration, error)
	Log     *slog.Logger

	once     sync.Once
	mu       sync.Mutex
	passedAt time.Time // carries the monotonic reading, which the host cannot set
	last     Result
}

// Result is the last check, for health pages.
type Result struct {
	At      time.Time `json:"at"`
	Offset  string    `json:"offset"` // median server time minus ours
	Answers int       `json:"answers"`
	OK      bool      `json:"ok"`
	Err     string    `json:"error,omitempty"`
}

func (c *Checker) defaults() { c.once.Do(c.setDefaults) }

func (c *Checker) setDefaults() {
	if len(c.Servers) == 0 {
		c.Servers = DefaultServers
	}
	if c.Quorum <= 0 {
		c.Quorum = 2
	}
	if c.MaxSkew <= 0 {
		c.MaxSkew = 60 * time.Second
	}
	if c.Every <= 0 {
		c.Every = 15 * time.Minute
	}
	if c.Grace <= 0 {
		c.Grace = time.Hour
	}
	if c.Query == nil {
		c.Query = Query
	}
}

// Query asks one server over NTS and returns its time minus ours.
func Query(ctx context.Context, server string) (time.Duration, error) {
	timeout := 10 * time.Second
	if d, ok := ctx.Deadline(); ok {
		timeout = max(time.Until(d), time.Second)
	}
	s, err := nts.NewSessionWithOptions(server, &nts.SessionOptions{Timeout: timeout})
	if err != nil {
		return 0, err
	}
	r, err := s.Query()
	if err != nil {
		return 0, err
	}
	if err := r.Validate(); err != nil {
		return 0, err
	}
	return r.ClockOffset, nil
}

// Check asks every server at once and records the result.
func (c *Checker) Check(ctx context.Context) error {
	c.defaults()
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	type answer struct {
		off time.Duration
		err error
	}
	ch := make(chan answer, len(c.Servers))
	for _, s := range c.Servers {
		go func() {
			off, err := c.Query(ctx, s)
			if err != nil {
				err = fmt.Errorf("%s: %w", s, err)
			}
			ch <- answer{off, err}
		}()
	}
	var offs []time.Duration
	var errs []string
	for range c.Servers {
		a := <-ch
		if a.err != nil {
			errs = append(errs, a.err.Error())
			continue
		}
		offs = append(offs, a.off)
	}
	res := Result{At: time.Now().UTC(), Answers: len(offs)}
	var err error
	if len(offs) < c.Quorum {
		err = fmt.Errorf("%d of %d time servers answered, %d needed: %s", len(offs), len(c.Servers), c.Quorum, strings.Join(errs, "; "))
	} else {
		sort.Slice(offs, func(i, j int) bool { return offs[i] < offs[j] })
		med := offs[len(offs)/2]
		if len(offs)%2 == 0 {
			med = (offs[len(offs)/2-1] + offs[len(offs)/2]) / 2
		}
		res.Offset = med.Round(time.Millisecond).String()
		if med > c.MaxSkew || med < -c.MaxSkew {
			err = fmt.Errorf("clock is off by %v, more than %v", med.Round(time.Millisecond), c.MaxSkew)
		}
	}
	res.OK = err == nil
	if err != nil {
		res.Err = err.Error()
	}
	c.mu.Lock()
	c.last = res
	switch {
	case err == nil:
		c.passedAt = time.Now()
	case res.Offset != "": // the servers answered and our clock is off: fail at once, not after Grace
		c.passedAt = time.Time{}
	}
	c.mu.Unlock()
	return err
}

// Run checks now, then every Every, retrying a failure after 30 s.
func (c *Checker) Run(ctx context.Context) {
	c.defaults()
	for {
		wait := c.Every
		if err := c.Check(ctx); err != nil {
			if ctx.Err() != nil {
				return
			}
			c.Log.Warn("clock not verified", "err", err)
			wait = 30 * time.Second
		} else {
			c.Log.Info("clock verified", "offset", c.Last().Offset)
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(wait):
		}
	}
}

// OK reports whether a check passed within Grace.
func (c *Checker) OK() bool {
	c.defaults()
	c.mu.Lock()
	defer c.mu.Unlock()
	return !c.passedAt.IsZero() && time.Since(c.passedAt) < c.Grace
}

// Last is the last check's result.
func (c *Checker) Last() Result {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.last
}
