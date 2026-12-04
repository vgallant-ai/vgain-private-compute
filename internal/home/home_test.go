package home

import (
	"context"
	"crypto/tls"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
	"github.com/vgallant-ai/vgain-private-compute/internal/gpuline"
	"github.com/vgallant-ai/vgain-private-compute/internal/tlsid"
)

// fakeQuote lays out a TDX v4 quote with the given REPORTDATA and
// measurements at the spec offsets (no signature: Verify is stubbed).
func fakeQuote(rd []byte, mrtd, cfg byte) []byte {
	q := make([]byte, 48+584+64)
	copy(q[48+520:], rd)
	for i := range 48 {
		q[48+136+i] = mrtd
		q[48+184+i] = cfg
	}
	return q
}

type fakePeer struct {
	addr     string
	mrconfig byte
	badBind  atomic.Bool
	attr     atomic.Uint32 // TDATTRIBUTES byte 0 and XFAM byte 0 (attr>>8) the peer reports
	busy     atomic.Bool
	hops     atomic.Int32
	delay    atomic.Int64 // before the answer starts (ns)
	srv      *http.Server
}

func startPeer(t *testing.T, mrconfig byte) *fakePeer {
	t.Helper()
	id, err := tlsid.New([]string{"r01.api.private.vgallant.ai"})
	if err != nil {
		t.Fatal(err)
	}
	p := &fakePeer{mrconfig: mrconfig}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/attestation", func(w http.ResponseWriter, r *http.Request) {
		nonce, _ := hex.DecodeString(r.URL.Query().Get("nonce"))
		if p.badBind.Load() {
			nonce[0] ^= 1 // evidence for another nonce: a replay
		}
		q := fakeQuote(evidence.ReportData(evidence.Digest(id.SPKI(), nonce)), 0x11, p.mrconfig)
		q[48+120], q[48+128] = byte(p.attr.Load()), byte(p.attr.Load()>>8)
		_ = json.NewEncoder(w).Encode(map[string]any{"evidence": map[string]any{
			"__cmwc_t": evidence.CollectionType,
			"tdx":      []string{evidence.MediaTDXQuote, base64.RawURLEncoding.EncodeToString(q)},
		}})
	})
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get(HopHeader) != "" {
			p.hops.Add(1)
		}
		if p.busy.Load() {
			w.WriteHeader(503)
			return
		}
		select {
		case <-time.After(time.Duration(p.delay.Load())):
		case <-r.Context().Done():
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("X-Vpc-Slot", "r01")
		fmt.Fprint(w, "data: {\"x\":1}\n\n")
		w.(http.Flusher).Flush()
		fmt.Fprint(w, "data: [DONE]\n\n")
	})
	ln, err := tls.Listen("tcp", "127.0.0.1:0", id.ServerConfig())
	if err != nil {
		t.Fatal(err)
	}
	p.addr = ln.Addr().String()
	p.srv = &http.Server{Handler: mux}
	go p.srv.Serve(ln)
	t.Cleanup(func() { p.srv.Close() })
	return p
}

func self(cfg byte) evidence.Measurements {
	q := fakeQuote(make([]byte, 64), 0x11, cfg)
	m, _ := evidence.QuoteMeasurements(q)
	return m
}

func quiet() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

func TestAttestSameRelease(t *testing.T) {
	p := startPeer(t, 0x22)
	verified := 0
	f := &Forwarder{Self: self(0x22), Verify: func([]byte) error { verified++; return nil }, Log: quiet()}
	if _, _, err := f.Attest(context.Background(), p.addr); err != nil {
		t.Fatalf("same release refused: %v", err)
	}
	if verified != 1 {
		t.Fatal("quote chain not checked")
	}
}

func TestAttestRefusals(t *testing.T) {
	p := startPeer(t, 0x22)
	f := &Forwarder{Self: self(0x33), Log: quiet()}
	if _, _, err := f.Attest(context.Background(), p.addr); err == nil || !strings.Contains(err.Error(), "MRCONFIGID") {
		t.Fatalf("other release accepted: %v", err)
	}
	f = &Forwarder{Self: self(0x22), Log: quiet()}
	p.badBind.Store(true)
	if _, _, err := f.Attest(context.Background(), p.addr); err == nil || !strings.Contains(err.Error(), "not bound") {
		t.Fatalf("unbound quote accepted: %v", err)
	}
	p.badBind.Store(false)
	// the audit's case: same release, started in debug mode
	p.attr.Store(0x01)
	if _, _, err := f.Attest(context.Background(), p.addr); err == nil || !strings.Contains(err.Error(), "debug") {
		t.Fatalf("debug TD accepted: %v", err)
	}
	p.attr.Store(0x04 << 8) // other XFAM
	if _, _, err := f.Attest(context.Background(), p.addr); err == nil || !strings.Contains(err.Error(), "XFAM") {
		t.Fatalf("other TD setup accepted: %v", err)
	}
	p.attr.Store(0)
	f = &Forwarder{Self: self(0x22), Verify: func([]byte) error { return errors.New("revoked") }, Log: quiet()}
	if _, _, err := f.Attest(context.Background(), p.addr); err == nil {
		t.Fatal("chain failure ignored")
	}
}

func TestPassStreamsAndSpills(t *testing.T) {
	p := startPeer(t, 0x22)
	f := &Forwarder{Self: self(0x22), Log: quiet()}
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	req.Header.Set("Authorization", "Bearer sk-ci-test")
	rec := httptest.NewRecorder()
	if !f.Pass(rec, req, []byte(`{}`), p.addr, "r00") {
		t.Fatal("not passed")
	}
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "[DONE]") || rec.Header().Get("X-Vpc-Slot") != "r01" {
		t.Fatalf("passthrough %d %q %v", rec.Code, rec.Body.String(), rec.Header())
	}
	if p.hops.Load() != 1 {
		t.Fatal("hop header not set")
	}
	f.mu.Lock()
	attested := f.peers[p.addr]
	f.mu.Unlock()
	p.busy.Store(true)
	rec = httptest.NewRecorder()
	if f.Pass(rec, req, []byte(`{}`), p.addr, "r00") || rec.Body.Len() != 0 {
		t.Fatal("busy home did not spill back")
	}
	// home gone: serve here
	p.srv.Close()
	rec = httptest.NewRecorder()
	if f.Pass(rec, req, []byte(`{}`), p.addr, "r00") {
		t.Fatal("dead home claimed the request")
	}
	// a peer whose key changes after attestation is refused by the pin
	l, _ := net.Listen("tcp", p.addr)
	if l != nil {
		id2, _ := tlsid.New([]string{"x"})
		go http.Serve(tls.NewListener(l, id2.ServerConfig()), http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
		defer l.Close()
		attested.until = time.Now().Add(time.Hour)
		f.mu.Lock()
		f.peers[p.addr] = attested
		f.mu.Unlock()
		if f.Pass(httptest.NewRecorder(), req, []byte(`{}`), p.addr, "r00") {
			t.Fatal("swapped key accepted")
		}
	}
}

// TestAssign runs the home-table script against a real Valkey
// (VPC_TEST_VALKEY=host:port), on a scratch key prefix-free database 15.
func TestHome(t *testing.T) {
	addr := os.Getenv("VPC_TEST_VALKEY")
	if addr == "" {
		t.Skip("VPC_TEST_VALKEY not set")
	}
	rdb := redis.NewClient(&redis.Options{Addr: addr, DB: 15})
	ctx := context.Background()
	rdb.FlushDB(ctx)
	defer rdb.FlushDB(ctx)
	r0 := &Table{RDB: rdb, Self: "r00", Addr: "10.0.0.1:8443", Slots: []string{"r00", "r01"}, Log: quiet()}
	for _, s := range []Slot{{Name: "r00", Addr: "10.0.0.1:8443"}, {Name: "r01", Addr: "10.0.0.2:8443"}} {
		b, _ := json.Marshal(s)
		rdb.Set(ctx, slotKey+s.Name, b, slotTTL)
	}
	rdb.HSet(ctx, tableKey, "a", "r01")
	if h, live, err := r0.Home(ctx, "a"); err != nil || h != "r01" || len(live) != 2 {
		t.Fatalf("a → %q (live %d, err %v), want r01", h, len(live), err)
	}
	// no home assigned: served where it lands, and nothing is written
	if h, _, err := r0.Home(ctx, "b"); err != nil || h != "" {
		t.Fatalf("b → %q (err %v), want none", h, err)
	}
	if n, _ := rdb.HLen(ctx, tableKey).Result(); n != 1 {
		t.Fatalf("home table has %d entries, want 1", n)
	}
}

// LineSync publishes the waiting line, applies the operator's ranking, and
// falls back to arrival order when the ranking can't be read.
func TestLineSync(t *testing.T) {
	addr := os.Getenv("VPC_TEST_VALKEY")
	if addr == "" {
		t.Skip("VPC_TEST_VALKEY not set")
	}
	rdb := redis.NewClient(&redis.Options{Addr: addr, DB: 15})
	ctx := context.Background()
	rdb.FlushDB(ctx)
	defer rdb.FlushDB(ctx)
	rdb.HSet(ctx, rankKey, "a", 7, "b", "junk")
	var got atomic.Pointer[map[string]int64]
	f := &LineSync{RDB: rdb, Self: "r00", Log: quiet(),
		Waiting:  func() []gpuline.Waiter { return []gpuline.Waiter{{SubscriptionID: "a", Tokens: 900, WaitedMs: 1200}} },
		SetRanks: func(m map[string]int64) { got.Store(&m) }}
	if !f.once(ctx, time.Second) {
		t.Fatal("once failed")
	}
	if m := *got.Load(); len(m) != 1 || m["a"] != 7 {
		t.Fatalf("ranks %v", m)
	}
	b, err := rdb.Get(ctx, waitKey+"r00").Bytes()
	if err != nil || !strings.Contains(string(b), `"subscription_id":"a","tokens":900,"waited_ms":1200`) {
		t.Fatalf("published %s (%v)", b, err)
	}
	if ttl := rdb.PTTL(ctx, waitKey+"r00").Val(); ttl <= 0 || ttl > 5*time.Second {
		t.Fatalf("wait key ttl %v", ttl)
	}
	f.Waiting = func() []gpuline.Waiter { return nil }
	f.once(ctx, time.Second)
	if rdb.Exists(ctx, waitKey+"r00").Val() != 0 {
		t.Fatal("empty line still published")
	}

	// Valkey gone: after Stale the ranking is dropped
	dead := redis.NewClient(&redis.Options{Addr: "127.0.0.1:1", MaxRetries: -1})
	f2 := &LineSync{RDB: dead, Self: "r00", Log: quiet(), Every: 20 * time.Millisecond, Stale: 60 * time.Millisecond,
		Waiting: func() []gpuline.Waiter { return nil }, SetRanks: func(m map[string]int64) { got.Store(&m) }}
	m0 := map[string]int64{"a": 7}
	got.Store(&m0)
	rctx, cancel := context.WithTimeout(ctx, 300*time.Millisecond)
	defer cancel()
	f2.Run(rctx)
	if m := *got.Load(); m != nil {
		t.Fatalf("stale ranking kept: %v", m)
	}
}

// A streamed request whose home does not start answering in time is served
// here; a non-streamed one is not cut, because its headers come only when
// the whole answer is done (cutting it made the work run twice).
func TestPassStreamHeaderWait(t *testing.T) {
	p := startPeer(t, 0x22)
	p.delay.Store(int64(600 * time.Millisecond))
	f := &Forwarder{Self: self(0x22), Log: quiet(), StreamHeaderWait: 200 * time.Millisecond}

	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	rec := httptest.NewRecorder()
	t0 := time.Now()
	if f.Pass(rec, req, []byte(`{"stream":true}`), p.addr, "r00") {
		t.Fatal("slow streamed request was not served here")
	}
	if d := time.Since(t0); d > 500*time.Millisecond {
		t.Fatalf("waited %v for a stream to start", d)
	}
	if rec.Body.Len() != 0 || len(rec.Header()) != 0 {
		t.Fatal("wrote before falling back")
	}

	rec = httptest.NewRecorder()
	if !f.Pass(rec, req, []byte(`{"stream":false}`), p.addr, "r00") {
		t.Fatal("slow non-streamed answer was cut")
	}
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "[DONE]") {
		t.Fatalf("got %d %q", rec.Code, rec.Body.String())
	}
}
