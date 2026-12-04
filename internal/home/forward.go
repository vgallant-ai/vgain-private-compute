package home

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"sync"
	"time"

	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
	"github.com/vgallant-ai/vgain-private-compute/internal/tlsid"
)

// HopHeader marks a request passed on by a peer enclave; it is served where
// it arrives and never passed again.
const HopHeader = "X-Vpc-Hop"

// peerTTL is how long a peer's attestation is trusted before it is checked
// again.
const peerTTL = 10 * time.Minute

// Forwarder passes requests to a peer enclave after attesting it.
//
// The check, over the same TLS connection the request will use:
//  1. GET /v1/attestation with a fresh nonce;
//  2. the TDX quote's REPORTDATA is the attest-v1 binding of the key the
//     connection presented and our nonce;
//  3. MRTD, MRCONFIGID (initdata, hence the agent policy and the whole
//     container spec) and RTMR0–2 equal this enclave's own: same release;
//  4. the quote verifies against Intel's PCK chain and collateral (Verify).
//
// Afterwards every connection to that peer is pinned to the attested key.
type Forwarder struct {
	Self   evidence.Measurements
	Verify func(quote []byte) error
	Log    *slog.Logger
	// StreamHeaderWait bounds how long a streamed request waits for the
	// home's answer to start. The home starts a stream at admission, so this
	// covers its budget wait plus its hop GPU wait; past it the request is
	// served here. Non-streamed answers start only when complete, so they
	// get no such bound (the customer's connection bounds them). Zero = none.
	StreamHeaderWait time.Duration

	mu    sync.Mutex
	peers map[string]*peer
}

type peer struct {
	key   [32]byte
	hc    *http.Client
	until time.Time
}

func pinnedClient(want [32]byte, got *[32]byte) *http.Client {
	// No ResponseHeaderTimeout: a non-streamed answer's headers come only
	// when the whole answer is done, which can take minutes. Cutting it here
	// made the landing enclave serve the request a second time.
	return &http.Client{Transport: &http.Transport{
		DialContext:         (&net.Dialer{Timeout: 5 * time.Second, KeepAlive: 15 * time.Second}).DialContext,
		TLSClientConfig:     tlsid.PinnedClientConfig(want, got),
		TLSHandshakeTimeout: 10 * time.Second,
		IdleConnTimeout:     90 * time.Second,
		MaxIdleConnsPerHost: 8,
	}}
}

// Attest checks a peer's attestation and returns its pinned key.
func (f *Forwarder) Attest(ctx context.Context, addr string) ([32]byte, *http.Client, error) {
	var seen [32]byte
	probe := pinnedClient([32]byte{}, &seen)
	defer probe.CloseIdleConnections()
	nonce := make([]byte, 32)
	_, _ = rand.Read(nonce)
	ctx, cancel := context.WithTimeout(ctx, 90*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "https://"+addr+"/v1/attestation?gpu=0&nonce="+hex.EncodeToString(nonce), nil)
	if err != nil {
		return seen, nil, err
	}
	resp, err := probe.Do(req)
	if err != nil {
		return seen, nil, fmt.Errorf("peer %s: %w", addr, err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if resp.StatusCode != 200 {
		return seen, nil, fmt.Errorf("peer %s: attestation status %d", addr, resp.StatusCode)
	}
	var res struct {
		Evidence map[string]json.RawMessage `json:"evidence"`
	}
	if err := json.Unmarshal(body, &res); err != nil {
		return seen, nil, fmt.Errorf("peer %s: attestation answer: %w", addr, err)
	}
	var cmw []string
	if err := json.Unmarshal(res.Evidence["tdx"], &cmw); err != nil || len(cmw) != 2 {
		return seen, nil, fmt.Errorf("peer %s: no TDX evidence", addr)
	}
	quote, err := base64.RawURLEncoding.DecodeString(cmw[1])
	if err != nil {
		return seen, nil, fmt.Errorf("peer %s: quote encoding", addr)
	}
	rd, err := evidence.QuoteReportData(quote)
	if err != nil {
		return seen, nil, err
	}
	if !bytes.Equal(rd, evidence.ReportData(evidence.DigestFromKeyHash(seen, nonce))) {
		return seen, nil, fmt.Errorf("peer %s: quote is not bound to the TLS key and our nonce", addr)
	}
	m, err := evidence.QuoteMeasurements(quote)
	if err != nil {
		return seen, nil, err
	}
	if err := SameRelease(f.Self, m); err != nil {
		return seen, nil, fmt.Errorf("peer %s: %w", addr, err)
	}
	if f.Verify != nil {
		if err := f.Verify(quote); err != nil {
			return seen, nil, fmt.Errorf("peer %s: %w", addr, err)
		}
	}
	return seen, pinnedClient(seen, nil), nil
}

// SameRelease compares the measurements two replicas of one release share.
// RTMR3 holds runtime events and may differ in order, so it is not compared.
// A debug TD has the same MRTD, MRCONFIGID and RTMRs as a production one, but
// the host can read its memory: it is refused, and the TD attributes and XFAM
// must equal the sender's own.
func SameRelease(a, b evidence.Measurements) error {
	if b.Debug() {
		return errors.New("peer TD is in debug mode")
	}
	if !bytes.Equal(a.TDAttributes, b.TDAttributes) || !bytes.Equal(a.XFAM, b.XFAM) {
		return errors.New("TD attributes or XFAM differ (another TD setup)")
	}
	if !bytes.Equal(a.MRTD, b.MRTD) {
		return errors.New("MRTD differs (another TD firmware)")
	}
	if !bytes.Equal(a.MRConfigID, b.MRConfigID) {
		return errors.New("MRCONFIGID differs (another initdata: policy or container spec)")
	}
	for i := range 3 {
		if !bytes.Equal(a.RTMR[i], b.RTMR[i]) {
			return fmt.Errorf("RTMR%d differs (another boot chain)", i)
		}
	}
	return nil
}

func (f *Forwarder) peer(ctx context.Context, addr string) (*peer, error) {
	f.mu.Lock()
	p := f.peers[addr]
	f.mu.Unlock()
	if p != nil && time.Now().Before(p.until) {
		return p, nil
	}
	key, hc, err := f.Attest(ctx, addr)
	if err != nil {
		return nil, err
	}
	p = &peer{key: key, hc: hc, until: time.Now().Add(peerTTL)}
	f.mu.Lock()
	if f.peers == nil {
		f.peers = map[string]*peer{}
	}
	f.peers[addr] = p
	f.mu.Unlock()
	f.Log.Info("peer attested", "addr", addr, "key", hex.EncodeToString(key[:8]))
	return p, nil
}

func (f *Forwarder) forget(addr string) {
	f.mu.Lock()
	delete(f.peers, addr)
	f.mu.Unlock()
}

// The home enclave signs the AIR receipt (over the request bytes it gets,
// which are the caller's bytes unchanged); this one relays it untouched.
var passHeaders = []string{"Authorization", "X-Api-Key", "Content-Type", "Accept", "AIR-Nonce", "AIR-Attestation"}
var backHeaders = []string{"Content-Type", "Cache-Control", "X-Accel-Buffering", "X-Request-Id", "Retry-After", "Retry-After-Ms", "X-Vpc-Slot",
	"AIR-Receipt", "AIR-Receipt-Id", "AIR-Receipt-PQ"}

// Pass sends a chat request to its home enclave and streams the answer
// back. It returns false, having written nothing, when the request should be
// served here instead (peer not attested, unreachable, or busy).
func (f *Forwarder) Pass(w http.ResponseWriter, r *http.Request, body []byte, addr, self string) bool {
	p, err := f.peer(r.Context(), addr)
	if err != nil {
		f.Log.Warn("peer not usable, serving here", "err", err)
		return false
	}
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	var slow *time.Timer
	if f.StreamHeaderWait > 0 && streamed(body) {
		slow = time.AfterFunc(f.StreamHeaderWait, cancel)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "https://"+addr+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return false
	}
	for _, h := range passHeaders {
		if v := r.Header.Get(h); v != "" {
			req.Header.Set(h, v)
		}
	}
	req.Header.Set(HopHeader, self)
	resp, err := p.hc.Do(req)
	if slow != nil && !slow.Stop() { // the home's stream did not start in time
		if err == nil {
			resp.Body.Close()
		}
		f.Log.Warn("peer slow to start, serving here", "addr", addr)
		return false
	}
	if err != nil {
		if r.Context().Err() == nil {
			f.forget(addr)
			f.Log.Warn("peer failed, serving here", "addr", addr, "err", err)
		}
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode == 503 { // home is full: bounded-load spill-over
		return false
	}
	for _, h := range backHeaders {
		if v := resp.Header.Get(h); v != "" {
			w.Header().Set(h, v)
		}
	}
	w.WriteHeader(resp.StatusCode)
	rc := http.NewResponseController(w)
	buf := make([]byte, 32<<10)
	for {
		n, err := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := w.Write(buf[:n]); werr != nil {
				return true
			}
			_ = rc.Flush()
		}
		if err != nil {
			return true
		}
	}
}

// streamed reports whether a chat request asks for a streamed answer.
func streamed(body []byte) bool {
	var b struct {
		Stream bool `json:"stream"`
	}
	return json.Unmarshal(body, &b) == nil && b.Stream
}
