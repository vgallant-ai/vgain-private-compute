package main

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"math/big"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/go-acme/lego/v5/acme"
	"github.com/go-acme/lego/v5/acme/api"

	"github.com/vgallant-ai/vgain-private-compute/internal/issue"
)

const testDomain = "api.private.example"

// fakeCA is a minimal RFC 8555 server: orders, TLS-ALPN-01 authorizations,
// deactivation and revocation. It does not check JWS signatures. It does
// check the account (kid), the key authorization the responder holds when a
// challenge is triggered, and that a revocation has valid authorizations for
// every name of the certificate (§7.6).
type fakeCA struct {
	srv       *httptest.Server
	kid, tp   string
	responder *fakeResponder
	failName  string // validation of this name fails

	mu        sync.Mutex
	nonce     int
	authz     map[string]string // name → status
	orders    [][]string
	revoked   map[string]int // base64url DER → reason
	finalized bool
}

func (f *fakeCA) problem(w http.ResponseWriter, code int, typ, detail string) {
	w.Header().Set("Content-Type", "application/problem+json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(map[string]any{"type": "urn:ietf:params:acme:error:" + typ, "detail": detail, "status": code})
}

func (f *fakeCA) writeAuthz(w http.ResponseWriter, name string) {
	st := f.authz[name]
	ch := map[string]any{"type": "tls-alpn-01", "url": f.srv.URL + "/chal/" + name, "token": "tok-" + name, "status": st}
	if st == "invalid" {
		ch["error"] = map[string]any{"type": "urn:ietf:params:acme:error:unauthorized", "detail": "wrong key authorization", "status": 403}
	}
	json.NewEncoder(w).Encode(map[string]any{"status": st, "identifier": map[string]string{"type": "dns", "value": name},
		"challenges": []any{map[string]any{"type": "http-01", "url": f.srv.URL + "/http/" + name, "token": "h", "status": "pending"}, ch}})
}

func (f *fakeCA) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.nonce++
	w.Header().Set("Replay-Nonce", fmt.Sprintf("nonce-%d", f.nonce))
	base := f.srv.URL
	switch r.URL.Path {
	case "/dir":
		json.NewEncoder(w).Encode(map[string]string{"newNonce": base + "/nonce", "newAccount": base + "/acct",
			"newOrder": base + "/order", "revokeCert": base + "/revoke", "keyChange": base + "/kc"})
		return
	case "/nonce":
		return
	}
	var jws struct{ Protected, Payload string }
	json.NewDecoder(r.Body).Decode(&jws)
	ph, _ := base64.RawURLEncoding.DecodeString(jws.Protected)
	var hdr struct {
		Kid string `json:"kid"`
	}
	json.Unmarshal(ph, &hdr)
	if hdr.Kid != f.kid {
		f.problem(w, 401, "unauthorized", "not the account")
		return
	}
	payload, _ := base64.RawURLEncoding.DecodeString(jws.Payload)
	name := r.URL.Path[strings.LastIndexByte(r.URL.Path, '/')+1:]
	switch {
	case r.URL.Path == "/order":
		var o acme.Order
		json.Unmarshal(payload, &o)
		var ids, urls []string
		for _, id := range o.Identifiers {
			ids = append(ids, id.Value)
			f.authz[id.Value] = "pending"
			urls = append(urls, base+"/authz/"+id.Value)
		}
		f.orders = append(f.orders, ids)
		w.Header().Set("Location", base+"/order/1")
		w.WriteHeader(201)
		json.NewEncoder(w).Encode(map[string]any{"status": "pending", "identifiers": o.Identifiers,
			"authorizations": urls, "finalize": base + "/finalize/1"})
	case strings.HasPrefix(r.URL.Path, "/authz/"):
		var d struct{ Status string }
		if json.Unmarshal(payload, &d) == nil && d.Status == "deactivated" {
			f.authz[name] = "deactivated"
		}
		f.writeAuthz(w, name)
	case strings.HasPrefix(r.URL.Path, "/chal/"):
		// The CA connects to the name now: the responder must hold
		// token.thumbprint for this account.
		if f.authz[name] == "pending" {
			f.authz[name] = "invalid"
			if name != f.failName && f.responder.held(name) == "tok-"+name+"."+f.tp {
				f.authz[name] = "valid"
			}
		}
		w.Header().Set("Link", "<"+base+"/authz/"+name+`>;rel="up"`)
		json.NewEncoder(w).Encode(map[string]any{"type": "tls-alpn-01", "url": base + "/chal/" + name,
			"token": "tok-" + name, "status": "processing"})
	case r.URL.Path == "/revoke":
		var m acme.RevokeCertMessage
		json.Unmarshal(payload, &m)
		der, _ := base64.RawURLEncoding.DecodeString(m.Certificate)
		c, err := x509.ParseCertificate(der)
		if err != nil {
			f.problem(w, 400, "malformed", "no certificate")
			return
		}
		for _, n := range c.DNSNames {
			if f.authz[n] != "valid" {
				f.problem(w, 403, "unauthorized", "no valid authorization for "+n)
				return
			}
		}
		if _, ok := f.revoked[m.Certificate]; ok {
			f.problem(w, 400, "alreadyRevoked", "certificate already revoked")
			return
		}
		f.revoked[m.Certificate] = -1
		if m.Reason != nil {
			f.revoked[m.Certificate] = int(*m.Reason)
		}
	default:
		f.finalized = true
		f.problem(w, 400, "malformed", "unexpected "+r.URL.Path)
	}
}

type fakeResponder struct {
	mu      sync.Mutex
	ka      map[string]string
	cleaned []string
}

func (p *fakeResponder) Present(_ context.Context, domain, _, keyAuth string) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.ka[domain] = keyAuth
	return nil
}

func (p *fakeResponder) CleanUp(_ context.Context, domain, _, _ string) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	delete(p.ka, domain)
	p.cleaned = append(p.cleaned, domain)
	return nil
}

func (p *fakeResponder) held(domain string) string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.ka[domain]
}

func newFakeCA(t *testing.T) (*fakeCA, *api.Core) {
	t.Helper()
	old := revokePoll
	revokePoll = time.Millisecond
	t.Cleanup(func() { revokePoll = old })
	f := &fakeCA{responder: &fakeResponder{ka: map[string]string{}}, authz: map[string]string{}, revoked: map[string]int{}}
	f.srv = httptest.NewTLSServer(f)
	t.Cleanup(f.srv.Close)
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	f.kid = f.srv.URL + "/acct/1"
	var err error
	if f.tp, err = issue.Thumbprint(k.Public()); err != nil {
		t.Fatal(err)
	}
	core, err := api.New(f.srv.Client(), "test", f.srv.URL+"/dir", f.kid, k)
	if err != nil {
		t.Fatal(err)
	}
	return f, core
}

var testIssuer = func() *ecdsa.PrivateKey { k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader); return k }()

func mkCert(t *testing.T, serial int64, notAfter time.Time, names ...string) *x509.Certificate {
	t.Helper()
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	tmpl := &x509.Certificate{SerialNumber: big.NewInt(serial), Subject: pkix.Name{CommonName: names[0]},
		DNSNames: names, NotBefore: notAfter.Add(-90 * 24 * time.Hour), NotAfter: notAfter}
	ca := &x509.Certificate{SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: "test issuer"}}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, ca, k.Public(), testIssuer)
	if err != nil {
		t.Fatal(err)
	}
	c, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func pemOf(cs ...*x509.Certificate) []byte {
	var out []byte
	for _, c := range cs {
		out = append(out, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: c.Raw})...)
	}
	return out
}

// The account proves control of the union of names, revokes each
// certificate with cessationOfOperation, never finalizes, and deactivates
// its authorizations. A second run finds them already revoked.
func TestRevokeAtProvesControlThenRevokes(t *testing.T) {
	f, core := newFakeCA(t)
	later := time.Now().Add(30 * 24 * time.Hour)
	c1 := mkCert(t, 0x677026, later, testDomain, "r01."+testDomain)
	c2 := mkCert(t, 0x65d5d3, later, testDomain, "r00."+testDomain)
	res, err := revokeAt(context.Background(), core, f.responder, []*x509.Certificate{c1, c2})
	if err != nil {
		t.Fatal(err)
	}
	if res[certSHA(c1)] != "revoked" || res[certSHA(c2)] != "revoked" {
		t.Fatalf("results %v", res)
	}
	want := []string{testDomain, "r00." + testDomain, "r01." + testDomain}
	if len(f.orders) != 1 || !slices.Equal(f.orders[0], want) {
		t.Fatalf("ordered %v, want %v", f.orders, want)
	}
	for der, reason := range f.revoked {
		if reason != revokeReason {
			t.Fatalf("revoked %.16s… with reason %d", der, reason)
		}
	}
	if len(f.revoked) != 2 || f.finalized {
		t.Fatalf("revoked %d, finalized %v", len(f.revoked), f.finalized)
	}
	for n, st := range f.authz {
		if st != "deactivated" {
			t.Fatalf("authorization %s left %s", n, st)
		}
	}
	if len(f.responder.ka) != 0 || len(f.responder.cleaned) != 3 {
		t.Fatalf("responder left %v, cleaned %v", f.responder.ka, f.responder.cleaned)
	}

	res, err = revokeAt(context.Background(), core, f.responder, []*x509.Certificate{c1, c2})
	if err != nil || res[certSHA(c1)] != "already revoked" || res[certSHA(c2)] != "already revoked" {
		t.Fatalf("second run: %v %v", res, err)
	}
}

// A failed validation stops the run before any revocation.
func TestRevokeAtStopsWhenValidationFails(t *testing.T) {
	f, core := newFakeCA(t)
	f.failName = "r00." + testDomain
	c := mkCert(t, 0x54af57, time.Now().Add(time.Hour), testDomain, "r00."+testDomain)
	_, err := revokeAt(context.Background(), core, f.responder, []*x509.Certificate{c})
	if err == nil || !strings.Contains(err.Error(), "r00."+testDomain) {
		t.Fatalf("err = %v", err)
	}
	if len(f.revoked) != 0 {
		t.Fatal("revoked after a failed validation")
	}
	for n, st := range f.authz {
		if st != "deactivated" {
			t.Fatalf("authorization %s left %s", n, st)
		}
	}
}

func TestParseRevoke(t *testing.T) {
	h := strings.Repeat("ab", 32)
	if rs, err := parseRevoke(""); rs != nil || err != nil {
		t.Fatalf("unset: %v %v", rs, err)
	}
	rs, err := parseRevoke(`[{"sha256":"` + h + `","serial":"677026b2"},{"sha256":"` + strings.Repeat("cd", 32) + `","serial":"1"}]`)
	if err != nil || len(rs) != 2 || rs[0].Serial != "677026b2" {
		t.Fatalf("good list: %v %v", rs, err)
	}
	for _, bad := range []string{
		`{}`,
		`[{"sha256":"` + strings.ToUpper(h) + `","serial":"1"}]`,
		`[{"sha256":"` + h + `","serial":""}]`,
		`[{"sha256":"` + h + `","serial":"1"},{"sha256":"` + h + `","serial":"2"}]`,
		`[{"sha":"` + h + `","serial":"1"}]`,
	} {
		if _, err := parseRevoke(bad); err == nil {
			t.Errorf("accepted %s", bad)
		}
	}
}

func TestRevocable(t *testing.T) {
	now := time.Now()
	later := now.Add(30 * 24 * time.Hour)
	c1 := mkCert(t, 0x6c02e6, later, testDomain, "r01."+testDomain)
	c2 := mkCert(t, 0x6077b7, later, testDomain, "r01."+testDomain)
	away := mkCert(t, 0x53374f, later, "other.example")
	b := &broker{cfg: &config{Domain: testDomain, Revoke: []Revocation{
		{SHA256: certSHA(c1), Serial: "6c02e6"}, {SHA256: certSHA(away), Serial: "53374f"}}}}
	got, err := b.revocable(pemOf(c1, c1), now)
	if err != nil || len(got) != 1 || certSHA(got[0]) != certSHA(c1) {
		t.Fatalf("listed certificate: %v %v", got, err)
	}
	for name, tc := range map[string]struct {
		body []byte
		now  time.Time
		want string
	}{
		"unlisted": {pemOf(c1, c2), now, "not on this release's list"},
		"expired":  {pemOf(c1), later, "expired"},
		"outside":  {pemOf(away), now, "outside"},
		"empty":    {[]byte("no pem here"), now, "as PEM"},
	} {
		if _, err := b.revocable(tc.body, tc.now); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: err = %v, want %q", name, err, tc.want)
		}
	}
	b.cfg.Revoke[0].Serial = "1"
	if _, err := b.revocable(pemOf(c1), now); err == nil || !strings.Contains(err.Error(), "the list says") {
		t.Errorf("serial mismatch: err = %v", err)
	}
}

// One run at a time, revokeGap apart, only once ready, and never again for
// a certificate already revoked.
func TestStartRevoke(t *testing.T) {
	now := time.Now()
	c := mkCert(t, 0x5b56, now.Add(time.Hour), testDomain)
	b := &broker{cfg: &config{Domain: testDomain}, revokes: map[string]revokeState{certSHA(c): {Serial: "5b56", Result: "listed"}},
		stage: "registering ACME accounts"}
	certs := []*x509.Certificate{c}
	step := func(at time.Time, want int) {
		t.Helper()
		if code, msg, _ := b.startRevoke(certs, at); code != want {
			t.Fatalf("got %d (%s), want %d", code, msg, want)
		}
	}
	step(now, http.StatusServiceUnavailable)
	b.stage = "ready"
	step(now, http.StatusAccepted)
	step(now, http.StatusConflict)
	b.revoking = false
	step(now.Add(revokeGap-time.Second), http.StatusTooManyRequests)
	step(now.Add(revokeGap), http.StatusAccepted)
	b.revoking = false
	b.revokes[certSHA(c)] = revokeState{Serial: "5b56", Result: "revoked"}
	step(now.Add(3*revokeGap), http.StatusOK)
}
