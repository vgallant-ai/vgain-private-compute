package main

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"math/big"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vgallant-ai/vgain-private-compute/tools/internal/store"
)

type testCA struct {
	key  *ecdsa.PrivateKey
	cert *x509.Certificate
}

func newTestCA(t *testing.T, name string) *testCA {
	t.Helper()
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	tpl := &x509.Certificate{SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: name},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(24 * time.Hour),
		IsCA: true, BasicConstraintsValid: true, KeyUsage: x509.KeyUsageCertSign | x509.KeyUsageCRLSign}
	der, err := x509.CreateCertificate(rand.Reader, tpl, tpl, &k.PublicKey, k)
	if err != nil {
		t.Fatal(err)
	}
	c, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatal(err)
	}
	return &testCA{k, c}
}

// crl is a CRL signed by ca listing serial→reason.
func (ca *testCA) crl(t *testing.T, revoked map[int64]int) []byte {
	t.Helper()
	l := &x509.RevocationList{Number: big.NewInt(7), ThisUpdate: time.Now().Add(-time.Minute), NextUpdate: time.Now().Add(time.Hour)}
	for s, r := range revoked {
		l.RevokedCertificateEntries = append(l.RevokedCertificateEntries,
			x509.RevocationListEntry{SerialNumber: big.NewInt(s), RevocationTime: time.Unix(1_800_000_600, 0), ReasonCode: r})
	}
	b, err := x509.CreateRevocationList(rand.Reader, l, ca.cert, ca.key)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// leaf is a certificate from ca whose AIA and CRL distribution point are
// under base.
func (ca *testCA) leaf(t *testing.T, base string, serial int64, names ...string) []byte {
	t.Helper()
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	tpl := &x509.Certificate{SerialNumber: big.NewInt(serial), Subject: pkix.Name{CommonName: names[0]}, DNSNames: names,
		NotBefore: time.Unix(1_800_000_000, 0), NotAfter: time.Unix(1_800_000_000+90*86400, 0),
		IssuingCertificateURL: []string{base + "/issuer"}, CRLDistributionPoints: []string{base + "/crl"}}
	der, err := x509.CreateCertificate(rand.Reader, tpl, ca.cert, &k.PublicKey, ca.key)
	if err != nil {
		t.Fatal(err)
	}
	return der
}

// crlServer serves an issuer certificate at /issuer and a CRL at /crl.
type crlServer struct {
	*httptest.Server
	mu          sync.Mutex
	issuer, crl []byte
}

func newCRLServer(t *testing.T) *crlServer {
	s := &crlServer{}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.mu.Lock()
		defer s.mu.Unlock()
		switch r.URL.Path {
		case "/issuer":
			w.Write(s.issuer)
		case "/crl":
			w.Write(s.crl)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(s.Close)
	return s
}

func (s *crlServer) set(issuer, crl []byte) {
	s.mu.Lock()
	s.issuer, s.crl = issuer, crl
	s.mu.Unlock()
}

func parse(t *testing.T, der []byte) *x509.Certificate {
	t.Helper()
	c, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestRevocation(t *testing.T) {
	ca, other := newTestCA(t, "Test CA E1"), newTestCA(t, "Test CA E1")
	srv := newCRLServer(t)
	a := &auditor{hc: srv.Client()}
	c := parse(t, ca.leaf(t, srv.URL, 42, "api.private.vgallant.ai"))
	pemIssuer := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: ca.cert.Raw})

	for _, tc := range []struct {
		name        string
		issuer, crl []byte
		reason      string // "" not revoked
		err         string
	}{
		{"listed", ca.cert.Raw, ca.crl(t, map[int64]int{41: 1, 42: 5}), "cessationOfOperation", ""},
		{"listed, issuer as PEM", pemIssuer, ca.crl(t, map[int64]int{42: 1}), "keyCompromise", ""},
		{"listed without a reason", ca.cert.Raw, ca.crl(t, map[int64]int{42: 0}), "unspecified", ""},
		{"not listed", ca.cert.Raw, ca.crl(t, map[int64]int{41: 5}), "", ""},
		{"on hold is not revoked", ca.cert.Raw, ca.crl(t, map[int64]int{42: 6}), "", ""},
		{"CRL signed by another key", ca.cert.Raw, other.crl(t, map[int64]int{42: 5}), "", "CRL " + srv.URL + "/crl"},
		{"issuer did not sign the certificate", other.cert.Raw, ca.crl(t, map[int64]int{42: 5}), "", "issuer " + srv.URL + "/issuer"},
		{"CRL unreadable", ca.cert.Raw, []byte("not a CRL"), "", "CRL " + srv.URL + "/crl"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv.set(tc.issuer, tc.crl)
			rv, err := a.revocation(context.Background(), c)
			switch {
			case tc.err != "":
				if err == nil || !strings.Contains(err.Error(), tc.err) || rv != nil {
					t.Fatalf("got %+v, %v; want an error naming %q", rv, err, tc.err)
				}
			case err != nil:
				t.Fatal(err)
			case tc.reason == "":
				if rv != nil {
					t.Fatalf("got %+v, want not revoked", rv)
				}
			case rv == nil || rv.Reason != tc.reason || rv.CRL != srv.URL+"/crl" || !rv.At.Equal(time.Unix(1_800_000_600, 0)):
				t.Fatalf("got %+v, want revoked (%s)", rv, tc.reason)
			}
		})
	}
}

func TestRevocationNeedsURLs(t *testing.T) {
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	c := parse(t, mkCert(t, certOpts{names: []string{"api.private.vgallant.ai"}, serial: 9, key: k}))
	if _, err := (&auditor{}).revocation(context.Background(), c); err == nil || !strings.Contains(err.Error(), "no issuer URL") {
		t.Fatalf("got %v", err)
	}
}

// A certificate no published release accounts for fails the audit unless
// its CA has revoked it; then it is listed as REVOKED and the audit passes.
func TestAuditReportsRevoked(t *testing.T) {
	ca := newTestCA(t, "Test CA E1")
	srv := newCRLServer(t)
	srv.set(ca.cert.Raw, ca.crl(t, map[int64]int{42: 5}))
	var recs []store.Entry
	run := func(ders ...[]byte) *Report {
		s := certSet{}
		for _, d := range ders {
			if err := s.add(d, "file"); err != nil {
				t.Fatal(err)
			}
		}
		a := &auditor{r: store.Dir(t.TempDir()), hc: srv.Client(), gens: map[string]*genesisResult{},
			ix: &store.Index{Format: store.IndexFormat, Records: recs}}
		rep := &Report{Domain: "api.private.vgallant.ai", CT: map[string]int{"file": len(ders)}, CTErrors: map[string]string{}}
		a.audit(context.Background(), s, rep)
		return rep
	}
	revoked := ca.leaf(t, srv.URL, 42, "api.private.vgallant.ai", "r00.api.private.vgallant.ai")
	live := ca.leaf(t, srv.URL, 43, "api.private.vgallant.ai")

	rep := run(revoked)
	f := rep.Certificates[0]
	if rep.Result != "PASS" || f.Verdict != "REVOKED" || f.Revoked == nil || f.Revoked.Reason != "cessationOfOperation" ||
		!strings.Contains(f.Why, "no issuance record") {
		t.Fatalf("report %+v, finding %+v", rep, f)
	}

	rep = run(revoked, live)
	verdicts := map[string]string{}
	for _, f := range rep.Certificates {
		verdicts[f.Serial] = f.Verdict + ": " + f.Why
	}
	if rep.Result != "FAIL" || !strings.HasPrefix(verdicts[serialHex(parse(t, revoked))], "REVOKED") ||
		!strings.HasSuffix(verdicts[serialHex(parse(t, live))], "not revoked (its CA's CRL)") {
		t.Fatalf("result %s, verdicts %v", rep.Result, verdicts)
	}

	// A record that names the certificate, but does not check out, is still
	// one CT shows.
	rc := parse(t, revoked)
	recs = []store.Entry{{SHA256: strings.Repeat("ab", 32), Type: "issuance", Time: time.Now().Add(-2 * time.Hour),
		Serial: serialHex(rc), SPKISHA256: spkiSHA256(rc), NotAfter: time.Now().Add(24 * time.Hour)}}
	rep = run(revoked)
	if f := rep.Certificates[0]; rep.Result != "PASS" || f.Verdict != "REVOKED" || len(rep.NotInCT) != 0 {
		t.Fatalf("report %+v", rep)
	}
	rep = run()
	if len(rep.NotInCT) != 1 {
		t.Fatalf("not in CT: %v", rep.NotInCT)
	}

	srv.set(ca.cert.Raw, []byte("not a CRL"))
	rep = run(revoked)
	if f := rep.Certificates[0]; rep.Result != "FAIL" || f.Verdict != "FAIL" || !strings.Contains(f.Why, "revocation not known") {
		t.Fatalf("report %+v", rep)
	}
}
