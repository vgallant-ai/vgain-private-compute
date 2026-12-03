package main

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/hex"
	"math/big"
	"strings"
	"testing"
	"time"
)

func testCRL(t *testing.T, next time.Time) []byte {
	t.Helper()
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	tmpl := &x509.Certificate{SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: "test CA"},
		NotBefore: next.Add(-60 * 24 * time.Hour), NotAfter: next.Add(time.Hour),
		IsCA: true, BasicConstraintsValid: true, KeyUsage: x509.KeyUsageCRLSign | x509.KeyUsageCertSign}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &k.PublicKey, k)
	if err != nil {
		t.Fatal(err)
	}
	ca, _ := x509.ParseCertificate(der)
	crl, err := x509.CreateRevocationList(rand.Reader, &x509.RevocationList{Number: big.NewInt(1),
		ThisUpdate: next.Add(-30 * 24 * time.Hour), NextUpdate: next}, ca, k)
	if err != nil {
		t.Fatal(err)
	}
	return crl
}

func TestNextUpdate(t *testing.T) {
	want := time.Date(2026, 11, 21, 0, 11, 1, 0, time.UTC)
	next := want.Truncate(time.Second)
	crl := testCRL(t, next)
	for _, c := range []struct {
		kind string
		body []byte
	}{
		{"tcb", []byte(`{"tcbInfo":{"id":"TDX","issueDate":"2026-10-22T00:11:01Z","nextUpdate":"2026-11-21T00:11:01Z"},"signature":"00"}`)},
		{"qe", []byte(`{"enclaveIdentity":{"id":"TD_QE","nextUpdate":"2026-11-21T00:11:01Z"},"signature":"00"}`)},
		{"crl-der", crl},
		{"crl-hex", []byte(hex.EncodeToString(crl) + "\n")},
	} {
		got, err := nextUpdate(c.kind, c.body)
		if err != nil || !got.Equal(next) {
			t.Errorf("%s: %v %v", c.kind, got, err)
		}
	}
	// The wrong document for the kind, or none, is an error, not a zero date.
	for kind, body := range map[string]string{
		"tcb":     `{"enclaveIdentity":{"nextUpdate":"2026-11-21T00:11:01Z"}}`,
		"qe":      `{"tcbInfo":{"nextUpdate":"2026-11-21T00:11:01Z"}}`,
		"crl-hex": "zz",
		"crl-der": "not a crl",
	} {
		if _, err := nextUpdate(kind, []byte(body)); err == nil {
			t.Errorf("%s: %q accepted", kind, body)
		}
	}
}

func TestPCCSConditions(t *testing.T) {
	now := time.Date(2026, 12, 3, 0, 0, 0, 0, time.UTC)
	exp := map[string]time.Time{
		"expired":  now.Add(-12 * 24 * time.Hour),
		"soon":     now.Add(3 * 24 * time.Hour),
		"fine":     now.Add(25 * 24 * time.Hour),
		"boundary": now, // nextUpdate reached: expired
	}
	got := pccsConditions(exp, map[string]string{"root CA CRL": "HTTP 503"}, now, 7*24*time.Hour)
	if len(got) != 4 {
		t.Fatalf("conditions %v", got)
	}
	if !strings.Contains(got["pccs-expiry:expired"].text, "EXPIRED") || !strings.Contains(got["pccs-expiry:boundary"].text, "EXPIRED") {
		t.Errorf("expired: %v", got)
	}
	if s := got["pccs-expiry:soon"].text; !strings.Contains(s, "within 7 days") || strings.Contains(s, "EXPIRED") {
		t.Errorf("soon: %q", s)
	}
	if _, ok := got["pccs-expiry:fine"]; ok {
		t.Error("data 25 days from expiry alerted")
	}
	if c := got["pccs-unreadable:root CA CRL"]; c.grace != 30*time.Minute {
		t.Errorf("unreadable: %+v", c)
	}
	// The text names an absolute date only, so it does not change between
	// passes (a changed text re-sends the alert).
	again := pccsConditions(exp, nil, now.Add(5*time.Minute), 7*24*time.Hour)
	if again["pccs-expiry:soon"].text != got["pccs-expiry:soon"].text {
		t.Error("the alert text changes from pass to pass")
	}
}
