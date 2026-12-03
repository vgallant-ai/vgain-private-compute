package main

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/asn1"
	"math/big"
	"strings"
	"testing"
	"time"

	"github.com/vgallant-ai/vgain-private-compute/tools/internal/store"
)

type certOpts struct {
	names   []string
	serial  int64
	key     *ecdsa.PrivateKey
	precert bool
	issuer  string
}

func mkCert(t *testing.T, o certOpts) []byte {
	t.Helper()
	ca, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	iss := o.issuer
	if iss == "" {
		iss = "Test CA E1"
	}
	tpl := &x509.Certificate{SerialNumber: big.NewInt(o.serial), Subject: pkix.Name{CommonName: o.names[0]},
		Issuer: pkix.Name{CommonName: iss}, DNSNames: o.names,
		NotBefore: time.Unix(1_800_000_000, 0), NotAfter: time.Unix(1_800_000_000+90*86400, 0)}
	if o.precert {
		null, _ := asn1.Marshal(asn1.NullRawValue)
		tpl.ExtraExtensions = []pkix.Extension{{Id: poison, Critical: true, Value: null}}
	}
	parent := &x509.Certificate{SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: iss}}
	der, err := x509.CreateCertificate(rand.Reader, tpl, parent, &o.key.PublicKey, ca)
	if err != nil {
		t.Fatal(err)
	}
	return der
}

func TestCovers(t *testing.T) {
	d := "api.private.vgallant.ai"
	for n, want := range map[string]bool{
		"api.private.vgallant.ai":      true,
		"r00.api.private.vgallant.ai":  true,
		"*.api.private.vgallant.ai":    true,
		"*.private.vgallant.ai":        true, // also serves the API name
		"private.vgallant.ai":          false,
		"*.vgallant.ai":                false, // one label only
		"xapi.private.vgallant.ai":     false,
		"api.private.vgallant.ai.evil": false,
	} {
		if covers(n, d) != want {
			t.Errorf("covers(%q) = %v", n, !want)
		}
	}
}

func TestCertSetMergesPrecert(t *testing.T) {
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	s := certSet{}
	n := []string{"r00.api.private.vgallant.ai", "api.private.vgallant.ai"}
	if err := s.add(mkCert(t, certOpts{names: n, serial: 7, key: k, precert: true}), "crt.sh"); err != nil {
		t.Fatal(err)
	}
	if err := s.add(mkCert(t, certOpts{names: n, serial: 7, key: k}), "certspotter"); err != nil {
		t.Fatal(err)
	}
	if len(s) != 1 {
		t.Fatalf("%d entries, want 1", len(s))
	}
	for _, c := range s {
		if c.Precert || len(c.Sources) != 2 {
			t.Fatalf("merged %+v", c)
		}
	}
}

func audit(t *testing.T, staging bool, ders ...[]byte) *Report {
	t.Helper()
	s := certSet{}
	for _, d := range ders {
		if err := s.add(d, "file"); err != nil {
			t.Fatal(err)
		}
	}
	a := &auditor{r: store.Dir(t.TempDir()), staging: staging, gens: map[string]*genesisResult{},
		ix: &store.Index{Format: store.IndexFormat}}
	rep := &Report{Domain: "api.private.vgallant.ai", CT: map[string]int{"file": len(ders)}, CTErrors: map[string]string{}}
	a.audit(context.Background(), s, rep)
	return rep
}

func TestAuditFailsWithoutRecord(t *testing.T) {
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	rep := audit(t, false,
		mkCert(t, certOpts{names: []string{"*.private.vgallant.ai"}, serial: 9, key: k}),
		mkCert(t, certOpts{names: []string{"other.vgallant.ai"}, serial: 10, key: k}))
	if rep.Result != "FAIL" || len(rep.Certificates) != 1 || !strings.Contains(rep.Certificates[0].Why, "no issuance record") {
		t.Fatalf("report %+v", rep)
	}
}

func TestAuditSkipsStagingOnlyInProd(t *testing.T) {
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	der := mkCert(t, certOpts{names: []string{"api.private.vgallant.ai"}, serial: 11, key: k, issuer: "(STAGING) Ersatz Edamame E1"})
	if rep := audit(t, false, der); rep.Result != "PASS" || rep.Certificates[0].Verdict != "SKIP" {
		t.Fatalf("prod: %+v", rep)
	}
	if rep := audit(t, true, der); rep.Result != "FAIL" {
		t.Fatalf("staging: %+v", rep)
	}
}

func TestAuditIncompleteWhenASourceFails(t *testing.T) {
	a := &auditor{r: store.Dir(t.TempDir()), gens: map[string]*genesisResult{}, ix: &store.Index{Format: store.IndexFormat}}
	rep := &Report{Domain: "api.private.vgallant.ai", CT: map[string]int{}, CTErrors: map[string]string{"crtsh": "HTTP 502"}}
	a.audit(context.Background(), certSet{}, rep)
	if rep.Result != "INCOMPLETE" {
		t.Fatalf("result %s", rep.Result)
	}
}
