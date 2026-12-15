package main

import (
	"crypto/x509"
	"crypto/x509/pkix"
	"testing"

	"github.com/vgallant-ai/vgain-private-compute/internal/issue"
)

func issuedBy(org string) *x509.Certificate {
	return &x509.Certificate{Issuer: pkix.Name{Organization: []string{org}}}
}

// The issuing CA is read from the certificate, so ARI and revocation reach
// it even after a restart, when nothing about past issuance is in memory.
func TestIssuerAccount(t *testing.T) {
	le := &issue.Account{Directory: "https://acme-v02.api.letsencrypt.org/directory"}
	gts := &issue.Account{Directory: "https://dv.acme-v02.api.pki.goog/directory"}
	leStg := &issue.Account{Directory: "https://acme-staging-v02.api.letsencrypt.org/directory"}
	gtsTest := &issue.Account{Directory: "https://dv.acme-v02.test-api.pki.goog/directory"}
	other := &issue.Account{Directory: "https://acme.example.com/directory"}
	for _, c := range []struct {
		name  string
		org   string
		accts []*issue.Account
		want  *issue.Account
	}{
		{"LE leaf, GTS first", "Let's Encrypt", []*issue.Account{gts, le}, le},
		{"GTS leaf, LE first", "Google Trust Services", []*issue.Account{le, gts}, gts},
		{"GTS LLC leaf", "Google Trust Services LLC", []*issue.Account{le, gts}, gts},
		{"LE staging leaf", "(STAGING) Let's Encrypt", []*issue.Account{gtsTest, leStg}, leStg},
		{"GTS leaf, no GTS account", "Google Trust Services", []*issue.Account{le}, nil},
		{"unknown issuer", "Example CA", []*issue.Account{le, gts}, nil},
		{"unknown directory", "Let's Encrypt", []*issue.Account{other}, nil},
	} {
		if got := issuerAccount(issuedBy(c.org), c.accts); got != c.want {
			t.Errorf("%s: got %v, want %v", c.name, got, c.want)
		}
	}
}

// Each certificate is revoked through the CA that issued it; one from
// neither CA goes to the primary (accounts[0]), as before the change.
func TestRevokeGroups(t *testing.T) {
	le := &issue.Account{Directory: "https://acme-v02.api.letsencrypt.org/directory"}
	gts := &issue.Account{Directory: "https://dv.acme-v02.api.pki.goog/directory"}
	cLE, cGTS, cX := issuedBy("Let's Encrypt"), issuedBy("Google Trust Services"), issuedBy("Example CA")
	gs := revokeGroups([]*x509.Certificate{cGTS, cLE, cX}, []*issue.Account{le, gts})
	if len(gs) != 2 {
		t.Fatalf("%d groups, want 2", len(gs))
	}
	if gs[0].acct != le || len(gs[0].certs) != 2 || gs[0].certs[0] != cLE || gs[0].certs[1] != cX {
		t.Errorf("primary group %v %v", gs[0].acct, gs[0].certs)
	}
	if gs[1].acct != gts || len(gs[1].certs) != 1 || gs[1].certs[0] != cGTS {
		t.Errorf("GTS group %v %v", gs[1].acct, gs[1].certs)
	}
	// Without a GTS account, a GTS certificate still goes to the primary.
	gs = revokeGroups([]*x509.Certificate{cGTS}, []*issue.Account{le})
	if len(gs) != 1 || gs[0].acct != le {
		t.Errorf("single account: %v", gs)
	}
}
