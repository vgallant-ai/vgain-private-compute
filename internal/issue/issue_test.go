package issue

import (
	"context"
	"crypto/rsa"
	"crypto/tls"
	"encoding/base64"
	"math/big"
	"strings"
	"testing"
)

// RFC 7638 §3.1: the example RSA key and its SHA-256 thumbprint.
func TestThumbprintRFC7638(t *testing.T) {
	n, err := base64.RawURLEncoding.DecodeString("0vx7agoebGcQSuuPiLJXZptN9nndrQmbXEps2aiAFbWhM78LhWx4cbbfAAtVT86zwu1RK7aPFFxuhDR1L6tSoc_BJECPebWKRXjBZCiFV4n3oknjhMstn64tZ_2W-5JsGY4Hc5n9yBXArwl93lqt7_RN5w6Cf0h4QyQ5v-65YGjQR0_FDW2QvzqY368QQMicAtaSqzs8KJZgnYb9c7d0zgdAZHzu6qMQvRL5hajrn1n91CbOpbISD08qNLyrdkt-bFTWhAI4vMQFh6WeZu0fM4lFd2NcRwr3XPksINHaQ-G_xBniIqbw0Ls1jF44-csFCur-kEgU8awapJzKnqDKgw")
	if err != nil {
		t.Fatal(err)
	}
	tp, err := Thumbprint(&rsa.PublicKey{N: new(big.Int).SetBytes(n), E: 65537})
	if err != nil {
		t.Fatal(err)
	}
	if tp != "NzbLsXh8uDCcd-6MNwXF4W_7noWXFZAfHkxZsRGC9Xs" {
		t.Fatalf("thumbprint %s", tp)
	}
}

func TestALPNAnswersOnlyAllowedAccounts(t *testing.T) {
	a := &ALPN{Domain: "api.private.vgallant.ai"}
	a.Allow([]string{"OWN", "PEER"})
	for ka, want := range map[string]bool{
		"token.OWN": true, "token.PEER": true, "token.FOREIGN": false, "OWN": false, "token.": false,
		"token.own": false, "token.OWN.x": false,
	} {
		if a.ok(ka) != want {
			t.Fatalf("key authorization %q: ok = %v", ka, !want)
		}
	}
	a.Allow([]string{"PEER"})
	if a.ok("token.OWN") {
		t.Fatal("Allow did not replace the list")
	}
}

func TestALPNScope(t *testing.T) {
	a := &ALPN{Domain: "api.private.vgallant.ai"}
	for name, want := range map[string]bool{
		"api.private.vgallant.ai": true, "r00.api.private.vgallant.ai": true, "R01.API.private.vgallant.ai.": true,
		"xapi.private.vgallant.ai": false, "private.vgallant.ai": false, "api.private.vgallant.ai.evil.example": false,
		"vgallant.ai": false, "": false,
	} {
		if a.inScope(name) != want {
			t.Fatalf("%q in scope = %v", name, !want)
		}
	}
	if err := a.Present(context.Background(), "other.vgallant.ai", "", "t.OWN"); err == nil || !strings.Contains(err.Error(), "not under") {
		t.Fatalf("Present out of scope: %v", err)
	}
}

func TestALPNRefusesBeforeValkey(t *testing.T) {
	gc := (&ALPN{Domain: "api.private.vgallant.ai"}).TLSConfig().GetCertificate // RDB nil: a lookup would panic
	if _, err := gc(&tls.ClientHelloInfo{ServerName: "api.private.vgallant.ai", SupportedProtos: []string{"h2", "http/1.1"}}); err == nil || !strings.Contains(err.Error(), "not an acme-tls/1") {
		t.Fatalf("ordinary handshake: %v", err)
	}
	if _, err := gc(&tls.ClientHelloInfo{ServerName: "www.vgallant.ai", SupportedProtos: []string{"acme-tls/1"}}); err == nil || !strings.Contains(err.Error(), "not in scope") {
		t.Fatalf("name out of scope: %v", err)
	}
}
