package tlsid

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"math/big"
	"strings"
	"testing"
	"time"
)

func TestPQHandshakeAndPin(t *testing.T) {
	id, err := New([]string{"r00.api.private.vgallant.ai", "api.private.vgallant.ai"})
	if err != nil {
		t.Fatal(err)
	}
	ln, err := tls.Listen("tcp", "127.0.0.1:0", id.ServerConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			_ = c.(*tls.Conn).Handshake()
			c.Close()
		}
	}()
	var seen [32]byte
	c, err := tls.Dial("tcp", ln.Addr().String(), PinnedClientConfig([32]byte{}, &seen))
	if err != nil {
		t.Fatal(err)
	}
	if st := c.ConnectionState(); st.CurveID != tls.X25519MLKEM768 {
		t.Fatalf("curve %v, want X25519MLKEM768", st.CurveID)
	}
	c.Close()
	if seen != id.SPKIHash() {
		t.Fatal("seen key differs")
	}
	if c, err := tls.Dial("tcp", ln.Addr().String(), PinnedClientConfig(id.SPKIHash(), nil)); err != nil {
		t.Fatalf("pinned dial: %v", err)
	} else {
		c.Close()
	}
	var other [32]byte
	other[0] = 1
	if _, err := tls.Dial("tcp", ln.Addr().String(), PinnedClientConfig(other, nil)); err == nil {
		t.Fatal("wrong pin accepted")
	}
}

// testCA makes a root and returns it with a function that issues a leaf for
// the given key and names under it.
func testCA(t *testing.T) (*x509.Certificate, func(pub *ecdsa.PublicKey, names []string) []byte) {
	t.Helper()
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	tpl := &x509.Certificate{SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: "test root"},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(24 * time.Hour),
		IsCA: true, BasicConstraintsValid: true, KeyUsage: x509.KeyUsageCertSign}
	der, err := x509.CreateCertificate(rand.Reader, tpl, tpl, &k.PublicKey, k)
	if err != nil {
		t.Fatal(err)
	}
	root, _ := x509.ParseCertificate(der)
	serial := int64(100)
	return root, func(pub *ecdsa.PublicKey, names []string) []byte {
		serial++
		lt := &x509.Certificate{SerialNumber: big.NewInt(serial), Subject: pkix.Name{CommonName: names[0]},
			DNSNames: names, NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(time.Hour),
			KeyUsage: x509.KeyUsageDigitalSignature, ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth}}
		d, err := x509.CreateCertificate(rand.Reader, lt, root, pub, k)
		if err != nil {
			t.Fatal(err)
		}
		return append(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: d}),
			pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: root.Raw})...)
	}
}

func TestInstall(t *testing.T) {
	names := []string{"api.private.vgallant.ai", "r00.api.private.vgallant.ai"}
	id, _ := New(names)
	root, issue := testCA(t)
	_, foreign := testCA(t) // an attacker's own CA

	// no roots configured: nothing installs
	if err := id.Install(issue(&id.key.PublicKey, names)); err == nil {
		t.Fatal("installed with no roots configured")
	}
	id.Roots = x509.NewCertPool()
	id.Roots.AddCert(root)

	other, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err := id.Install(issue(&other.PublicKey, names)); err == nil {
		t.Fatal("chain for another key installed")
	}
	if err := id.Install(issue(&id.key.PublicKey, names[:1])); err == nil {
		t.Fatal("chain missing a name installed")
	}
	// the audit's case: right key and names, made-up CA
	if err := id.Install(foreign(&id.key.PublicKey, names)); err == nil || !strings.Contains(err.Error(), "pinned CA root") {
		t.Fatalf("chain from a foreign CA installed: %v", err)
	}
	if id.CASigned() {
		t.Fatal("marked CA-signed after refusals")
	}
	if err := id.Install(issue(&id.key.PublicKey, names)); err != nil {
		t.Fatalf("chain from a pinned root refused: %v", err)
	}
	if !id.CASigned() {
		t.Fatal("not marked CA-signed")
	}
}

func TestRoots(t *testing.T) {
	for _, sets := range []string{"", "public", "public,staging", "staging"} {
		if _, err := Roots(sets); err != nil {
			t.Fatalf("%q: %v", sets, err)
		}
	}
	if _, err := Roots("public,other"); err == nil {
		t.Fatal("unknown root set accepted")
	}
	p, _ := Roots("public")
	if n := len(p.Subjects()); n != 8 { //nolint:staticcheck // count only
		t.Fatalf("public roots: %d, want 8", n)
	}
}

func TestPublicServerConfigTLS12(t *testing.T) {
	id, err := New([]string{"api.private.vgallant.ai"})
	if err != nil {
		t.Fatal(err)
	}
	ln, err := tls.Listen("tcp", "127.0.0.1:0", id.PublicServerConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			_ = c.(*tls.Conn).Handshake()
			c.Close()
		}
	}()
	dial := func(c *tls.Config) (tls.ConnectionState, error) {
		c.InsecureSkipVerify = true
		conn, err := tls.Dial("tcp", ln.Addr().String(), c)
		if err != nil {
			return tls.ConnectionState{}, err
		}
		defer conn.Close()
		return conn.ConnectionState(), nil
	}
	// TLS 1.3 clients are unchanged: hybrid post-quantum group first.
	if st, err := dial(&tls.Config{}); err != nil || st.Version != tls.VersionTLS13 || st.CurveID != tls.X25519MLKEM768 {
		t.Fatalf("TLS 1.3: %v version %x curve %v", err, st.Version, st.CurveID)
	}
	// A TLS 1.2-only client with an AEAD suite and P-256 only connects.
	st, err := dial(&tls.Config{MaxVersion: tls.VersionTLS12, CurvePreferences: []tls.CurveID{tls.CurveP256},
		CipherSuites: []uint16{tls.TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384}})
	if err != nil || st.Version != tls.VersionTLS12 || st.CipherSuite != tls.TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384 {
		t.Fatalf("TLS 1.2 AEAD: %v version %x suite %x", err, st.Version, st.CipherSuite)
	}
	// CBC suites and TLS 1.1 are refused.
	if _, err := dial(&tls.Config{MaxVersion: tls.VersionTLS12,
		CipherSuites: []uint16{tls.TLS_ECDHE_ECDSA_WITH_AES_128_CBC_SHA, tls.TLS_ECDHE_ECDSA_WITH_AES_256_CBC_SHA}}); err == nil {
		t.Fatal("TLS 1.2 CBC suite accepted")
	}
	if _, err := dial(&tls.Config{MinVersion: tls.VersionTLS10, MaxVersion: tls.VersionTLS11}); err == nil {
		t.Fatal("TLS 1.1 accepted")
	}
	// TLS 1.1 would fail above for want of an AEAD suite even with a lower
	// floor, so check the floor itself.
	if c := id.PublicServerConfig(); c.MinVersion != tls.VersionTLS12 {
		t.Fatalf("PublicServerConfig MinVersion %x, want TLS 1.2", c.MinVersion)
	}
	// Enclave-to-enclave config stays TLS 1.3 only.
	if c := id.ServerConfig(); c.MinVersion != tls.VersionTLS13 {
		t.Fatal("ServerConfig no longer TLS 1.3 only")
	}
}
