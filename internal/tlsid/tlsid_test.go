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

func TestInstallRefusesForeignKey(t *testing.T) {
	id, _ := New([]string{"api.private.vgallant.ai"})
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	tpl := &x509.Certificate{SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: "x"},
		DNSNames: []string{"api.private.vgallant.ai"}, NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(time.Hour)}
	der, _ := x509.CreateCertificate(rand.Reader, tpl, tpl, &k.PublicKey, k)
	if err := id.Install(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})); err == nil {
		t.Fatal("chain for another key installed")
	}
	// same key, right names: accepted
	tpl.SerialNumber = big.NewInt(2)
	der, _ = x509.CreateCertificate(rand.Reader, tpl, tpl, &id.key.PublicKey, k)
	if err := id.Install(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})); err != nil {
		t.Fatalf("own key refused: %v", err)
	}
	if !id.CASigned() {
		t.Fatal("not marked CA-signed")
	}
}
