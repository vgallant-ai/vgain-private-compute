// Package tlsid is the enclave's TLS identity.
//
//   - The key (ECDSA P-256) is made in enclave memory at start and never
//     written anywhere; a restart makes a new one.
//   - Until a CA chain for that key is installed (the broker gets one
//     from Let's Encrypt), the enclave serves a self-signed certificate.
//     Clients then trust it through attest-v1, which binds this key's SPKI.
//   - TLS 1.3 only, X25519MLKEM768 preferred and X25519 as fallback.
package tlsid

import (
	"bytes"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"errors"
	"fmt"
	"math/big"
	"sync/atomic"
	"time"
)

type Identity struct {
	key   *ecdsa.PrivateKey
	spki  []byte
	names []string
	cur   atomic.Pointer[tls.Certificate]
	ca    atomic.Bool
}

func New(names []string) (*Identity, error) {
	if len(names) == 0 {
		return nil, errors.New("tlsid: no names")
	}
	k, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return nil, err
	}
	spki, err := x509.MarshalPKIXPublicKey(&k.PublicKey)
	if err != nil {
		return nil, err
	}
	id := &Identity{key: k, spki: spki, names: names}
	if err := id.selfSign(); err != nil {
		return nil, err
	}
	return id, nil
}

func (id *Identity) selfSign() error {
	serial, err := rand.Int(rand.Reader, new(big.Int).Lsh(big.NewInt(1), 127))
	if err != nil {
		return err
	}
	now := time.Now()
	tpl := &x509.Certificate{
		SerialNumber:          serial,
		Subject:               pkix.Name{CommonName: id.names[0]},
		DNSNames:              id.names,
		NotBefore:             now.Add(-time.Minute),
		NotAfter:              now.Add(90 * 24 * time.Hour),
		KeyUsage:              x509.KeyUsageDigitalSignature,
		ExtKeyUsage:           []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		BasicConstraintsValid: true,
	}
	der, err := x509.CreateCertificate(rand.Reader, tpl, tpl, &id.key.PublicKey, id.key)
	if err != nil {
		return err
	}
	leaf, _ := x509.ParseCertificate(der)
	id.cur.Store(&tls.Certificate{Certificate: [][]byte{der}, PrivateKey: id.key, Leaf: leaf})
	return nil
}

// SPKI is the DER SubjectPublicKeyInfo of the TLS key (attest-v1 input).
func (id *Identity) SPKI() []byte { return id.spki }

func (id *Identity) SPKIHash() [32]byte { return sha256.Sum256(id.spki) }

func (id *Identity) Names() []string { return id.names }

// CASigned reports whether a CA chain is installed.
func (id *Identity) CASigned() bool { return id.ca.Load() }

// CSR is a PEM certificate request for the identity's names (for the broker).
func (id *Identity) CSR() ([]byte, error) {
	der, err := x509.CreateCertificateRequest(rand.Reader, &x509.CertificateRequest{
		Subject: pkix.Name{CommonName: id.names[0]}, DNSNames: id.names}, id.key)
	if err != nil {
		return nil, err
	}
	return pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE REQUEST", Bytes: der}), nil
}

// Install makes a CA-issued chain current. The leaf must be for this
// identity's key and names and be valid now; anything else is refused, so a
// wrong chain can at worst be ignored, never used.
func (id *Identity) Install(chainPEM []byte) error {
	var ders [][]byte
	rest := chainPEM
	for {
		var b *pem.Block
		b, rest = pem.Decode(rest)
		if b == nil {
			break
		}
		if b.Type == "CERTIFICATE" {
			ders = append(ders, b.Bytes)
		}
	}
	if len(ders) == 0 {
		return errors.New("tlsid: no certificates in the chain")
	}
	leaf, err := x509.ParseCertificate(ders[0])
	if err != nil {
		return fmt.Errorf("tlsid: leaf: %w", err)
	}
	if !bytes.Equal(leaf.RawSubjectPublicKeyInfo, id.spki) {
		return errors.New("tlsid: the leaf is for another key")
	}
	now := time.Now()
	if now.Before(leaf.NotBefore) || now.After(leaf.NotAfter) {
		return errors.New("tlsid: the leaf is not valid now")
	}
	for _, n := range id.names {
		if leaf.VerifyHostname(n) != nil {
			return fmt.Errorf("tlsid: the leaf does not cover %s", n)
		}
	}
	id.cur.Store(&tls.Certificate{Certificate: ders, PrivateKey: id.key, Leaf: leaf})
	id.ca.Store(true)
	return nil
}

// Leaf returns the current leaf certificate (PEM chain).
func (id *Identity) ChainPEM() []byte {
	var buf bytes.Buffer
	for _, d := range id.cur.Load().Certificate {
		_ = pem.Encode(&buf, &pem.Block{Type: "CERTIFICATE", Bytes: d})
	}
	return buf.Bytes()
}

// Curves: post-quantum hybrid first, classical fallback.
var Curves = []tls.CurveID{tls.X25519MLKEM768, tls.X25519}

func (id *Identity) ServerConfig() *tls.Config {
	return &tls.Config{
		MinVersion:       tls.VersionTLS13,
		CurvePreferences: Curves,
		NextProtos:       []string{"h2", "http/1.1"},
		GetCertificate: func(*tls.ClientHelloInfo) (*tls.Certificate, error) {
			return id.cur.Load(), nil
		},
	}
}

// PinnedClientConfig accepts exactly one server key (by SPKI SHA-256), for
// enclave-to-enclave calls after the peer was attested. With want == zero it
// accepts any key and reports the one seen through got (first contact).
func PinnedClientConfig(want [32]byte, got *[32]byte) *tls.Config {
	return &tls.Config{
		MinVersion:         tls.VersionTLS13,
		CurvePreferences:   Curves,
		InsecureSkipVerify: true, // replaced by the SPKI pin below (attested key, not a CA)
		VerifyConnection: func(cs tls.ConnectionState) error {
			if len(cs.PeerCertificates) == 0 {
				return errors.New("tlsid: peer sent no certificate")
			}
			h := sha256.Sum256(cs.PeerCertificates[0].RawSubjectPublicKeyInfo)
			if got != nil {
				*got = h
			}
			if want != ([32]byte{}) && h != want {
				return errors.New("tlsid: peer key is not the attested one")
			}
			return nil
		},
	}
}
