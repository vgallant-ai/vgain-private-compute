// Package tlsid is the enclave's TLS identity.
//
//   - The key (ECDSA P-256) is made in enclave memory at start and never
//     written anywhere; a restart makes a new one.
//   - Until a CA chain for that key is installed (the broker gets one
//     from Let's Encrypt), the enclave serves a self-signed certificate.
//     Clients then trust it through attest-v1, which binds this key's SPKI.
//   - A chain is installed only if it leads to one of the pinned public CA
//     roots (Roots) for every name: the install route is reachable from the
//     internet, so the chain itself must prove it came from a public CA.
//   - Enclave-to-enclave TLS (ServerConfig, PinnedClientConfig) is TLS 1.3
//     only, X25519MLKEM768 preferred and X25519 as fallback.
//   - The public API listener (PublicServerConfig) also accepts TLS 1.2 for
//     clients whose platform TLS stops there, limited to forward-secret AEAD
//     suites (RFC 9325). TLS 1.3 clients get the same settings as above.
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
	"embed"
	"encoding/pem"
	"errors"
	"fmt"
	"math/big"
	"strings"
	"sync/atomic"
	"time"

	"slices"
)

// The CA roots a served chain may lead to, baked into the measured image.
// Public: the roots of the two CAs the brokers order from, Let's Encrypt
// (ISRG Root X1, X2, YE, YR) and Google Trust Services (GTS Root R1–R4).
// Staging: Let's Encrypt's staging roots, for test deployments only.
//
//go:embed roots/*.pem
var rootFiles embed.FS

var rootSets = map[string][]string{
	"public": {"isrg-root-x1.pem", "isrg-root-x2.pem", "isrg-root-ye.pem", "isrg-root-yr.pem",
		"gts-root-r1.pem", "gts-root-r2.pem", "gts-root-r3.pem", "gts-root-r4.pem"},
	"staging": {"stg-root-x1.pem", "stg-root-x2.pem"},
}

// Roots builds a pool from a comma-separated list of root sets ("public",
// "staging"). An empty list means "public".
func Roots(sets string) (*x509.CertPool, error) {
	if strings.TrimSpace(sets) == "" {
		sets = "public"
	}
	pool := x509.NewCertPool()
	for _, set := range strings.Split(sets, ",") {
		files, ok := rootSets[strings.TrimSpace(set)]
		if !ok {
			return nil, fmt.Errorf("tlsid: unknown root set %q", set)
		}
		for _, f := range files {
			p, err := rootFiles.ReadFile("roots/" + f)
			if err != nil || !pool.AppendCertsFromPEM(p) {
				return nil, fmt.Errorf("tlsid: root %s unreadable", f)
			}
		}
	}
	return pool, nil
}

type Identity struct {
	key   *ecdsa.PrivateKey
	spki  []byte
	names []string
	cur   atomic.Pointer[tls.Certificate]
	ca    atomic.Bool

	// Roots are the CA roots an installed chain must lead to. Install
	// refuses every chain while it is nil.
	Roots *x509.CertPool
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
// identity's key, be valid now and verify to one of Roots for every name;
// anything else is refused, so a wrong chain can at worst be ignored, never
// used. Anyone may call the install route, so the chain is the only proof
// that a public CA issued it: a chain from a made-up CA is refused.
func (id *Identity) Install(chainPEM []byte) error {
	if id.Roots == nil {
		return errors.New("tlsid: no CA roots configured")
	}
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
	inter := x509.NewCertPool()
	for _, d := range ders[1:] {
		c, err := x509.ParseCertificate(d)
		if err != nil {
			return fmt.Errorf("tlsid: chain: %w", err)
		}
		inter.AddCert(c)
	}
	for _, n := range id.names {
		if _, err := leaf.Verify(x509.VerifyOptions{Roots: id.Roots, Intermediates: inter, DNSName: n,
			CurrentTime: now, KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth}}); err != nil {
			return fmt.Errorf("tlsid: the chain does not verify to a pinned CA root for %s: %w", n, err)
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

// PublicServerConfig is ServerConfig for the public API listener, which
// also accepts TLS 1.2: desktop apps built on the operating system's TLS
// (Secure Transport on macOS, SChannel on older Windows) cannot speak TLS
// 1.3. TLS 1.2 is limited to the RFC 9325 (BCP 195) recommendations: ECDHE
// key exchange with AEAD ciphers only (no CBC, no RSA key exchange), which
// is also Mozilla's "intermediate" profile for an ECDSA key. Go offers the
// extended master secret (RFC 7627) and every current client takes it, but
// Go cannot require it outside FIPS 140 mode; nothing here relies on it
// (no exported keying material: attestation binds the key, not the
// session), and Go has no renegotiation server side. P-256 joins the
// classical groups because some TLS 1.2 stacks offer no X25519. TLS 1.3
// clients still get X25519MLKEM768 first; a TLS 1.2 connection has no
// post-quantum key exchange (TLS 1.2 cannot carry the hybrid group).
func (id *Identity) PublicServerConfig() *tls.Config {
	c := id.ServerConfig()
	c.MinVersion = tls.VersionTLS12
	// Curves, then P-256 for TLS 1.2 clients without X25519.
	c.CurvePreferences = append(slices.Clone(Curves), tls.CurveP256)
	c.CipherSuites = slices.Clone(tls12Suites)
	return c
}

// tls12Suites are the only TLS 1.2 suites PublicServerConfig accepts (the
// key is ECDSA P-256, so only the ECDHE-ECDSA ones can be chosen). TLS 1.3
// suites are not configurable in Go and are all AEAD.
var tls12Suites = []uint16{
	tls.TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256,
	tls.TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384,
	tls.TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256,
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
