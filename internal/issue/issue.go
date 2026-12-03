// Package issue is the broker's ACME side: accounts made inside the enclave,
// a TLS-ALPN-01 (RFC 8737) responder shared by both brokers through Valkey,
// and a Valkey lock so the two brokers never order the same names at once.
//
// ACME client: lego v5.6.0 (MIT), as in the retired agent_acme.sh.
//
// Valkey is untrusted. Its worst cases are availability: a lost lock means a
// duplicate order (rate limits), a planted key authorization is served only
// when its account thumbprint is one of the attested brokers' (RFC 8555
// §8.1), and the CA's CAA check (RFC 8659 accounturi, RFC 8657) refuses any
// other account in any case.
package issue

import (
	"context"
	"crypto"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/go-acme/lego/v5/acme"
	"github.com/go-acme/lego/v5/challenge/tlsalpn01"
	"github.com/go-acme/lego/v5/lego"
	"github.com/go-acme/lego/v5/registration"
	"github.com/go-jose/go-jose/v4"
	"github.com/redis/go-redis/v9"
)

// User is an ACME account whose key never leaves the enclave.
type User struct {
	Email string
	Key   crypto.Signer
	Reg   *acme.ExtendedAccount
}

func (u *User) GetEmail() string                       { return u.Email }
func (u *User) GetRegistration() *acme.ExtendedAccount { return u.Reg }
func (u *User) GetPrivateKey() crypto.Signer           { return u.Key }

// Thumbprint is the RFC 7638 SHA-256 JWK thumbprint, base64url.
func Thumbprint(pub crypto.PublicKey) (string, error) {
	t, err := (&jose.JSONWebKey{Key: pub}).Thumbprint(crypto.SHA256)
	if err != nil {
		return "", err
	}
	return b64u(t), nil
}

// Account is one registered ACME account and its client.
type Account struct {
	Directory  string       `json:"directory"`
	URL        string       `json:"account_uri"`
	Thumbprint string       `json:"jwk_thumbprint"`
	Client     *lego.Client `json:"-"`
	User       *User        `json:"-"`
}

// EAB is an External Account Binding (RFC 8555 §7.3.4), for Google Trust
// Services.
type EAB struct{ KID, HMAC string }

// NewAccount makes a P-256 account key in memory and registers it. With a
// nil alpn the caller sets its own challenge solver (tests).
func NewAccount(ctx context.Context, directory, email string, eab *EAB, alpn *ALPN, hc *http.Client) (*Account, error) {
	k, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return nil, err
	}
	u := &User{Email: email, Key: k}
	cfg := lego.NewConfig(u)
	cfg.CADirURL = directory
	cfg.UserAgent = "vgain-private-compute-broker"
	if hc != nil {
		cfg.HTTPClient = hc
	}
	cl, err := lego.NewClient(cfg)
	if err != nil {
		return nil, fmt.Errorf("acme %s: %w", directory, err)
	}
	if eab != nil {
		u.Reg, err = cl.Registration.RegisterWithExternalAccountBinding(ctx, registration.RegisterEABOptions{
			TermsOfServiceAgreed: true, Kid: eab.KID, HmacEncoded: eab.HMAC})
	} else {
		u.Reg, err = cl.Registration.Register(ctx, registration.RegisterOptions{TermsOfServiceAgreed: true})
	}
	if err != nil {
		return nil, fmt.Errorf("acme %s: register: %w", directory, err)
	}
	if alpn != nil {
		if err := cl.Challenge.SetTLSALPN01Provider(alpn); err != nil {
			return nil, err
		}
	}
	tp, err := Thumbprint(k.Public())
	if err != nil {
		return nil, err
	}
	return &Account{Directory: directory, URL: u.Reg.Location, Thumbprint: tp, Client: cl, User: u}, nil
}

const alpnPrefix = "vpc:acme:alpn:"

// ALPN keeps TLS-ALPN-01 key authorizations in Valkey so either broker can
// answer the CA, and serves them.
type ALPN struct {
	RDB    *redis.Client
	Domain string // only this name and its subdomains are answered
	TTL    time.Duration

	mu      sync.RWMutex
	allowed []string // account thumbprints whose challenges are answered
}

// Allow sets the account thumbprints (this broker's and the attested peer's).
func (a *ALPN) Allow(tps []string) {
	a.mu.Lock()
	a.allowed = slices.Clone(tps)
	a.mu.Unlock()
}

func (a *ALPN) ok(keyAuth string) bool {
	_, tp, found := strings.Cut(keyAuth, ".")
	if !found {
		return false
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	return slices.Contains(a.allowed, tp)
}

func (a *ALPN) inScope(domain string) bool {
	d := strings.ToLower(strings.TrimSuffix(domain, "."))
	return d == a.Domain || strings.HasSuffix(d, "."+a.Domain)
}

// Present stores the key authorization (lego challenge.Provider).
func (a *ALPN) Present(ctx context.Context, domain, _, keyAuth string) error {
	if !a.inScope(domain) {
		return fmt.Errorf("alpn: %s is not under %s", domain, a.Domain)
	}
	ttl := a.TTL
	if ttl == 0 {
		ttl = 10 * time.Minute
	}
	return a.RDB.Set(ctx, alpnPrefix+strings.ToLower(domain), keyAuth, ttl).Err()
}

var delIfEqual = redis.NewScript(`if redis.call("GET", KEYS[1]) == ARGV[1] then return redis.call("DEL", KEYS[1]) end return 0`)

// CleanUp removes the key authorization if it is still ours.
func (a *ALPN) CleanUp(ctx context.Context, domain, _, keyAuth string) error {
	return delIfEqual.Run(ctx, a.RDB, []string{alpnPrefix + strings.ToLower(domain)}, keyAuth).Err()
}

// TLSConfig answers only acme-tls/1 handshakes for names in scope whose
// stored key authorization belongs to an allowed account.
func (a *ALPN) TLSConfig() *tls.Config {
	return &tls.Config{
		MinVersion: tls.VersionTLS12,
		NextProtos: []string{tlsalpn01.ACMETLS1Protocol},
		GetCertificate: func(h *tls.ClientHelloInfo) (*tls.Certificate, error) {
			if !slices.Contains(h.SupportedProtos, tlsalpn01.ACMETLS1Protocol) {
				return nil, errors.New("alpn: not an acme-tls/1 handshake")
			}
			d := strings.ToLower(h.ServerName)
			if !a.inScope(d) {
				return nil, errors.New("alpn: name not in scope")
			}
			ctx, cancel := context.WithTimeout(h.Context(), 3*time.Second)
			defer cancel()
			ka, err := a.RDB.Get(ctx, alpnPrefix+d).Result()
			if err != nil {
				return nil, errors.New("alpn: no challenge pending")
			}
			if !a.ok(ka) {
				return nil, errors.New("alpn: challenge of an unknown account")
			}
			return tlsalpn01.ChallengeCert(d, ka)
		},
	}
}

// Lock is a Valkey lock (SET NX PX, released by compare-and-delete).
type Lock struct {
	rdb   *redis.Client
	key   string
	token string
}

// TryLock takes key for ttl, or returns nil when another holder has it.
func TryLock(ctx context.Context, rdb *redis.Client, key string, ttl time.Duration) (*Lock, error) {
	b := make([]byte, 16)
	_, _ = rand.Read(b)
	tok := hex.EncodeToString(b)
	ok, err := rdb.SetNX(ctx, key, tok, ttl).Result()
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, nil
	}
	return &Lock{rdb: rdb, key: key, token: tok}, nil
}

// Unlock releases the lock if still held.
func (l *Lock) Unlock(ctx context.Context) {
	_ = delIfEqual.Run(ctx, l.rdb, []string{l.key}, l.token).Err()
}

func b64u(b []byte) string { return base64.RawURLEncoding.EncodeToString(b) }
