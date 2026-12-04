// Package keylist is the signed list of customer keys an enclave accepts.
//
// Keys are made on the customer's side, in this format: "sk-ci-" + base64url
// of 32 random bytes. Only SHA-256 of the key ever leaves the customer. The
// console signs a list of those hashes with an Ed25519 key (RFC 8032). The
// public half reaches the terminator through its container spec, which the
// genpolicy agent policy pins and initdata measures into MRCONFIGID, so
// customers see the signer in the self-check.
//
// Wire form (JSON):
//
//	{"payload": "<base64 of the body bytes>", "sig": "<base64 Ed25519 signature over those bytes>"}
//
// Body (JSON):
//
//	{"format": "vpc-keylist-v1", "version": 1764720000123,
//	 "issued_at": "2026-12-03T10:00:00Z", "expires_at": "2026-12-03T11:00:00Z",
//	 "keys": [{"sha256": "<64 hex>", "sub": "<subscription id>", "plan": "<plan>", "paid": true,
//	           "not_after": "<optional RFC 3339: end of a rolled key's grace>"}]}
//
// Rollback rule (the TUF / Uptane metadata rule): an enclave never accepts a
// list with a lower version than the one it holds, nor one past its expiry,
// so a revoked key cannot come back through an old list. A restarted enclave
// holds no version, so it also refuses any list issued before a floor it is
// given at start (its start time less a small clock allowance): an old list
// kept from before a revocation cannot be replayed into it.
package keylist

import (
	"bytes"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"
)

const (
	Format    = "vpc-keylist-v1"
	KeyPrefix = "sk-ci-"
)

type Entry struct {
	SHA256   string     `json:"sha256"`
	Sub      string     `json:"sub"`
	Plan     string     `json:"plan"`
	Paid     bool       `json:"paid"`
	NotAfter *time.Time `json:"not_after,omitempty"`
}

type Body struct {
	Format    string    `json:"format"`
	Version   int64     `json:"version"`
	IssuedAt  time.Time `json:"issued_at"`
	ExpiresAt time.Time `json:"expires_at"`
	Keys      []Entry   `json:"keys"`
}

// Signed is the wire envelope. []byte fields are base64 in JSON.
type Signed struct {
	Payload []byte `json:"payload"`
	Sig     []byte `json:"sig"`
}

var (
	ErrFormat    = errors.New("keylist: not a valid key list")
	ErrSignature = errors.New("keylist: signature does not verify with the pinned signer key")
	ErrExpired   = errors.New("keylist: the list has expired")
	ErrRollback  = errors.New("keylist: the list is older than the one held")
)

// HashKey is the lookup hash of a customer key: lowercase hex SHA-256 of the
// key string.
func HashKey(key string) string {
	h := sha256.Sum256([]byte(key))
	return hex.EncodeToString(h[:])
}

// Sign makes a signed list (console side and tests).
func Sign(priv ed25519.PrivateKey, b Body) ([]byte, error) {
	b.Format = Format
	if b.Keys == nil {
		b.Keys = []Entry{}
	}
	p, err := json.Marshal(b)
	if err != nil {
		return nil, err
	}
	return json.Marshal(Signed{Payload: p, Sig: ed25519.Sign(priv, p)})
}

// Verify checks the signature and the body's shape. It does not check expiry
// or version (Store.Install does).
func Verify(pub ed25519.PublicKey, raw []byte) (*Body, [32]byte, error) {
	var s Signed
	if err := json.Unmarshal(raw, &s); err != nil || len(s.Payload) == 0 {
		return nil, [32]byte{}, ErrFormat
	}
	if len(pub) != ed25519.PublicKeySize || len(s.Sig) != ed25519.SignatureSize || !ed25519.Verify(pub, s.Payload, s.Sig) {
		return nil, [32]byte{}, ErrSignature
	}
	var b Body
	dec := json.NewDecoder(bytes.NewReader(s.Payload))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&b); err != nil || b.Format != Format || b.Version <= 0 || b.ExpiresAt.IsZero() {
		return nil, [32]byte{}, ErrFormat
	}
	for _, e := range b.Keys {
		if len(e.SHA256) != 64 || strings.ToLower(e.SHA256) != e.SHA256 || e.Sub == "" {
			return nil, [32]byte{}, ErrFormat
		}
		if _, err := hex.DecodeString(e.SHA256); err != nil {
			return nil, [32]byte{}, ErrFormat
		}
	}
	return &b, sha256.Sum256(s.Payload), nil
}

// Status is the outcome of a key lookup.
type Status int

const (
	OK          Status = iota
	NoList             // no list received yet
	ListExpired        // the held list is past its expiry (the console stopped re-signing)
	Unknown            // not in the list (never registered, or revoked)
	KeyExpired         // a rolled key past its grace
	Unpaid             // the subscription is not paid up
)

type Store struct {
	pub       ed25519.PublicKey
	now       func() time.Time
	notBefore time.Time // lists issued earlier are refused

	mu     sync.RWMutex
	body   *Body
	digest [32]byte
	idx    map[string]Entry
}

// NewStore makes an empty store. Lists issued before notBefore are refused
// (zero: no floor).
func NewStore(pub ed25519.PublicKey, notBefore time.Time) *Store {
	return &Store{pub: pub, now: time.Now, notBefore: notBefore}
}

// Install verifies a signed list and makes it current. It returns
// installed=false with a nil error when the same list is already held.
func (s *Store) Install(raw []byte) (installed bool, err error) {
	b, d, err := Verify(s.pub, raw)
	if err != nil {
		return false, err
	}
	if !s.now().Before(b.ExpiresAt) {
		return false, ErrExpired
	}
	if b.IssuedAt.Before(s.notBefore) {
		return false, fmt.Errorf("%w (issued %s, before this enclave started)", ErrRollback, b.IssuedAt.UTC().Format(time.RFC3339))
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.body != nil {
		switch {
		case b.Version < s.body.Version:
			return false, fmt.Errorf("%w (version %d < %d)", ErrRollback, b.Version, s.body.Version)
		case b.Version == s.body.Version && d != s.digest:
			return false, fmt.Errorf("%w (version %d reused with different content)", ErrRollback, b.Version)
		case b.Version == s.body.Version:
			return false, nil
		}
	}
	idx := make(map[string]Entry, len(b.Keys))
	for _, e := range b.Keys {
		idx[e.SHA256] = e
	}
	s.body, s.digest, s.idx = b, d, idx
	return true, nil
}

// Lookup finds a presented key.
func (s *Store) Lookup(key string) (Entry, Status) {
	now := s.now()
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.body == nil {
		return Entry{}, NoList
	}
	if !now.Before(s.body.ExpiresAt) {
		return Entry{}, ListExpired
	}
	e, ok := s.idx[HashKey(key)]
	if !ok {
		return Entry{}, Unknown
	}
	if e.NotAfter != nil && !now.Before(*e.NotAfter) {
		return e, KeyExpired
	}
	if !e.Paid {
		return e, Unpaid
	}
	return e, OK
}

// Info describes the held list (no key material).
type Info struct {
	Version   int64     `json:"version"`
	ExpiresAt time.Time `json:"expires_at"`
	Keys      int       `json:"keys"`
}

func (s *Store) Info() (Info, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.body == nil {
		return Info{}, false
	}
	return Info{Version: s.body.Version, ExpiresAt: s.body.ExpiresAt, Keys: len(s.body.Keys)}, true
}
