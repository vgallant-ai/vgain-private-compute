package air

import (
	"crypto/ed25519"
	"crypto/mldsa"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"fmt"
	"sync/atomic"
	"time"
)

// KeyLabel names the binding of a receipt key into an attest-v1 quote.
//
// The enclave makes its receipt key at start and asks for one attest-v1
// quote whose nonce is
//
//	SHA-256("air-key-v1" || 0x00 || Ed25519 public key)
//
// so the quote's REPORTDATA binds both the TLS key (attest-v1) and the
// receipt key. Anyone can recompute it with sha256sum. attestation_doc_hash
// in every receipt is the SHA-256 of that quote's bytes.
const KeyLabel = "air-key-v1"

// KeyNonce is the attest-v1 nonce that binds a receipt key.
func KeyNonce(pub ed25519.PublicKey) [32]byte {
	in := make([]byte, 0, len(KeyLabel)+1+len(pub))
	in = append(in, KeyLabel...)
	in = append(in, 0)
	in = append(in, pub...)
	return sha256.Sum256(in)
}

// Issuer signs receipts in the enclave. Everything but the per-answer
// fields is fixed when it is made.
type Issuer struct {
	key  ed25519.PrivateKey
	pq   *mldsa.PrivateKey // nil: no post-quantum countersignature
	base Claims
	seq  atomic.Uint64
}

// NewIssuer takes the per-enclave claims (issuer, model, attestation
// document hash, measurements, policy version, security mode).
func NewIssuer(key ed25519.PrivateKey, base Claims) (*Issuer, error) {
	base.RequestHash, base.ResponseHash = [32]byte{1}, [32]byte{1}
	base.IssuedAt = 1
	if err := base.validate(); err != nil {
		return nil, err
	}
	return &Issuer{key: key, base: base}, nil
}

// Public is the receipt key.
func (i *Issuer) Public() ed25519.PublicKey { return i.key.Public().(ed25519.PublicKey) }

// SetPQ adds the ML-DSA-65 key that countersigns every receipt. Call it
// before the issuer is shared.
func (i *Issuer) SetPQ(key *mldsa.PrivateKey) { i.pq = key }

// PublicPQ is the post-quantum receipt key, or nil.
func (i *Issuer) PublicPQ() *mldsa.PublicKey {
	if i.pq == nil {
		return nil
	}
	return i.pq.PublicKey()
}

// Countersign returns the ML-DSA-65 countersignature of a receipt this
// issuer made, or nil when it has no post-quantum key.
func (i *Issuer) Countersign(receipt []byte) ([]byte, error) {
	if i.pq == nil {
		return nil, nil
	}
	return Countersign(i.pq, receipt)
}

// Answer is what one finished answer contributes to its receipt.
type Answer struct {
	RequestHash  [32]byte
	ResponseHash [32]byte
	Nonce        []byte // the caller's AIR-Nonce, if any
	Started      time.Time
}

// Issue signs a receipt for one answer and returns it with its ID (the cti
// as a UUID string).
func (i *Issuer) Issue(a Answer) (receipt []byte, id string, err error) {
	c := i.base
	now := time.Now()
	c.IssuedAt = uint64(now.Unix())
	if _, err := rand.Read(c.CTI[:]); err != nil {
		return nil, "", err
	}
	c.CTI[6] = c.CTI[6]&0x0f | 0x40 // UUID version 4
	c.CTI[8] = c.CTI[8]&0x3f | 0x80 // RFC 9562 variant
	c.Nonce = a.Nonce
	c.RequestHash, c.ResponseHash = a.RequestHash, a.ResponseHash
	c.Sequence = i.seq.Add(1)
	if !a.Started.IsZero() {
		c.ExecutionTimeMs = uint64(max(0, now.Sub(a.Started).Milliseconds()))
	}
	r, err := Sign(i.key, &c)
	if err != nil {
		return nil, "", err
	}
	return r, UUID(c.CTI), nil
}

// UUID formats a cti for people.
func UUID(b [16]byte) string {
	return fmt.Sprintf("%x-%x-%x-%x-%x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

// Encode is the transport form of a receipt in headers and SSE comments:
// base64url without padding.
func Encode(r []byte) string { return base64.RawURLEncoding.EncodeToString(r) }

// Decode reverses Encode (and also takes padded or standard base64).
func Decode(s string) ([]byte, error) {
	for _, e := range []*base64.Encoding{base64.RawURLEncoding, base64.URLEncoding, base64.StdEncoding, base64.RawStdEncoding} {
		if b, err := e.DecodeString(s); err == nil {
			return b, nil
		}
	}
	return nil, fmt.Errorf("air: the receipt is not base64")
}
