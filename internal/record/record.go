// Package record makes and checks the attestation log's records:
// in-toto Statement v1 payloads in DSSE envelopes, signed by the broker's
// enclave-held ES256 key. The same signature, over DSSE's pre-authentication
// encoding (PAE), is what a Rekor hashedrekord entry carries: the artifact is
// PAE(payloadType, payload), its digest SHA-256, the key the broker's genesis
// statement names.
//
// DSSE: github.com/secure-systems-lab/go-securesystemslib/dsse (MIT).
package record

import (
	"context"
	"crypto"
	"crypto/ecdsa"
	"crypto/rand"
	"crypto/sha256"
	"crypto/x509"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/go-jose/go-jose/v4"
	"github.com/secure-systems-lab/go-securesystemslib/dsse"

	"github.com/vgallant-ai/vgain-private-compute/internal/appraise"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee"
)

const (
	StatementType = "https://in-toto.io/Statement/v1"
	PayloadType   = "application/vnd.in-toto+json"

	GenesisType  = "https://vgallant.ai/vgain-private-compute/broker-genesis/v1"
	IssuanceType = "https://vgallant.ai/vgain-private-compute/issuance/v1"

	// Valkey keys the brokers push to and the host publisher reads.
	RecordsKey = "vpc:records" // hash: SHA-256 of the envelope JSON → envelope JSON
	BlobKey    = "vpc:blob:"   // + SHA-256 hex → exact bytes
)

// Genesis is the signed genesis record's predicate.
type Genesis struct {
	Broker          string           `json:"broker"`
	Release         string           `json:"release"`
	Statement       []byte           `json:"statement"`        // exact bytes (base64); their SHA-256 is the evidence nonce
	StatementSHA256 string           `json:"statement_sha256"` // also a blob
	SigningKeySPKI  []byte           `json:"signing_key_spki"` // DER (base64): verifies this envelope
	Appraisal       *appraise.Report `json:"appraisal"`        // the enclave's own evidence, both verifiers
}

// Issuance is the signed issuance record's predicate.
type Issuance struct {
	Broker      string             `json:"broker"`
	Release     string             `json:"release"`
	Genesis     string             `json:"genesis_statement_sha256"`
	Slot        string             `json:"slot"`
	Names       []string           `json:"names"`
	Directory   string             `json:"directory"`
	Account     string             `json:"account_uri"`
	Issuer      string             `json:"issuer"`
	Serial      string             `json:"serial"` // hex, as in CT
	NotBefore   time.Time          `json:"not_before"`
	NotAfter    time.Time          `json:"not_after"`
	LeafSHA256  string             `json:"leaf_sha256"`
	ChainSHA256 string             `json:"chain_sha256"` // blob: the PEM chain installed
	Reason      string             `json:"reason"`
	Replaces    string             `json:"replaces,omitempty"` // ARI certificate ID
	Accepted    []trustee.Accepted `json:"accepted"`           // the releases this broker certifies
	Appraisal   *appraise.Report   `json:"appraisal"`
	Time        time.Time          `json:"time"`
}

// Subject is an in-toto ResourceDescriptor with a SHA-256 digest.
type Subject struct {
	Name   string            `json:"name"`
	Digest map[string]string `json:"digest"`
}

// Statement is an in-toto Statement v1.
type Statement struct {
	Type          string          `json:"_type"`
	Subject       []Subject       `json:"subject"`
	PredicateType string          `json:"predicateType"`
	Predicate     json.RawMessage `json:"predicate"`
}

// New makes a statement about one or more SHA-256 subjects.
func New(predicateType string, predicate any, subjects ...Subject) (*Statement, error) {
	if len(subjects) == 0 {
		return nil, errors.New("record: a statement needs a subject")
	}
	p, err := json.Marshal(predicate)
	if err != nil {
		return nil, err
	}
	return &Statement{Type: StatementType, Subject: subjects, PredicateType: predicateType, Predicate: p}, nil
}

// SHA256Subject names a digest given in hex.
func SHA256Subject(name, hexDigest string) Subject {
	return Subject{Name: name, Digest: map[string]string{"sha256": hexDigest}}
}

type ecdsaKey struct {
	priv *ecdsa.PrivateKey
	pub  *ecdsa.PublicKey
	id   string
}

func (k *ecdsaKey) Sign(_ context.Context, data []byte) ([]byte, error) {
	h := sha256.Sum256(data)
	return ecdsa.SignASN1(rand.Reader, k.priv, h[:])
}

func (k *ecdsaKey) Verify(_ context.Context, data, sig []byte) error {
	h := sha256.Sum256(data)
	if !ecdsa.VerifyASN1(k.pub, h[:], sig) {
		return errors.New("record: signature does not verify")
	}
	return nil
}

func (k *ecdsaKey) KeyID() (string, error)   { return k.id, nil }
func (k *ecdsaKey) Public() crypto.PublicKey { return k.pub }

// KeyID is the DSSE keyid of a record key: its RFC 7638 SHA-256 JWK
// thumbprint, base64url, as the broker's genesis statement names it.
func KeyID(pub *ecdsa.PublicKey) (string, error) {
	t, err := (&jose.JSONWebKey{Key: pub}).Thumbprint(crypto.SHA256)
	if err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(t), nil
}

// Sign wraps st in a DSSE envelope signed by key (ECDSA P-256, SHA-256,
// ASN.1 signature), keyid = KeyID.
func Sign(ctx context.Context, key *ecdsa.PrivateKey, st *Statement) (*dsse.Envelope, error) {
	if st.Type != StatementType {
		return nil, errors.New("record: not an in-toto Statement v1")
	}
	keyID, err := KeyID(&key.PublicKey)
	if err != nil {
		return nil, err
	}
	body, err := json.Marshal(st)
	if err != nil {
		return nil, err
	}
	s, err := dsse.NewEnvelopeSigner(&ecdsaKey{priv: key, pub: &key.PublicKey, id: keyID})
	if err != nil {
		return nil, err
	}
	return s.SignPayload(ctx, PayloadType, body)
}

// Verify checks env's one signature (keyid and signature) against pub and
// returns its statement.
func Verify(ctx context.Context, env *dsse.Envelope, pub *ecdsa.PublicKey) (*Statement, error) {
	if env.PayloadType != PayloadType || len(env.Signatures) != 1 {
		return nil, errors.New("record: not a single-signature in-toto envelope")
	}
	id, err := KeyID(pub)
	if err != nil {
		return nil, err
	}
	if env.Signatures[0].KeyID != id {
		return nil, errors.New("record: signed under another keyid")
	}
	v, err := dsse.NewEnvelopeVerifier(&ecdsaKey{pub: pub, id: id})
	if err != nil {
		return nil, err
	}
	_, body, err := v.VerifyAndDecode(ctx, env)
	if err != nil {
		return nil, fmt.Errorf("record: %w", err)
	}
	var st Statement
	if err := json.Unmarshal(body, &st); err != nil || st.Type != StatementType {
		return nil, errors.New("record: payload is not an in-toto Statement v1")
	}
	return &st, nil
}

// Rekor is what a hashedrekord entry for env holds: the SHA-256 of
// PAE(payloadType, payload), the signature, and the key as PKIX DER.
type Rekor struct {
	Digest    [32]byte
	Signature []byte
	PublicKey []byte
}

// ForRekor derives the hashedrekord fields from an envelope.
func ForRekor(env *dsse.Envelope, pub *ecdsa.PublicKey) (*Rekor, error) {
	payload, err := env.DecodeB64Payload()
	if err != nil {
		return nil, err
	}
	if len(env.Signatures) != 1 {
		return nil, errors.New("record: want one signature")
	}
	sig, err := decodeB64(env.Signatures[0].Sig)
	if err != nil {
		return nil, err
	}
	der, err := x509.MarshalPKIXPublicKey(pub)
	if err != nil {
		return nil, err
	}
	return &Rekor{Digest: sha256.Sum256(dsse.PAE(env.PayloadType, payload)), Signature: sig, PublicKey: der}, nil
}

// SHA256Hex is the hex SHA-256 of b.
func SHA256Hex(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}
