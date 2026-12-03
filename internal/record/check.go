package record

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/x509"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"slices"
	"sort"
	"time"

	"github.com/google/go-tdx-guest/verify/trust"
	"github.com/secure-systems-lab/go-securesystemslib/dsse"

	"github.com/vgallant-ai/vgain-private-compute/internal/appraise"
	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee"
)

// BrokerStatement is the broker's genesis statement (vpc-broker-genesis-v1):
// its SHA-256 is the nonce of the broker's own attest-v1 evidence.
type BrokerStatement struct {
	Format   string `json:"format"`
	Broker   string `json:"broker"`
	Release  string `json:"release"`
	Domain   string `json:"domain"`
	Accounts []struct {
		Directory  string `json:"directory"`
		URL        string `json:"account_uri"`
		Thumbprint string `json:"jwk_thumbprint"`
	} `json:"accounts"`
	SigningKey struct {
		Alg        string `json:"alg"`
		Thumbprint string `json:"jwk_thumbprint"`
		SPKISHA256 string `json:"spki_sha256"`
	} `json:"signing_key"`
	TLSSPKISHA256 string    `json:"tls_spki_sha256"`
	Created       time.Time `json:"created"`
}

// Blobs fetches an evidence-store blob by SHA-256 hex.
type Blobs func(sha256hex string) ([]byte, error)

func (b Blobs) get(h string) ([]byte, error) {
	if len(h) != 64 {
		return nil, fmt.Errorf("blob name %q is not a SHA-256", h)
	}
	v, err := b(h)
	if err != nil {
		return nil, fmt.Errorf("blob %s: %w", h, err)
	}
	if SHA256Hex(v) != h {
		return nil, fmt.Errorf("blob %s: content has another SHA-256", h)
	}
	return v, nil
}

// Referenced lists every blob a report names.
func Referenced(r *appraise.Report) []string {
	out := []string{r.AttestationSHA256, r.Trustee.TokenSHA256}
	for _, p := range r.Trustee.Policies {
		out = append(out, p)
	}
	if r.GPU != nil {
		out = append(out, r.GPU.AnswerSHA256)
	}
	if r.Trustee.Enclave != nil {
		out = append(out, r.Trustee.Enclave.AttestationSHA256)
	}
	sort.Strings(out)
	return slices.Compact(out)
}

// Open decodes an envelope's statement without checking its signature.
func Open(env *dsse.Envelope) (*Statement, error) {
	if env.PayloadType != PayloadType || len(env.Signatures) != 1 {
		return nil, errors.New("record: not a single-signature in-toto envelope")
	}
	p, err := decodeB64(env.Payload)
	if err != nil {
		return nil, err
	}
	var st Statement
	if err := json.Unmarshal(p, &st); err != nil {
		return nil, err
	}
	if st.Type != StatementType {
		return nil, errors.New("record: not an in-toto Statement v1")
	}
	return &st, nil
}

func subject(st *Statement, name string) string {
	for _, s := range st.Subject {
		if s.Name == name {
			return s.Digest["sha256"]
		}
	}
	return ""
}

// CheckedGenesis is a genesis record that passed CheckGenesis.
type CheckedGenesis struct {
	Pred         Genesis
	Broker       BrokerStatement
	Key          *ecdsa.PublicKey
	KeyPEM       []byte
	Measurements trustee.Accepted
	Trustee      *trustee.Accepted // the Trustee enclave's measurements; nil in records from before it had one
}

// CheckGenesis verifies a genesis record: the key it carries verifies the
// envelope; the broker statement it carries names that key; the quote in its
// attestation blob passes go-tdx-guest (Intel PCS collateral, judged at at;
// zero: now), is not a debug TD, and binds the statement's SHA-256 under the
// statement's TLS key; and every blob it names is present.
func CheckGenesis(ctx context.Context, env *dsse.Envelope, blobs Blobs, getter trust.HTTPSGetter, at time.Time) (*CheckedGenesis, error) {
	st, err := Open(env)
	if err != nil {
		return nil, err
	}
	if st.PredicateType != GenesisType {
		return nil, errors.New("not a genesis record")
	}
	var g CheckedGenesis
	if err := json.Unmarshal(st.Predicate, &g.Pred); err != nil || g.Pred.Appraisal == nil {
		return nil, errors.New("genesis predicate does not parse")
	}
	pk, err := x509.ParsePKIXPublicKey(g.Pred.SigningKeySPKI)
	if err != nil {
		return nil, fmt.Errorf("signing key: %w", err)
	}
	var ok bool
	if g.Key, ok = pk.(*ecdsa.PublicKey); !ok || g.Key.Curve != elliptic.P256() {
		return nil, errors.New("signing key is not ECDSA P-256")
	}
	if _, err := Verify(ctx, env, g.Key); err != nil {
		return nil, err
	}
	g.KeyPEM = pem.EncodeToMemory(&pem.Block{Type: "PUBLIC KEY", Bytes: g.Pred.SigningKeySPKI})
	ks := SHA256Hex(g.Pred.SigningKeySPKI)
	ss := SHA256Hex(g.Pred.Statement)
	if g.Pred.StatementSHA256 != ss || subject(st, "vpc-broker/"+g.Pred.Broker+"/genesis-statement") != ss ||
		subject(st, "vpc-broker/"+g.Pred.Broker+"/signing-key") != ks {
		return nil, errors.New("genesis subjects do not match its statement and key")
	}
	if err := json.Unmarshal(g.Pred.Statement, &g.Broker); err != nil || g.Broker.Format != "vpc-broker-genesis-v1" {
		return nil, errors.New("not a broker genesis statement")
	}
	kid, err := KeyID(g.Key)
	if err != nil {
		return nil, err
	}
	if g.Broker.SigningKey.SPKISHA256 != ks || g.Broker.SigningKey.Thumbprint != kid ||
		g.Broker.Broker != g.Pred.Broker || g.Broker.Release != g.Pred.Release {
		return nil, errors.New("the broker statement names another signing key, broker or release")
	}
	tls, err := hex32(g.Broker.TLSSPKISHA256)
	if err != nil {
		return nil, err
	}
	nonce, _ := hex.DecodeString(ss)
	if g.Measurements, err = checkQuote(blobs, g.Pred.Appraisal, tls, nonce, getter, at); err != nil {
		return nil, err
	}
	if g.Trustee, err = checkTrusteeEnclave(blobs, g.Pred.Appraisal, getter, at); err != nil {
		return nil, err
	}
	return &g, nil
}

// CheckedIssuance is an issuance record that passed CheckIssuance.
type CheckedIssuance struct {
	Pred         Issuance
	Leaf         *x509.Certificate
	SPKISHA256   string
	Measurements trustee.Accepted
	Trustee      *trustee.Accepted // as CheckedGenesis.Trustee
}

// CheckIssuance verifies an issuance record against its broker's checked
// genesis: the genesis key verifies it; its certificate chain blob's leaf is
// the certificate it names (SHA-256, serial, SPKI, names); the slot's quote
// passes go-tdx-guest, binds the record's nonce under the leaf's key, and its
// measurements are the ones appraised and an accepted release; the GPU
// evidence is the one NRAS answered for; and every blob it names is present.
func CheckIssuance(ctx context.Context, env *dsse.Envelope, g *CheckedGenesis, blobs Blobs, getter trust.HTTPSGetter, at time.Time) (*CheckedIssuance, error) {
	st, err := Open(env)
	if err != nil {
		return nil, err
	}
	if st.PredicateType != IssuanceType {
		return nil, errors.New("not an issuance record")
	}
	if _, err := Verify(ctx, env, g.Key); err != nil {
		return nil, err
	}
	var c CheckedIssuance
	if err := json.Unmarshal(st.Predicate, &c.Pred); err != nil || c.Pred.Appraisal == nil {
		return nil, errors.New("issuance predicate does not parse")
	}
	p := &c.Pred
	if p.Genesis != SHA256Hex(g.Pred.Statement) || p.Broker != g.Pred.Broker {
		return nil, errors.New("issuance record names another broker genesis")
	}
	chain, err := blobs.get(p.ChainSHA256)
	if err != nil {
		return nil, err
	}
	blk, _ := pem.Decode(chain)
	if blk == nil {
		return nil, errors.New("chain blob is not PEM")
	}
	if c.Leaf, err = x509.ParseCertificate(blk.Bytes); err != nil {
		return nil, err
	}
	c.SPKISHA256 = SHA256Hex(c.Leaf.RawSubjectPublicKeyInfo)
	names := slices.Clone(c.Leaf.DNSNames)
	pn := slices.Clone(p.Names)
	sort.Strings(names)
	sort.Strings(pn)
	if SHA256Hex(c.Leaf.Raw) != p.LeafSHA256 || c.Leaf.SerialNumber.Text(16) != p.Serial || !slices.Equal(names, pn) {
		return nil, errors.New("the chain's leaf is not the certificate the record names")
	}
	if c.SPKISHA256 != p.Appraisal.SPKISHA256 || subject(st, "vpc-slot/"+p.Slot+"/tls-key") != c.SPKISHA256 ||
		subject(st, "vpc-slot/"+p.Slot+"/certificate") != p.LeafSHA256 {
		return nil, errors.New("issuance subjects do not match the certificate")
	}
	spki, _ := hex32(c.SPKISHA256)
	nonce, err := hex.DecodeString(p.Appraisal.Nonce)
	if err != nil || len(nonce) != 32 {
		return nil, errors.New("issuance nonce")
	}
	if c.Measurements, err = checkQuote(blobs, p.Appraisal, spki, nonce, getter, at); err != nil {
		return nil, err
	}
	if !slices.Contains(p.Accepted, c.Measurements) {
		return nil, errors.New("the slot's measurements are not among the accepted releases the record names")
	}
	if c.Trustee, err = checkTrusteeEnclave(blobs, p.Appraisal, getter, at); err != nil {
		return nil, err
	}
	if p.Appraisal.GPU == nil || p.Appraisal.GPUEvidenceSHA256 == "" {
		return nil, errors.New("issuance record has no GPU appraisal")
	}
	att, _ := blobs.get(p.Appraisal.AttestationSHA256)
	if gpuEvidenceSHA256(att) != p.Appraisal.GPUEvidenceSHA256 {
		return nil, errors.New("the GPU evidence is not the one NRAS appraised")
	}
	return &c, nil
}

// checkQuote fetches every blob the report names, then checks the quote in
// its attestation blob.
func checkQuote(blobs Blobs, r *appraise.Report, spki [32]byte, nonce []byte, getter trust.HTTPSGetter, at time.Time) (trustee.Accepted, error) {
	for _, h := range Referenced(r) {
		if _, err := blobs.get(h); err != nil {
			return trustee.Accepted{}, err
		}
	}
	att, _ := blobs.get(r.AttestationSHA256)
	q, err := appraise.BoundQuote(att, spki, nonce)
	if err != nil {
		return trustee.Accepted{}, err
	}
	if SHA256Hex(q) != r.QuoteSHA256 {
		return trustee.Accepted{}, errors.New("the quote is not the one appraised")
	}
	if err := appraise.VerifyQuoteAt(q, getter, at); err != nil {
		return trustee.Accepted{}, fmt.Errorf("quote: %w", err)
	}
	m, err := evidence.QuoteMeasurements(q)
	if err != nil {
		return trustee.Accepted{}, err
	}
	got := trustee.FromMeasurements(m)
	if got != r.Measurements {
		return trustee.Accepted{}, errors.New("the quote's measurements are not the ones appraised")
	}
	return got, nil
}

// checkTrusteeEnclave checks the Trustee enclave's attestation a report
// carries: its quote binds the TLS key and nonce the report names, passes
// go-tdx-guest (not a debug TD), and has the measurements the report names.
// Which Trustee releases are acceptable is the broker manifest's to say
// (accepted_trustee); the auditor compares.
func checkTrusteeEnclave(blobs Blobs, r *appraise.Report, getter trust.HTTPSGetter, at time.Time) (*trustee.Accepted, error) {
	e := r.Trustee.Enclave
	if e == nil {
		return nil, nil
	}
	spki, err := hex32(e.SPKISHA256)
	if err != nil {
		return nil, err
	}
	nonce, err := hex.DecodeString(e.Nonce)
	if err != nil || len(nonce) != 32 {
		return nil, errors.New("Trustee enclave nonce")
	}
	att, err := blobs.get(e.AttestationSHA256)
	if err != nil {
		return nil, err
	}
	q, err := appraise.BoundQuote(att, spki, nonce)
	if err != nil {
		return nil, fmt.Errorf("Trustee enclave: %w", err)
	}
	if SHA256Hex(q) != e.QuoteSHA256 {
		return nil, errors.New("the Trustee enclave's quote is not the one appraised")
	}
	if err := appraise.VerifyQuoteAt(q, getter, at); err != nil {
		return nil, fmt.Errorf("Trustee enclave quote: %w", err)
	}
	m, err := evidence.QuoteMeasurements(q)
	if err != nil {
		return nil, err
	}
	got := trustee.FromMeasurements(m)
	if got != e.Measurements {
		return nil, errors.New("the Trustee enclave's quote has other measurements than the record names")
	}
	return &got, nil
}

func gpuEvidenceSHA256(att []byte) string {
	var r struct {
		Evidence map[string]json.RawMessage `json:"evidence"`
	}
	if json.Unmarshal(att, &r) != nil {
		return ""
	}
	var cmw []string
	if json.Unmarshal(r.Evidence["gpu"], &cmw) != nil || len(cmw) != 2 {
		return ""
	}
	b, err := base64.RawURLEncoding.DecodeString(cmw[1])
	if err != nil {
		return ""
	}
	return SHA256Hex(b)
}

func hex32(s string) ([32]byte, error) {
	var out [32]byte
	b, err := hex.DecodeString(s)
	if err != nil || len(b) != 32 {
		return out, fmt.Errorf("%q is not a SHA-256", s)
	}
	copy(out[:], b)
	return out, nil
}
