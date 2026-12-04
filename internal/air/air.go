// Package air issues and verifies Attested Inference Receipts, profile AIR v1
// (draft-tsyrulnikov-rats-attested-inference-receipt-02; wire schema and
// test vectors from github.com/cyntrisec/air-v1, CC BY 4.0).
//
// A receipt is a COSE_Sign1 (RFC 9052, CBOR tag 18) over a CWT claims map
// (RFC 8392) using EAT claims (RFC 9711) and the AIR private claims. It
// binds, under an Ed25519 key that never leaves the enclave, the model that
// answered (model_hash), the request and answer bytes (request_hash,
// response_hash), and the enclave's measurements and attestation (the TDX
// quote by its SHA-256).
//
// AIR v1 is an individual Internet-Draft, not an IETF standard. Its only
// algorithm is Ed25519, which is not post-quantum, so the enclave also
// countersigns every receipt with ML-DSA-65 (see pq.go). A receipt speaks for the
// CPU enclave (TDX); GPU evidence lives in the attest-v1 document that the
// receipt key's quote belongs to, not in the receipt.
package air

import (
	"bytes"
	"crypto/ed25519"
	"fmt"
	"time"
	"unicode/utf8"

	"filippo.io/edwards25519"
	"github.com/fxamacker/cbor/v2"
)

const (
	// Profile is the eat_profile value of AIR v1.
	Profile = "https://spec.cyntrisec.com/air/v1"
	// MediaType is the HTTP media type of a receipt (RFC 9782).
	MediaType = "application/eat+cwt"
	// MaxSize is the largest receipt a verifier accepts.
	MaxSize = 65536

	PlatformTDX   = "tdx-mrtd-rtmr"
	PlatformNitro = "nitro-pcr"

	ModeProduction = "production"
	ModeEvaluation = "evaluation"
)

// protected is the only protected header AIR v1 allows: {1: -8, 3: 61}
// (alg EdDSA, content type application/cwt), deterministically encoded.
var protected = []byte{0xa2, 0x01, 0x27, 0x03, 0x18, 0x3d}

// Claim keys.
const (
	kIss          = 1
	kIat          = 6
	kCti          = 7
	kNonce        = 10
	kProfile      = 265
	kModelID      = -65537
	kModelVersion = -65538
	kModelHash    = -65539
	kRequestHash  = -65540
	kResponseHash = -65541
	kAttDocHash   = -65542
	kMeasurements = -65543
	kPolicy       = -65544
	kSequence     = -65545
	kExecMs       = -65546
	kMemPeakMb    = -65547
	kMode         = -65548
	kHashScheme   = -65549
)

// Claims are the contents of one receipt.
type Claims struct {
	Issuer             string
	IssuedAt           uint64 // Unix seconds
	CTI                [16]byte
	Nonce              []byte // eat_nonce, optional: nil or 8..64 bytes
	ModelID            string
	ModelVersion       string
	ModelHash          [32]byte
	RequestHash        [32]byte
	ResponseHash       [32]byte
	AttestationDocHash [32]byte
	Measurements       Measurements
	PolicyVersion      string
	Sequence           uint64
	ExecutionTimeMs    uint64
	MemoryPeakMb       uint64
	SecurityMode       string
	ModelHashScheme    string // optional: "" or a defined scheme
}

// Measurements is the enclave_measurements map. For TDX, PCR[0] is MRTD and
// PCR[1..4] are RTMR0..RTMR3. A nil entry is absent.
type Measurements struct {
	Type string
	PCR  [5][]byte
	PCR8 []byte // Nitro only
}

// TDX builds the measurements of a TD from its quote fields.
func TDX(mrtd []byte, rtmr [4][]byte) Measurements {
	m := Measurements{Type: PlatformTDX, PCR: [5][]byte{clone(mrtd)}}
	for i, r := range rtmr {
		m.PCR[i+1] = clone(r)
	}
	return m
}

func clone(b []byte) []byte { return append([]byte(nil), b...) }

var (
	encMode cbor.EncMode
	decMode cbor.DecMode
)

func init() {
	var err error
	// RFC 8949 §4.2.1 core deterministic encoding: preferred (shortest)
	// argument encoding, definite lengths, map keys in bytewise lexicographic
	// order of their encodings.
	encMode, err = cbor.EncOptions{Sort: cbor.SortCoreDeterministic, IndefLength: cbor.IndefLengthForbidden}.EncMode()
	if err != nil {
		panic(err)
	}
	decMode, err = cbor.DecOptions{
		DupMapKey:       cbor.DupMapKeyEnforcedAPF,
		IndefLength:     cbor.IndefLengthForbidden,
		UTF8:            cbor.UTF8RejectInvalid,
		MaxNestedLevels: 8,
	}.DecMode()
	if err != nil {
		panic(err)
	}
}

// Payload is the deterministic CBOR encoding of the claims.
func (c *Claims) Payload() ([]byte, error) {
	meas := map[string]any{"measurement_type": c.Measurements.Type}
	for i, r := range c.Measurements.PCR {
		if r != nil {
			meas[fmt.Sprintf("pcr%d", i)] = r
		}
	}
	if c.Measurements.PCR8 != nil {
		meas["pcr8"] = c.Measurements.PCR8
	}
	m := map[int]any{
		kIss: c.Issuer, kIat: c.IssuedAt, kCti: c.CTI[:], kProfile: Profile,
		kModelID: c.ModelID, kModelVersion: c.ModelVersion, kModelHash: c.ModelHash[:],
		kRequestHash: c.RequestHash[:], kResponseHash: c.ResponseHash[:], kAttDocHash: c.AttestationDocHash[:],
		kMeasurements: meas, kPolicy: c.PolicyVersion, kSequence: c.Sequence,
		kExecMs: c.ExecutionTimeMs, kMemPeakMb: c.MemoryPeakMb, kMode: c.SecurityMode,
	}
	if c.Nonce != nil {
		m[kNonce] = c.Nonce
	}
	if c.ModelHashScheme != "" {
		m[kHashScheme] = c.ModelHashScheme
	}
	return encMode.Marshal(m)
}

// sigStructure is Sig_structure1 = ["Signature1", protected, h”, payload].
func sigStructure(prot, payload []byte) ([]byte, error) {
	return encMode.Marshal([]any{"Signature1", prot, []byte{}, payload})
}

// Sign makes a receipt. The claims are checked first, so a receipt this
// package issues always passes layers 1 to 3.
func Sign(key ed25519.PrivateKey, c *Claims) ([]byte, error) {
	if err := c.validate(); err != nil {
		return nil, err
	}
	payload, err := c.Payload()
	if err != nil {
		return nil, err
	}
	tbs, err := sigStructure(protected, payload)
	if err != nil {
		return nil, err
	}
	sig := ed25519.Sign(key, tbs)
	return encMode.Marshal(cbor.Tag{Number: 18, Content: []any{protected, map[int]any{}, payload, sig}})
}

// Error is a verification failure with the AIR v1 layer, check and code.
type Error struct {
	Layer  int    // 1 parse, 2 signature, 3 claims, 4 policy
	Check  string // e.g. "SIG", "MHASH"
	Code   string // e.g. "SIG_FAILED"
	Reason string
}

func (e *Error) Error() string {
	return fmt.Sprintf("AIR layer %d %s: %s: %s", e.Layer, e.Check, e.Code, e.Reason)
}

func fail(layer int, check, code, f string, a ...any) *Error {
	return &Error{Layer: layer, Check: check, Code: code, Reason: fmt.Sprintf(f, a...)}
}

// Policy is the verifier's layer 4. Zero fields skip their check.
type Policy struct {
	Now                time.Time     // zero: time.Now()
	MaxAge             time.Duration // FRESH: reject iat older than this
	ClockSkew          time.Duration // future iat allowed up to this (default 60 s)
	ExpectedNonce      []byte
	ExpectedModelHash  []byte
	ExpectedPlatform   string
	ExpectedRequest    []byte // SHA-256 of the request bytes the caller sent
	ExpectedResponse   []byte // SHA-256 of the answer bytes the caller received
	ExpectedAttDocHash []byte
	RequireProduction  bool
	Seen               func(cti [16]byte) bool // REPLAY: true when this cti was seen before
}

// Verify checks a receipt against the receipt public key and the policy and
// returns its claims.
func Verify(receipt []byte, pub ed25519.PublicKey, p Policy) (*Claims, error) {
	prot, payload, sig, e := envelope(receipt)
	if e != nil {
		return nil, e
	}

	// Layer 2: the signature, strict (RFC 8032 §5.1.7 plus small-order rejection).
	if len(pub) != ed25519.PublicKeySize {
		return nil, fail(2, "SIG", "BAD_KEY", "public key must be 32 bytes")
	}
	tbs, err := sigStructure(prot, payload)
	if err != nil {
		return nil, fail(2, "SIG", "SIG_FAILED", "%v", err)
	}
	if smallOrder(pub) || smallOrder(sig[:32]) || !ed25519.Verify(pub, tbs, sig) {
		return nil, fail(2, "SIG", "SIG_FAILED", "Ed25519 strict verification failed")
	}

	c, e := claims(payload)
	if e != nil {
		return nil, e
	}

	// Layer 4: the verifier's policy.
	if e := p.check(c); e != nil {
		return nil, e
	}
	return c, nil
}

// Inspect reads a receipt's claims without checking its signature, to find
// the enclave document that holds its key. Nothing it returns is to be
// trusted until Verify passes.
func Inspect(receipt []byte) (*Claims, error) {
	_, payload, _, e := envelope(receipt)
	if e != nil {
		return nil, e
	}
	c, e := claims(payload)
	if e != nil {
		return nil, e
	}
	return c, nil
}

// claims is layer 3.
func claims(payload []byte) (*Claims, *Error) {
	c, cerr := parseClaims(payload)
	if cerr != nil {
		return nil, cerr
	}
	if again, err := c.Payload(); err != nil || !bytes.Equal(again, payload) {
		return nil, fail(3, "CBOR", "NOT_DETERMINISTIC", "the claims are not in deterministic CBOR")
	}
	if e := c.validate(); e != nil {
		return nil, e
	}
	return c, nil
}

// envelope is layer 1: the COSE_Sign1 envelope.
func envelope(receipt []byte) (prot, payload, sig []byte, _ *Error) {
	if len(receipt) > MaxSize {
		return nil, nil, nil, fail(1, "SIZE", "TOO_LARGE", "%d bytes, at most %d", len(receipt), MaxSize)
	}
	if err := decMode.Wellformed(receipt); err != nil {
		return nil, nil, nil, fail(1, "CBOR", "MALFORMED", "%v", err)
	}
	if len(receipt) < 1 || receipt[0] != 0xd2 {
		return nil, nil, nil, fail(1, "TAG", "BAD_TAG", "not a COSE_Sign1 with CBOR tag 18")
	}
	var env []cbor.RawMessage
	if err := decMode.Unmarshal(receipt[1:], &env); err != nil || len(env) != 4 {
		return nil, nil, nil, fail(1, "COSE", "MALFORMED", "COSE_Sign1 must be an array of four items")
	}
	if major(env[0]) != 2 || decMode.Unmarshal(env[0], &prot) != nil {
		return nil, nil, nil, fail(1, "COSE", "MALFORMED", "protected header must be a byte string")
	}
	if !bytes.Equal(prot, protected) {
		var h map[int]any
		if err := decMode.Unmarshal(prot, &h); err != nil {
			return nil, nil, nil, fail(1, "HEADER", "BAD_HEADER", "protected header does not decode")
		}
		if a, ok := h[1].(int64); !ok || a != -8 {
			return nil, nil, nil, fail(1, "ALG", "BAD_ALG", "protected header alg is %v, expected EdDSA (-8)", h[1])
		}
		return nil, nil, nil, fail(1, "HEADER", "BAD_HEADER", "protected header must be exactly {1: -8, 3: 61}")
	}
	if !bytes.Equal(env[1], []byte{0xa0}) {
		return nil, nil, nil, fail(1, "HEADER", "UNPROTECTED_NOT_EMPTY", "the unprotected header must be an empty map")
	}
	if major(env[2]) != 2 || decMode.Unmarshal(env[2], &payload) != nil {
		return nil, nil, nil, fail(1, "COSE", "MALFORMED", "payload must be a byte string (detached payloads are not allowed)")
	}
	if major(env[3]) != 2 || decMode.Unmarshal(env[3], &sig) != nil || len(sig) != ed25519.SignatureSize {
		return nil, nil, nil, fail(1, "COSE", "MALFORMED", "signature must be a 64-byte string")
	}

	return prot, payload, sig, nil
}

func major(raw []byte) int {
	if len(raw) == 0 {
		return -1
	}
	return int(raw[0] >> 5)
}

// smallOrder reports whether a 32-byte encoding is not a point or is a point
// of small order (verify_strict rejects both for A and R).
func smallOrder(enc []byte) bool {
	p, err := new(edwards25519.Point).SetBytes(enc)
	if err != nil {
		return true
	}
	return new(edwards25519.Point).MultByCofactor(p).Equal(edwards25519.NewIdentityPoint()) == 1
}

func parseClaims(payload []byte) (*Claims, *Error) {
	bad := func(f string, a ...any) *Error { return fail(3, "CLAIMS", "BAD_CLAIMS", f, a...) }
	if major(payload) != 5 {
		return nil, bad("the payload must be a CBOR map")
	}
	var m map[int64]cbor.RawMessage
	if err := decMode.Unmarshal(payload, &m); err != nil {
		return nil, bad("%v", err)
	}
	c := &Claims{}
	need := map[int64]bool{kIss: true, kIat: true, kCti: true, kProfile: true, kModelID: true, kModelVersion: true,
		kModelHash: true, kRequestHash: true, kResponseHash: true, kAttDocHash: true, kMeasurements: true,
		kPolicy: true, kSequence: true, kExecMs: true, kMemPeakMb: true, kMode: true}
	for k := range need {
		if _, ok := m[k]; !ok {
			return nil, fail(3, "CLAIMS", "MISSING_CLAIM", "required claim %d is missing", k)
		}
	}
	var profile string
	for k, raw := range m {
		var err *Error
		switch k {
		case kIss:
			err = text(raw, &c.Issuer, k)
		case kIat:
			err = uintv(raw, &c.IssuedAt, k)
		case kCti:
			var b []byte
			if err = bstr(raw, &b, k); err == nil {
				if len(b) != 16 {
					err = fail(3, "CTI", "BAD_CTI", "cti must be 16 bytes, got %d", len(b))
				} else {
					copy(c.CTI[:], b)
				}
			}
		case kNonce:
			err = bstr(raw, &c.Nonce, k)
		case kProfile:
			err = text(raw, &profile, k)
		case kModelID:
			err = text(raw, &c.ModelID, k)
		case kModelVersion:
			err = text(raw, &c.ModelVersion, k)
		case kModelHash:
			err = hash32(raw, &c.ModelHash, k)
		case kRequestHash:
			err = hash32(raw, &c.RequestHash, k)
		case kResponseHash:
			err = hash32(raw, &c.ResponseHash, k)
		case kAttDocHash:
			err = hash32(raw, &c.AttestationDocHash, k)
		case kMeasurements:
			err = measurements(raw, &c.Measurements)
		case kPolicy:
			err = text(raw, &c.PolicyVersion, k)
		case kSequence:
			err = uintv(raw, &c.Sequence, k)
		case kExecMs:
			err = uintv(raw, &c.ExecutionTimeMs, k)
		case kMemPeakMb:
			err = uintv(raw, &c.MemoryPeakMb, k)
		case kMode:
			err = text(raw, &c.SecurityMode, k)
		case kHashScheme:
			err = text(raw, &c.ModelHashScheme, k)
			if err == nil && c.ModelHashScheme == "" {
				err = fail(3, "MHASH_SCHEME", "BAD_HASH_SCHEME", "model_hash_scheme is empty")
			}
		default:
			err = fail(3, "CLAIMS", "UNKNOWN_CLAIM", "claim key %d is not part of AIR v1", k)
		}
		if err != nil {
			return nil, err
		}
	}
	if profile != Profile {
		return nil, fail(3, "PROFILE", "BAD_PROFILE", "eat_profile is %q, expected %q", profile, Profile)
	}
	return c, nil
}

func typeErr(k int64, want string) *Error {
	return fail(3, "CLAIMS", "BAD_CLAIM_TYPE", "claim %d must be %s", k, want)
}

func text(raw cbor.RawMessage, out *string, k int64) *Error {
	if major(raw) != 3 || decMode.Unmarshal(raw, out) != nil || !utf8.ValidString(*out) {
		return typeErr(k, "a text string")
	}
	return nil
}

func bstr(raw cbor.RawMessage, out *[]byte, k int64) *Error {
	if major(raw) != 2 || decMode.Unmarshal(raw, out) != nil {
		return typeErr(k, "a byte string")
	}
	if *out == nil {
		*out = []byte{}
	}
	return nil
}

func uintv(raw cbor.RawMessage, out *uint64, k int64) *Error {
	if major(raw) != 0 || decMode.Unmarshal(raw, out) != nil {
		return typeErr(k, "an unsigned integer")
	}
	return nil
}

func hash32(raw cbor.RawMessage, out *[32]byte, k int64) *Error {
	var b []byte
	if e := bstr(raw, &b, k); e != nil {
		return e
	}
	if len(b) != 32 {
		return fail(3, "HASH", "BAD_HASH_LENGTH", "claim %d must be 32 bytes, got %d", k, len(b))
	}
	copy(out[:], b)
	return nil
}

func measurements(raw cbor.RawMessage, out *Measurements) *Error {
	if major(raw) != 5 {
		return typeErr(kMeasurements, "a map")
	}
	var m map[string]cbor.RawMessage
	if err := decMode.Unmarshal(raw, &m); err != nil {
		return fail(3, "MEAS", "BAD_MEASUREMENTS", "%v", err)
	}
	t, ok := m["measurement_type"]
	if !ok || major(t) != 3 || decMode.Unmarshal(t, &out.Type) != nil {
		return fail(3, "MTYPE", "BAD_MEASUREMENT_TYPE", "measurement_type is missing or not text")
	}
	for name, v := range m {
		if name == "measurement_type" {
			continue
		}
		var b []byte
		if major(v) != 2 || decMode.Unmarshal(v, &b) != nil {
			return fail(3, "MEAS", "BAD_MEASUREMENTS", "%s must be a byte string", name)
		}
		if b == nil {
			b = []byte{}
		}
		switch name {
		case "pcr0", "pcr1", "pcr2", "pcr3", "pcr4":
			out.PCR[name[3]-'0'] = b
		case "pcr8":
			out.PCR8 = b
		default:
			return fail(3, "MEAS", "BAD_MEASUREMENTS", "unknown measurement %q", name)
		}
	}
	return nil
}

// validate is layer 3 on decoded claims (also run before signing).
func (c *Claims) validate() *Error {
	if c.IssuedAt == 0 {
		return fail(3, "IAT", "BAD_IAT", "iat must not be zero")
	}
	if c.Nonce != nil && (len(c.Nonce) < 8 || len(c.Nonce) > 64) {
		return fail(3, "NONCE", "BAD_NONCE", "eat_nonce must be 8 to 64 bytes, got %d", len(c.Nonce))
	}
	if c.ModelHash == ([32]byte{}) {
		return fail(3, "MHASH_PRESENT", "ZERO_MODEL_HASH", "model_hash is all zeros")
	}
	switch c.ModelHashScheme {
	case "", "sha256-single", "sha256-concat", "sha256-manifest":
	default:
		return fail(3, "MHASH_SCHEME", "BAD_HASH_SCHEME", "unknown model_hash_scheme %q", c.ModelHashScheme)
	}
	switch c.SecurityMode {
	case ModeProduction, ModeEvaluation:
	default:
		return fail(3, "MODE", "BAD_SECURITY_MODE", "unknown security_mode %q", c.SecurityMode)
	}
	m := c.Measurements
	switch m.Type {
	case PlatformTDX:
		if m.PCR8 != nil {
			return fail(3, "MEAS", "BAD_MEASUREMENTS", "pcr8 is not a TDX measurement")
		}
	case PlatformNitro:
	default:
		return fail(3, "MTYPE", "BAD_MEASUREMENT_TYPE", "unknown measurement_type %q", m.Type)
	}
	for i, r := range m.PCR {
		if r == nil {
			if i < 3 {
				return fail(3, "MEAS", "BAD_MEASUREMENT_LENGTH", "pcr%d is missing", i)
			}
			continue
		}
		if len(r) != 48 {
			return fail(3, "MEAS", "BAD_MEASUREMENT_LENGTH", "pcr%d is %d bytes instead of 48 (SHA-384)", i, len(r))
		}
	}
	if m.PCR8 != nil && len(m.PCR8) != 48 {
		return fail(3, "MEAS", "BAD_MEASUREMENT_LENGTH", "pcr8 is %d bytes instead of 48 (SHA-384)", len(m.PCR8))
	}
	return nil
}

func (p Policy) check(c *Claims) *Error {
	now := p.Now
	if now.IsZero() {
		now = time.Now()
	}
	skew := p.ClockSkew
	if skew == 0 {
		skew = 60 * time.Second
	}
	iat := time.Unix(int64(c.IssuedAt), 0)
	if c.IssuedAt > 1<<62 || iat.After(now.Add(skew)) {
		return fail(4, "FRESH", "TIMESTAMP_FUTURE", "iat %d is in the future", c.IssuedAt)
	}
	if p.MaxAge > 0 && now.Sub(iat) > p.MaxAge {
		return fail(4, "FRESH", "TIMESTAMP_STALE", "iat %d is older than %s", c.IssuedAt, p.MaxAge)
	}
	if p.ExpectedNonce != nil && !bytes.Equal(c.Nonce, p.ExpectedNonce) {
		return fail(4, "NONCE", "NONCE_MISMATCH", "receipt nonce %x, expected %x", c.Nonce, p.ExpectedNonce)
	}
	if p.ExpectedModelHash != nil && !bytes.Equal(c.ModelHash[:], p.ExpectedModelHash) {
		return fail(4, "MHASH", "MODEL_HASH_MISMATCH", "receipt model_hash %x, expected %x", c.ModelHash, p.ExpectedModelHash)
	}
	if p.ExpectedPlatform != "" && c.Measurements.Type != p.ExpectedPlatform {
		return fail(4, "PLATFORM", "PLATFORM_MISMATCH", "receipt measurement_type %s, expected %s", c.Measurements.Type, p.ExpectedPlatform)
	}
	if p.ExpectedRequest != nil && !bytes.Equal(c.RequestHash[:], p.ExpectedRequest) {
		return fail(4, "REQUEST", "REQUEST_HASH_MISMATCH", "the request bytes do not match request_hash")
	}
	if p.ExpectedResponse != nil && !bytes.Equal(c.ResponseHash[:], p.ExpectedResponse) {
		return fail(4, "RESPONSE", "RESPONSE_HASH_MISMATCH", "the answer bytes do not match response_hash")
	}
	if p.ExpectedAttDocHash != nil && !bytes.Equal(c.AttestationDocHash[:], p.ExpectedAttDocHash) {
		return fail(4, "ATTDOC", "ATTESTATION_DOC_MISMATCH", "attestation_doc_hash does not match the attestation document")
	}
	if p.RequireProduction && c.SecurityMode != ModeProduction {
		return fail(4, "MODE", "NOT_PRODUCTION", "security_mode is %s", c.SecurityMode)
	}
	if p.Seen != nil && p.Seen(c.CTI) {
		return fail(4, "REPLAY", "REPLAY", "receipt %x was seen before", c.CTI)
	}
	return nil
}
