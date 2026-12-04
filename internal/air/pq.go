package air

import (
	"bytes"
	"crypto/ed25519"
	"crypto/mldsa"
	"crypto/sha256"
	"fmt"

	"github.com/fxamacker/cbor/v2"
)

// Post-quantum receipts.
//
// AIR v1 signs with Ed25519 only and requires an empty unprotected header,
// so a second signature cannot ride inside the receipt without breaking it.
// Instead the enclave adds an ML-DSA-65 signature (FIPS 204; COSE alg -49,
// RFC 9964, pure ML-DSA with the empty context) over the finished receipt,
// as a full countersignature (RFC 9338, version 2, CBOR tag 19), carried
// next to the receipt. The receipt stays a valid AIR v1 receipt; a verifier
// that knows the countersignature also checks it.
//
// The countersignature signs the receipt's protected header, its claims and
// its Ed25519 signature, so it vouches for that exact receipt. Both public
// keys are bound in one attest-v1 quote with the nonce
//
//	SHA-256("air-key-v2" || 0x00 || Ed25519 public key (32 bytes) || ML-DSA-65 public key (1952 bytes))
//
// The binding is our own construction (AIR v1 §7.2 allows others); the
// signature formats are the standards above.
const (
	KeyLabelPQ = "air-key-v2"
	AlgMLDSA65 = -49
	AlgNamePQ  = "ML-DSA-65"
)

// pqProtected is the countersignature's protected header {1: -49}.
var pqProtected = []byte{0xa1, 0x01, 0x38, 0x30}

// KeyNoncePQ is the attest-v1 nonce that binds both receipt keys.
func KeyNoncePQ(pub ed25519.PublicKey, pq *mldsa.PublicKey) [32]byte {
	p := pq.Bytes()
	in := make([]byte, 0, len(KeyLabelPQ)+1+len(pub)+len(p))
	in = append(in, KeyLabelPQ...)
	in = append(in, 0)
	in = append(in, pub...)
	in = append(in, p...)
	return sha256.Sum256(in)
}

// ParsePublicPQ reads an ML-DSA-65 public key (1952 bytes).
func ParsePublicPQ(b []byte) (*mldsa.PublicKey, error) {
	if len(b) != mldsa.MLDSA65PublicKeySize {
		return nil, fmt.Errorf("air: an ML-DSA-65 public key is %d bytes, got %d", mldsa.MLDSA65PublicKeySize, len(b))
	}
	return mldsa.NewPublicKey(mldsa.MLDSA65(), b)
}

// countersignTBS is the RFC 9338 Countersign_structure of a COSE_Sign1:
// ["CounterSignatureV2", body_protected, sign_protected, external_aad, payload,
// [signature]], with an empty external_aad.
func countersignTBS(prot, payload, sig []byte) ([]byte, error) {
	return encMode.Marshal([]any{"CounterSignatureV2", prot, pqProtected, []byte{}, payload, [][]byte{sig}})
}

// Countersign makes the ML-DSA-65 countersignature of a receipt:
// COSE_Countersignature_Tagged = 19([protected {1: -49}, {}, signature]).
func Countersign(key *mldsa.PrivateKey, receipt []byte) ([]byte, error) {
	if key.PublicKey().Parameters() != mldsa.MLDSA65() {
		return nil, fmt.Errorf("air: the countersignature key must be ML-DSA-65")
	}
	prot, payload, sig, e := envelope(receipt)
	if e != nil {
		return nil, e
	}
	tbs, err := countersignTBS(prot, payload, sig)
	if err != nil {
		return nil, err
	}
	s, err := key.Sign(nil, tbs, nil)
	if err != nil {
		return nil, err
	}
	return encMode.Marshal(cbor.Tag{Number: 19, Content: []any{pqProtected, map[int]any{}, s}})
}

// VerifyCountersignature checks an ML-DSA-65 countersignature against the
// receipt it came with and the enclave's ML-DSA-65 key. The receipt itself
// is checked by Verify; this proves the same receipt was also signed with
// the post-quantum key.
func VerifyCountersignature(cs, receipt []byte, pub *mldsa.PublicKey) error {
	bad := func(code, f string, a ...any) error { return fail(1, "PQSIG", code, f, a...) }
	if len(cs) > 8192 {
		return bad("TOO_LARGE", "%d bytes", len(cs))
	}
	if err := decMode.Wellformed(cs); err != nil {
		return bad("MALFORMED", "%v", err)
	}
	if cs[0] != 0xd3 {
		return bad("BAD_TAG", "not a COSE_Countersignature with CBOR tag 19")
	}
	var env []cbor.RawMessage
	if err := decMode.Unmarshal(cs[1:], &env); err != nil || len(env) != 3 {
		return bad("MALFORMED", "COSE_Countersignature must be an array of three items")
	}
	var prot, sig []byte
	if major(env[0]) != 2 || decMode.Unmarshal(env[0], &prot) != nil {
		return bad("MALFORMED", "protected header must be a byte string")
	}
	if !bytes.Equal(prot, pqProtected) {
		return bad("BAD_ALG", "protected header must be exactly {1: -49} (ML-DSA-65)")
	}
	if !bytes.Equal(env[1], []byte{0xa0}) {
		return bad("UNPROTECTED_NOT_EMPTY", "the unprotected header must be an empty map")
	}
	if major(env[2]) != 2 || decMode.Unmarshal(env[2], &sig) != nil || len(sig) != mldsa.MLDSA65SignatureSize {
		return bad("MALFORMED", "signature must be a %d-byte string", mldsa.MLDSA65SignatureSize)
	}
	if pub == nil || pub.Parameters() != mldsa.MLDSA65() {
		return fail(2, "PQSIG", "BAD_KEY", "the key is not an ML-DSA-65 public key")
	}
	rprot, payload, rsig, e := envelope(receipt)
	if e != nil {
		return e
	}
	tbs, err := countersignTBS(rprot, payload, rsig)
	if err != nil {
		return fail(2, "PQSIG", "SIG_FAILED", "%v", err)
	}
	if err := mldsa.Verify(pub, tbs, sig, nil); err != nil {
		return fail(2, "PQSIG", "SIG_FAILED", "ML-DSA-65 verification failed")
	}
	return nil
}
