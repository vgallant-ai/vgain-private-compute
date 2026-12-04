package air

import (
	"bytes"
	"crypto/ed25519"
	"crypto/mldsa"
	"crypto/sha256"
	"errors"
	"testing"

	"github.com/fxamacker/cbor/v2"
)

func pqIssuer(t *testing.T) (*Issuer, ed25519.PublicKey, *mldsa.PrivateKey) {
	t.Helper()
	pub, key, _ := ed25519.GenerateKey(nil)
	pq, err := mldsa.GenerateKey(mldsa.MLDSA65())
	if err != nil {
		t.Fatal(err)
	}
	iss, err := NewIssuer(key, testClaims())
	if err != nil {
		t.Fatal(err)
	}
	iss.SetPQ(pq)
	return iss, pub, pq
}

func pqCode(err error) string {
	var e *Error
	if errors.As(err, &e) {
		return e.Code
	}
	return errorString(err)
}

func TestCountersignRoundTrip(t *testing.T) {
	iss, pub, pq := pqIssuer(t)
	req, resp := sha256.Sum256([]byte("q")), sha256.Sum256([]byte("a"))
	r, _, err := iss.Issue(Answer{RequestHash: req, ResponseHash: resp})
	if err != nil {
		t.Fatal(err)
	}
	cs, err := iss.Countersign(r)
	if err != nil {
		t.Fatal(err)
	}
	// The receipt is still a plain AIR v1 receipt.
	if _, err := Verify(r, pub, Policy{ExpectedRequest: req[:], ExpectedResponse: resp[:]}); err != nil {
		t.Fatal(err)
	}
	if err := VerifyCountersignature(cs, r, pq.PublicKey()); err != nil {
		t.Fatal(err)
	}
	// tag 19, three items, then the 3309-byte signature
	if cs[0] != 0xd3 || cs[1] != 0x83 || len(cs) != 1+1+5+1+3+mldsa.MLDSA65SignatureSize {
		t.Fatalf("%x... %d bytes", cs[:8], len(cs))
	}
	if len(Encode(cs)) > 4500 {
		t.Fatalf("%d characters", len(Encode(cs)))
	}
	if !iss.PublicPQ().Equal(pq.PublicKey()) {
		t.Fatal("PublicPQ")
	}
	// Read back by its encoding, as a verifier does.
	again, err := ParsePublicPQ(pq.PublicKey().Bytes())
	if err != nil || VerifyCountersignature(cs, r, again) != nil {
		t.Fatal(err)
	}
}

func TestCountersignBindsThatReceipt(t *testing.T) {
	iss, _, pq := pqIssuer(t)
	r1, _, _ := iss.Issue(Answer{RequestHash: [32]byte{1}, ResponseHash: [32]byte{2}})
	r2, _, _ := iss.Issue(Answer{RequestHash: [32]byte{1}, ResponseHash: [32]byte{2}})
	cs1, _ := iss.Countersign(r1)

	// Another receipt, even with the same answer, is not covered.
	if err := VerifyCountersignature(cs1, r2, pq.PublicKey()); pqCode(err) != "SIG_FAILED" {
		t.Fatal(err)
	}
	// The countersignature also covers the receipt's Ed25519 signature.
	r1b := append([]byte(nil), r1...)
	r1b[len(r1b)-1] ^= 1
	if err := VerifyCountersignature(cs1, r1b, pq.PublicKey()); pqCode(err) != "SIG_FAILED" {
		t.Fatal(err)
	}
	// Another key.
	other, _ := mldsa.GenerateKey(mldsa.MLDSA65())
	if err := VerifyCountersignature(cs1, r1, other.PublicKey()); pqCode(err) != "SIG_FAILED" {
		t.Fatal(err)
	}
	if err := VerifyCountersignature(cs1, r1, nil); pqCode(err) != "BAD_KEY" {
		t.Fatal(err)
	}
	// A changed signature byte.
	bad := append([]byte(nil), cs1...)
	bad[len(bad)-100] ^= 1
	if err := VerifyCountersignature(bad, r1, pq.PublicKey()); pqCode(err) != "SIG_FAILED" {
		t.Fatal(err)
	}
}

func TestCountersignStrictness(t *testing.T) {
	iss, _, pq := pqIssuer(t)
	r, _, _ := iss.Issue(Answer{RequestHash: [32]byte{1}, ResponseHash: [32]byte{2}})
	cs, _ := iss.Countersign(r)
	var env []cbor.RawMessage
	if err := decMode.Unmarshal(cs[1:], &env); err != nil {
		t.Fatal(err)
	}
	var sig []byte
	_ = decMode.Unmarshal(env[2], &sig)
	mk := func(tag uint64, prot []byte, unprot map[int]any, s []byte) []byte {
		b, _ := encMode.Marshal(cbor.Tag{Number: tag, Content: []any{prot, unprot, s}})
		return b
	}
	cases := map[string]struct {
		cs   []byte
		code string
	}{
		"untagged":        {cs[1:], "BAD_TAG"},
		"sign1 tag":       {mk(18, pqProtected, map[int]any{}, sig), "BAD_TAG"},
		"ML-DSA-44 alg":   {mk(19, []byte{0xa1, 0x01, 0x38, 0x2f}, map[int]any{}, sig), "BAD_ALG"},
		"EdDSA alg":       {mk(19, []byte{0xa1, 0x01, 0x27}, map[int]any{}, sig), "BAD_ALG"},
		"kid unprotected": {mk(19, pqProtected, map[int]any{4: []byte("k")}, sig), "UNPROTECTED_NOT_EMPTY"},
		"short signature": {mk(19, pqProtected, map[int]any{}, sig[:100]), "MALFORMED"},
		"truncated":       {cs[:len(cs)-1], "MALFORMED"},
	}
	for name, c := range cases {
		if err := VerifyCountersignature(c.cs, r, pq.PublicKey()); pqCode(err) != c.code {
			t.Errorf("%s: %v", name, err)
		}
	}
	// An issuer without a post-quantum key makes none.
	_, key, _ := ed25519.GenerateKey(nil)
	plain, _ := NewIssuer(key, testClaims())
	if b, err := plain.Countersign(r); b != nil || err != nil || plain.PublicPQ() != nil {
		t.Fatal(b, err)
	}
	// Only ML-DSA-65 keys countersign.
	k44, _ := mldsa.GenerateKey(mldsa.MLDSA44())
	if _, err := Countersign(k44, r); err == nil {
		t.Fatal("ML-DSA-44 key accepted")
	}
	if _, err := ParsePublicPQ(k44.PublicKey().Bytes()); err == nil {
		t.Fatal("ML-DSA-44 public key accepted")
	}
}

// The to-be-signed bytes are the RFC 9338 Countersign_structure, so any COSE
// library can rebuild them.
func TestCountersignStructure(t *testing.T) {
	tbs, err := countersignTBS(protected, []byte{0xa0}, bytes.Repeat([]byte{7}, 64))
	if err != nil {
		t.Fatal(err)
	}
	want := []byte{0x86, 0x72}
	want = append(want, "CounterSignatureV2"...)
	want = append(want, 0x46)
	want = append(want, protected...)
	want = append(want, 0x44)
	want = append(want, pqProtected...)
	want = append(want, 0x40, 0x41, 0xa0, 0x81, 0x58, 0x40)
	want = append(want, bytes.Repeat([]byte{7}, 64)...)
	if !bytes.Equal(tbs, want) {
		t.Fatalf("%x", tbs)
	}
	var h map[int]int
	if err := decMode.Unmarshal(pqProtected, &h); err != nil || len(h) != 1 || h[1] != AlgMLDSA65 {
		t.Fatal(h, err)
	}
}

func TestKeyNoncePQIsRecomputable(t *testing.T) {
	pub := ed25519.NewKeyFromSeed(bytes.Repeat([]byte{0x2a}, 32)).Public().(ed25519.PublicKey)
	pq, _ := mldsa.NewPrivateKey(mldsa.MLDSA65(), bytes.Repeat([]byte{0x2b}, 32))
	got := KeyNoncePQ(pub, pq.PublicKey())
	in := append([]byte("air-key-v2\x00"), pub...)
	want := sha256.Sum256(append(in, pq.PublicKey().Bytes()...))
	if got != want || got == KeyNonce(pub) || len(pq.PublicKey().Bytes()) != 1952 {
		t.Fatal("nonce")
	}
}
