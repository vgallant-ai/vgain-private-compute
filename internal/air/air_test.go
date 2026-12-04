package air

import (
	"bytes"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/fxamacker/cbor/v2"
)

// The vectors in testdata/air-v1 are the AIR v1 conformance corpus of
// github.com/cyntrisec/air-v1 (CC BY 4.0); see testdata/air-v1/NOTICE.md.
type vector struct {
	Name            string `json:"name"`
	ReceiptHex      string `json:"receipt_hex"`
	PayloadHex      string `json:"payload_hex"`
	PublicKeyHex    string `json:"public_key_hex"`
	SeedHex         string `json:"signing_key_seed_hex"`
	WrongPublicKey  string `json:"wrong_public_key_hex"`
	ExpectedFailure *struct {
		Layer int    `json:"layer"`
		Check string `json:"check"`
		Code  string `json:"code"`
	} `json:"expected_failure"`
	Policy *struct {
		Nonce     string `json:"expected_nonce_hex"`
		ModelHash string `json:"expected_model_hash_hex"`
		Platform  string `json:"expected_platform"`
		MaxAge    int    `json:"max_age_secs"`
	} `json:"verify_policy"`
}

func load(t *testing.T, glob string) []vector {
	t.Helper()
	files, _ := filepath.Glob(filepath.Join("testdata", "air-v1", glob))
	if len(files) == 0 {
		t.Fatalf("no vectors for %s", glob)
	}
	var out []vector
	for _, f := range files {
		raw, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		var v vector
		if err := json.Unmarshal(raw, &v); err != nil {
			t.Fatal(f, err)
		}
		out = append(out, v)
	}
	return out
}

func unhex(t *testing.T, s string) []byte {
	t.Helper()
	b, err := hex.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestValidVectorsVerifyAndReencodeByteExact(t *testing.T) {
	for _, v := range load(t, "valid/*.json") {
		t.Run(v.Name, func(t *testing.T) {
			receipt := unhex(t, v.ReceiptHex)
			c, err := Verify(receipt, unhex(t, v.PublicKeyHex), Policy{})
			if err != nil {
				t.Fatal(err)
			}
			p, err := c.Payload()
			if err != nil || !bytes.Equal(p, unhex(t, v.PayloadHex)) {
				t.Fatalf("payload re-encoding differs:\n got %x\nwant %s", p, v.PayloadHex)
			}
			// Ed25519 is deterministic, so signing the same claims with the
			// vector's seed must give the vector's receipt byte for byte.
			again, err := Sign(ed25519.NewKeyFromSeed(unhex(t, v.SeedHex)), c)
			if err != nil || !bytes.Equal(again, receipt) {
				t.Fatalf("receipt differs:\n got %x\nwant %s", again, v.ReceiptHex)
			}
			if c.Nonce != nil {
				if _, err := Verify(receipt, unhex(t, v.PublicKeyHex), Policy{ExpectedNonce: c.Nonce}); err != nil {
					t.Fatal(err)
				}
			}
		})
	}
}

func TestInvalidVectorsFailWithTheirCode(t *testing.T) {
	for _, v := range load(t, "invalid/*.json") {
		t.Run(v.Name, func(t *testing.T) {
			pub := v.PublicKeyHex
			if v.WrongPublicKey != "" {
				pub = v.WrongPublicKey
			}
			var p Policy
			if v.Policy != nil {
				if v.Policy.Nonce != "" {
					p.ExpectedNonce = unhex(t, v.Policy.Nonce)
				}
				if v.Policy.ModelHash != "" {
					p.ExpectedModelHash = unhex(t, v.Policy.ModelHash)
				}
				p.ExpectedPlatform = v.Policy.Platform
				p.MaxAge = time.Duration(v.Policy.MaxAge) * time.Second
			}
			_, err := Verify(unhex(t, v.ReceiptHex), unhex(t, pub), p)
			var e *Error
			if !errors.As(err, &e) {
				t.Fatalf("want %s, got %v", v.ExpectedFailure.Code, err)
			}
			if e.Code != v.ExpectedFailure.Code || e.Layer != v.ExpectedFailure.Layer || e.Check != v.ExpectedFailure.Check {
				t.Fatalf("want layer %d %s %s, got %v", v.ExpectedFailure.Layer, v.ExpectedFailure.Check, v.ExpectedFailure.Code, e)
			}
		})
	}
}

func testClaims() Claims {
	m := make([]byte, 48)
	return Claims{
		Issuer: "api.example", ModelID: "m", ModelVersion: "1", ModelHash: [32]byte{9},
		AttestationDocHash: [32]byte{8}, Measurements: TDX(m, [4][]byte{m, m, m, m}),
		PolicyVersion: "rel-1", SecurityMode: ModeProduction,
	}
}

// signPayload signs arbitrary claim bytes, for the negative tests.
func signPayload(key ed25519.PrivateKey, payload []byte) []byte {
	tbs, _ := sigStructure(protected, payload)
	r, _ := encMode.Marshal(cbor.Tag{Number: 18, Content: []any{protected, map[int]any{}, payload, ed25519.Sign(key, tbs)}})
	return r
}

func code(err error) string {
	var e *Error
	if errors.As(err, &e) {
		return e.Code
	}
	return "<" + errorString(err) + ">"
}

func errorString(err error) string {
	if err == nil {
		return "nil"
	}
	return err.Error()
}

func TestIssuerRoundTrip(t *testing.T) {
	pub, key, _ := ed25519.GenerateKey(nil)
	iss, err := NewIssuer(key, testClaims())
	if err != nil {
		t.Fatal(err)
	}
	req, resp := sha256.Sum256([]byte("q")), sha256.Sum256([]byte("a"))
	r1, id, err := iss.Issue(Answer{RequestHash: req, ResponseHash: resp, Nonce: []byte("12345678"), Started: time.Now()})
	if err != nil || len(id) != 36 {
		t.Fatal(err, id)
	}
	c, err := Verify(r1, pub, Policy{MaxAge: time.Minute, ExpectedRequest: req[:], ExpectedResponse: resp[:],
		ExpectedNonce: []byte("12345678"), ExpectedPlatform: PlatformTDX, RequireProduction: true})
	if err != nil {
		t.Fatal(err)
	}
	if c.Sequence != 1 || c.CTI[6]>>4 != 4 || UUID(c.CTI) != id {
		t.Fatalf("seq %d cti %x id %s", c.Sequence, c.CTI, id)
	}
	r2, _, _ := iss.Issue(Answer{RequestHash: req, ResponseHash: resp})
	c2, err := Verify(r2, pub, Policy{})
	if err != nil || c2.Sequence != 2 || c2.Nonce != nil {
		t.Fatal(err, c2.Sequence)
	}
	if _, err := Verify(r1, pub, Policy{ExpectedResponse: req[:]}); code(err) != "RESPONSE_HASH_MISMATCH" {
		t.Fatal(err)
	}
	seen := map[[16]byte]bool{c.CTI: true}
	if _, err := Verify(r1, pub, Policy{Seen: func(k [16]byte) bool { return seen[k] }}); code(err) != "REPLAY" {
		t.Fatal(err)
	}
	ev := testClaims()
	ev.SecurityMode = ModeEvaluation
	ie, _ := NewIssuer(key, ev)
	r3, _, _ := ie.Issue(Answer{RequestHash: req, ResponseHash: resp})
	if _, err := Verify(r3, pub, Policy{RequireProduction: true}); code(err) != "NOT_PRODUCTION" {
		t.Fatal(err)
	}
}

func TestStrictness(t *testing.T) {
	pub, key, _ := ed25519.GenerateKey(nil)
	c := testClaims()
	c.IssuedAt = uint64(time.Now().Unix())
	good, err := Sign(key, &c)
	if err != nil {
		t.Fatal(err)
	}
	payload, _ := c.Payload()

	// untagged COSE_Sign1
	if _, err := Verify(good[1:], pub, Policy{}); code(err) != "BAD_TAG" {
		t.Fatal(err)
	}
	// non-empty unprotected header (a kid)
	tbs, _ := sigStructure(protected, payload)
	withKid, _ := encMode.Marshal(cbor.Tag{Number: 18, Content: []any{protected, map[int]any{4: []byte("k")}, payload, ed25519.Sign(key, tbs)}})
	if _, err := Verify(withKid, pub, Policy{}); code(err) != "UNPROTECTED_NOT_EMPTY" {
		t.Fatal(err)
	}
	// trailing bytes
	if _, err := Verify(append(append([]byte{}, good...), 0), pub, Policy{}); code(err) != "MALFORMED" {
		t.Fatal(err)
	}
	// an unknown claim, correctly signed
	var m map[int]any
	_ = cbor.Unmarshal(payload, &m)
	m[-65550] = "x"
	extra, _ := encMode.Marshal(m)
	if _, err := Verify(signPayload(key, extra), pub, Policy{}); code(err) != "UNKNOWN_CLAIM" {
		t.Fatal(err)
	}
	// a missing claim
	delete(m, -65550)
	delete(m, kPolicy)
	less, _ := encMode.Marshal(m)
	if _, err := Verify(signPayload(key, less), pub, Policy{}); code(err) != "MISSING_CLAIM" {
		t.Fatal(err)
	}
	// keys in length-first instead of bytewise order: same claims, not deterministic
	lf, _ := cbor.EncOptions{Sort: cbor.SortLengthFirst}.EncMode()
	_ = cbor.Unmarshal(payload, &m)
	other, _ := lf.Marshal(m)
	if !bytes.Equal(other, payload) {
		if _, err := Verify(signPayload(key, other), pub, Policy{}); code(err) != "NOT_DETERMINISTIC" {
			t.Fatal(err)
		}
	}
	// a small-order public key
	weak := make([]byte, 32)
	weak[0] = 1 // the identity point
	if _, err := Verify(good, weak, Policy{}); code(err) != "SIG_FAILED" {
		t.Fatal(err)
	}
	// a receipt from the future
	c.IssuedAt = uint64(time.Now().Add(time.Hour).Unix())
	fut, _ := Sign(key, &c)
	if _, err := Verify(fut, pub, Policy{}); code(err) != "TIMESTAMP_FUTURE" {
		t.Fatal(err)
	}
	// the signature covers the protected header: flipping a payload byte fails
	bad := append([]byte{}, good...)
	bad[len(bad)-70] ^= 1
	if _, err := Verify(bad, pub, Policy{}); err == nil {
		t.Fatal("tampered receipt verified")
	}
}

func TestKeyNonceIsRecomputable(t *testing.T) {
	pub := ed25519.NewKeyFromSeed(bytes.Repeat([]byte{0x2a}, 32)).Public().(ed25519.PublicKey)
	got := KeyNonce(pub)
	want := sha256.Sum256(append([]byte("air-key-v1\x00"), pub...))
	if got != want {
		t.Fatal("nonce")
	}
	r, _ := Decode(Encode([]byte{1, 2, 3}))
	if !bytes.Equal(r, []byte{1, 2, 3}) {
		t.Fatal("encode")
	}
}
