package keylist

import (
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"os"
	"testing"
	"time"
)

// testdata/vpc-keylist-v1.golden is a list the console signed with a
// test-only signer. This test proves
// the enclave installs what the console makes and answers each key the way
// the console meant. Both tests pin the file's SHA-256.
const goldenSHA256 = "bfb2f48b11f9d6612536c8a40f73981641df5fb05fa7dc512988800a7ff6a69e"

// goldenPub is the test-only signer's public key (seed bytes 0xa0, 0xa1, …).
func goldenPub() ed25519.PublicKey {
	seed := make([]byte, ed25519.SeedSize)
	for i := range seed {
		seed[i] = 0xa0 + byte(i)
	}
	return ed25519.NewKeyFromSeed(seed).Public().(ed25519.PublicKey)
}

// goldenKey is "sk-ci-" + base64url of 32 bytes start, start+1, … (the New
// Key page's format).
func goldenKey(start byte) string {
	var b [32]byte
	for i := range b {
		b[i] = start + byte(i)
	}
	return KeyPrefix + base64.RawURLEncoding.EncodeToString(b[:])
}

func TestConsoleGolden(t *testing.T) {
	raw, err := os.ReadFile("testdata/vpc-keylist-v1.golden")
	if err != nil {
		t.Fatal(err)
	}
	if sum := sha256.Sum256(raw); hex.EncodeToString(sum[:]) != goldenSHA256 {
		t.Fatalf("testdata/vpc-keylist-v1.golden is not the console's file (SHA-256 %x)", sum)
	}
	at := time.Date(2026, 12, 3, 0, 30, 0, 0, time.UTC)
	s := NewStore(goldenPub(), time.Time{})
	s.now = func() time.Time { return at }
	if ok, err := s.Install(raw); !ok || err != nil {
		t.Fatalf("install: %v %v", ok, err)
	}
	check := func(key string, want Status, sub string) {
		t.Helper()
		e, got := s.Lookup(key)
		if got != want || (sub != "" && e.Sub != sub) {
			t.Errorf("at %s key %s…: status %d sub %q, want %d %q", at.Format(time.TimeOnly), key[:12], got, e.Sub, want, sub)
		}
	}
	check(goldenKey(1), OK, "sub_paid")
	check(goldenKey(33), OK, "sub_paid") // rolled, inside its grace
	check(goldenKey(65), Unpaid, "sub_suspended")
	check(goldenKey(97), Unpaid, "sub_org_off")
	check(goldenKey(129), Unknown, "")

	at = time.Date(2026, 12, 3, 0, 50, 0, 0, time.UTC) // past the rolled key's grace
	check(goldenKey(1), OK, "sub_paid")
	check(goldenKey(33), KeyExpired, "sub_paid")

	at = time.Date(2026, 12, 3, 1, 0, 0, 0, time.UTC) // the list's own expiry
	check(goldenKey(1), ListExpired, "")

	// Signed by anyone else, the same bytes are refused.
	other := ed25519.NewKeyFromSeed(make([]byte, ed25519.SeedSize)).Public().(ed25519.PublicKey)
	if _, _, err := Verify(other, raw); err != ErrSignature {
		t.Fatalf("verify with another key: %v, want ErrSignature", err)
	}
}
