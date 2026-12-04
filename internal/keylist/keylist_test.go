package keylist

import (
	"crypto/ed25519"
	"errors"
	"testing"
	"time"
)

func fixture(t *testing.T) (ed25519.PublicKey, ed25519.PrivateKey, *Store, *time.Time) {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(nil)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	s := NewStore(pub, time.Time{})
	s.now = func() time.Time { return now }
	return pub, priv, s, &now
}

func list(t *testing.T, priv ed25519.PrivateKey, v int64, exp time.Time, keys ...Entry) []byte {
	t.Helper()
	raw, err := Sign(priv, Body{Version: v, IssuedAt: exp.Add(-time.Hour), ExpiresAt: exp, Keys: keys})
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func TestInstallAndLookup(t *testing.T) {
	_, priv, s, now := fixture(t)
	key := "sk-ci-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
	other := "sk-ci-BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB"
	unpaid := "sk-ci-CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC"
	if _, st := s.Lookup(key); st != NoList {
		t.Fatalf("before any list: %v", st)
	}
	grace := now.Add(10 * time.Minute)
	raw := list(t, priv, 5, now.Add(time.Hour),
		Entry{SHA256: HashKey(key), Sub: "sub_1", Plan: "std", Paid: true},
		Entry{SHA256: HashKey(other), Sub: "sub_1", Plan: "std", Paid: true, NotAfter: &grace},
		Entry{SHA256: HashKey(unpaid), Sub: "sub_2", Plan: "std", Paid: false})
	if ok, err := s.Install(raw); !ok || err != nil {
		t.Fatalf("install: %v %v", ok, err)
	}
	if e, st := s.Lookup(key); st != OK || e.Sub != "sub_1" {
		t.Fatalf("lookup: %v %v", e, st)
	}
	if _, st := s.Lookup("sk-ci-nope"); st != Unknown {
		t.Fatalf("unknown: %v", st)
	}
	if _, st := s.Lookup(unpaid); st != Unpaid {
		t.Fatalf("unpaid: %v", st)
	}
	if _, st := s.Lookup(other); st != OK {
		t.Fatalf("in grace: %v", st)
	}
	*now = now.Add(11 * time.Minute)
	if _, st := s.Lookup(other); st != KeyExpired {
		t.Fatalf("after grace: %v", st)
	}
	*now = now.Add(time.Hour)
	if _, st := s.Lookup(key); st != ListExpired {
		t.Fatalf("list expired: %v", st)
	}
}

func TestRollbackRefused(t *testing.T) {
	_, priv, s, now := fixture(t)
	k := Entry{SHA256: HashKey("sk-ci-x"), Sub: "s", Paid: true}
	v1 := list(t, priv, 1, now.Add(time.Hour), k)
	v2 := list(t, priv, 2, now.Add(time.Hour)) // key revoked in v2
	if _, err := s.Install(v1); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Install(v2); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Install(v1); !errors.Is(err, ErrRollback) {
		t.Fatalf("old list accepted: %v", err)
	}
	if _, st := s.Lookup("sk-ci-x"); st != Unknown {
		t.Fatalf("revoked key came back: %v", st)
	}
	same := list(t, priv, 2, now.Add(2*time.Hour), k) // version reused, different content
	if _, err := s.Install(same); !errors.Is(err, ErrRollback) {
		t.Fatalf("reused version accepted: %v", err)
	}
	if ok, err := s.Install(v2); ok || err != nil {
		t.Fatalf("same list again: %v %v", ok, err)
	}
}

// The audit's case: after a restart the store is empty, so only the start
// floor stops a list kept from before a revocation.
func TestRestartFloor(t *testing.T) {
	pub, priv, _, now := fixture(t)
	k := Entry{SHA256: HashKey("sk-ci-x"), Sub: "s", Paid: true}
	old := list(t, priv, 1, now.Add(30*time.Minute), k) // issued 30 min ago, still unexpired
	fresh := list(t, priv, 2, now.Add(time.Hour))       // issued now, key revoked
	s := NewStore(pub, now.Add(-2*time.Minute))         // enclave started now
	s.now = func() time.Time { return *now }
	if _, err := s.Install(old); !errors.Is(err, ErrRollback) {
		t.Fatalf("list from before the start accepted: %v", err)
	}
	if _, st := s.Lookup("sk-ci-x"); st != NoList {
		t.Fatalf("revoked key usable: %v", st)
	}
	if _, err := s.Install(fresh); err != nil {
		t.Fatalf("fresh list refused: %v", err)
	}
}

func TestExpiredAndForged(t *testing.T) {
	_, priv, s, now := fixture(t)
	if _, err := s.Install(list(t, priv, 1, now.Add(-time.Second))); !errors.Is(err, ErrExpired) {
		t.Fatalf("expired list accepted: %v", err)
	}
	_, other, _ := ed25519.GenerateKey(nil)
	if _, err := s.Install(list(t, other, 9, now.Add(time.Hour))); !errors.Is(err, ErrSignature) {
		t.Fatalf("foreign signer accepted: %v", err)
	}
	raw := list(t, priv, 3, now.Add(time.Hour))
	raw[len(raw)/2] ^= 1
	if _, err := s.Install(raw); err == nil {
		t.Fatal("tampered list accepted")
	}
}
