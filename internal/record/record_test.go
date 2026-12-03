package record

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/x509"
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"

	"github.com/secure-systems-lab/go-securesystemslib/dsse"
)

func TestSignVerifyAndRekorFields(t *testing.T) {
	ctx := context.Background()
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	st, err := New(IssuanceType, map[string]any{"slot": "r00"}, SHA256Subject("tls-key/r00", strings.Repeat("ab", 32)))
	if err != nil {
		t.Fatal(err)
	}
	env, err := Sign(ctx, k, st)
	if err != nil {
		t.Fatal(err)
	}
	got, err := Verify(ctx, env, &k.PublicKey)
	if err != nil || got.PredicateType != IssuanceType || got.Subject[0].Digest["sha256"] != strings.Repeat("ab", 32) {
		t.Fatalf("verify: %+v %v", got, err)
	}
	// The payload is an in-toto Statement v1 with the spec's field names.
	raw, _ := base64.StdEncoding.DecodeString(env.Payload)
	var m map[string]any
	if json.Unmarshal(raw, &m) != nil || m["_type"] != StatementType || m["predicateType"] != IssuanceType {
		t.Fatalf("payload %s", raw)
	}
	// hashedrekord: an ECDSA signature over SHA-256(PAE) by the PKIX key.
	r, err := ForRekor(env, &k.PublicKey)
	if err != nil {
		t.Fatal(err)
	}
	if r.Digest != sha256.Sum256(dsse.PAE(PayloadType, raw)) || !ecdsa.VerifyASN1(&k.PublicKey, r.Digest[:], r.Signature) {
		t.Fatal("Rekor fields do not verify")
	}
	if pk, err := x509.ParsePKIXPublicKey(r.PublicKey); err != nil || !pk.(*ecdsa.PublicKey).Equal(&k.PublicKey) {
		t.Fatal("Rekor key")
	}
}

func TestVerifyRefuses(t *testing.T) {
	ctx := context.Background()
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	other, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	st, _ := New(GenesisType, map[string]string{"broker": "b0"}, SHA256Subject("broker-signing-key/b0", strings.Repeat("01", 32)))
	sign := func() *dsse.Envelope { e, _ := Sign(ctx, k, st); return e }
	if _, err := Verify(ctx, sign(), &other.PublicKey); err == nil {
		t.Fatal("another key verified the record")
	}
	e := sign()
	raw, _ := base64.StdEncoding.DecodeString(e.Payload)
	e.Payload = base64.StdEncoding.EncodeToString([]byte(strings.Replace(string(raw), "b0", "b1", 1)))
	if _, err := Verify(ctx, e, &k.PublicKey); err == nil {
		t.Fatal("a changed payload verified")
	}
	e = sign()
	e.PayloadType = "application/json"
	if _, err := Verify(ctx, e, &k.PublicKey); err == nil {
		t.Fatal("another payload type verified")
	}
	e = sign()
	e.Signatures[0].KeyID = "another"
	if _, err := Verify(ctx, e, &k.PublicKey); err == nil {
		t.Fatal("another keyid accepted")
	}
	e = sign()
	e.Signatures = append(e.Signatures, e.Signatures[0])
	if _, err := Verify(ctx, e, &k.PublicKey); err == nil {
		t.Fatal("two signatures accepted")
	}
	if _, err := New(GenesisType, nil); err == nil {
		t.Fatal("a statement without subject was made")
	}
}
