package tlog

import (
	"context"
	"crypto"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"encoding/pem"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/sigstore/sigstore-go/pkg/bundle"
	"github.com/sigstore/sigstore-go/pkg/root"
	"github.com/sigstore/sigstore-go/pkg/verify"
	"github.com/sigstore/sigstore/pkg/signature"

	"github.com/vgallant-ai/vgain-private-compute/internal/record"
)

// verifyEnvelopeOnly runs sigstore-go's signature check on b under key kid,
// with no log or timestamp (those need a live instance).
func verifyEnvelopeOnly(t *testing.T, b *bundle.Bundle, kid string, pub *ecdsa.PublicKey) error {
	t.Helper()
	v, err := signature.LoadVerifier(pub, crypto.SHA256)
	if err != nil {
		t.Fatal(err)
	}
	keys := root.NewTrustedPublicKeyMaterialFromMapping(map[string]*root.ExpiringKey{kid: root.NewExpiringKey(v, time.Time{}, time.Time{})})
	ver, err := verify.NewVerifier(root.TrustedMaterialCollection{keys}, verify.WithNoObserverTimestamps())
	if err != nil {
		t.Fatal(err)
	}
	_, err = ver.Verify(b, verify.NewPolicy(verify.WithoutArtifactUnsafe(), verify.WithKey()))
	return err
}

// A record envelope names its key by RFC 7638 thumbprint; sigstore-go only
// accepts an empty keyid or its own fingerprint, so the bundle's copy must
// carry none (the hint names the key) and still verify.
func TestBundleOfRecordVerifies(t *testing.T) {
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	st, err := record.New("https://example.test/t/v1", map[string]string{"a": "b"}, record.SHA256Subject("x", strings.Repeat("0", 64)))
	if err != nil {
		t.Fatal(err)
	}
	env, err := record.Sign(context.Background(), k, st)
	if err != nil {
		t.Fatal(err)
	}
	kid, _ := record.KeyID(&k.PublicKey)
	if env.Signatures[0].KeyID != kid || kid == "" {
		t.Fatalf("record keyid %q, want %q", env.Signatures[0].KeyID, kid)
	}
	pb, err := NewBundle(env)
	if err != nil {
		t.Fatal(err)
	}
	if got := pb.GetVerificationMaterial().GetPublicKey().GetHint(); got != kid {
		t.Fatalf("hint %q", got)
	}
	if got := pb.GetDsseEnvelope().GetSignatures()[0].GetKeyid(); got != "" {
		t.Fatalf("bundle keyid %q, want empty", got)
	}
	b, err := bundle.NewBundle(pb)
	if err != nil {
		t.Fatal(err)
	}
	if err := verifyEnvelopeOnly(t, b, kid, &k.PublicKey); err != nil {
		t.Fatalf("verify: %v", err)
	}
	// The keyid the record carries is what made sigstore-go skip the signature.
	pb.GetDsseEnvelope().GetSignatures()[0].Keyid = kid
	if err := verifyEnvelopeOnly(t, b, kid, &k.PublicKey); err == nil || !strings.Contains(err.Error(), "threshold") {
		t.Fatalf("with the record's keyid: %v, want the threshold error", err)
	}
	// Another key does not verify.
	o, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	pb.GetDsseEnvelope().GetSignatures()[0].Keyid = ""
	if err := verifyEnvelopeOnly(t, b, kid, &o.PublicKey); err == nil {
		t.Fatal("verified under another key")
	}
}

// TestStagingRoundTrip logs a throwaway record to Sigstore's staging
// instance and verifies the bundle (VPC_SIGSTORE_STAGING_TEST=1; network).
func TestStagingRoundTrip(t *testing.T) {
	if os.Getenv("VPC_SIGSTORE_STAGING_TEST") != "1" {
		t.Skip("set VPC_SIGSTORE_STAGING_TEST=1 to log to Sigstore staging")
	}
	s, err := Discover(true, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if s.Rekor == "" {
		t.Fatal(s.ServicesErr)
	}
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	st, _ := record.New("https://vgallant.ai/vgain-private-compute/test/v1", map[string]string{"at": time.Now().UTC().String()}, record.SHA256Subject("test", strings.Repeat("1", 64)))
	env, err := record.Sign(context.Background(), k, st)
	if err != nil {
		t.Fatal(err)
	}
	pb, err := NewBundle(env)
	if err != nil {
		t.Fatal(err)
	}
	der, _ := x509.MarshalPKIXPublicKey(&k.PublicKey)
	keyPEM := pem.EncodeToMemory(&pem.Block{Type: "PUBLIC KEY", Bytes: der})
	if err := s.Log(context.Background(), pb, keyPEM); err != nil {
		t.Fatal(err)
	}
	b, err := bundle.NewBundle(pb)
	if err != nil {
		t.Fatal(err)
	}
	kid, _ := record.KeyID(&k.PublicKey)
	res, err := s.Verify(b, kid, &k.PublicKey)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("rekor %s (v%d) index %d, %d verified timestamp(s)", s.Rekor, s.RekorVersion,
		pb.GetVerificationMaterial().GetTlogEntries()[0].GetLogIndex(), len(res.VerifiedTimestamps))
}
