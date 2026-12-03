// Package tlog puts attestation records in the public Sigstore log and
// checks them there, with sigstore-go (Apache-2.0):
//
//   - Discover reads Sigstore's TUF repository for the trusted root and the
//     signing config, and takes the Rekor and timestamp-authority URLs from
//     it: the newest Rekor API version the config offers (v2, else v1), so
//     the log follows Sigstore's own rollout and is never hard-coded. On 3
//     Dec 2026 the public config still lists only Rekor v1 for writing,
//     though the trusted root already carries the v2 shard for verifying.
//   - Log adds the entry (Rekor v2: a hashedrekord over the DSSE envelope's
//     PAE; Rekor v1: a dsse entry; sigstore-go's own uploads) and an RFC 3161
//     timestamp on the signature, giving a standard Sigstore bundle (v0.3).
//   - Verify checks a bundle: the Rekor inclusion proof and checkpoint (v1:
//     also the signed entry timestamp), the timestamps, and the DSSE
//     signature under the broker's key.
package tlog

import (
	"context"
	"crypto"
	"crypto/ecdsa"
	"encoding/base64"
	"errors"
	"fmt"
	"time"

	protobundle "github.com/sigstore/protobuf-specs/gen/pb-go/bundle/v1"
	protocommon "github.com/sigstore/protobuf-specs/gen/pb-go/common/v1"
	protodsse "github.com/sigstore/protobuf-specs/gen/pb-go/dsse"
	"github.com/sigstore/sigstore-go/pkg/bundle"
	"github.com/sigstore/sigstore-go/pkg/root"
	"github.com/sigstore/sigstore-go/pkg/sign"
	"github.com/sigstore/sigstore-go/pkg/tuf"
	"github.com/sigstore/sigstore-go/pkg/verify"
	"github.com/sigstore/sigstore/pkg/signature"

	"github.com/secure-systems-lab/go-securesystemslib/dsse"
)

// BundleMediaType is the Sigstore bundle version this package writes.
const BundleMediaType = "application/vnd.dev.sigstore.bundle.v0.3+json"

// Sigstore is one Sigstore instance (public or staging), from its TUF repo.
type Sigstore struct {
	Staging      bool
	Trusted      *root.TrustedRoot
	Rekor        string // Rekor base URL to write to ("" when none: ServicesErr)
	RekorVersion uint32 // its major API version (1 or 2)
	TSA          string // RFC 3161 timestamp authority URL ("" if none offered)
	ServicesErr  error  // why no Rekor could be chosen (verifying still works)
}

// Discover reads the instance's TUF repository (cached under cacheDir). It
// fails only when the trusted root cannot be had; a signing config without a
// usable log leaves Rekor empty and says why in ServicesErr.
func Discover(staging bool, cacheDir string) (*Sigstore, error) {
	opts := tuf.DefaultOptions()
	if cacheDir != "" {
		opts = opts.WithCachePath(cacheDir)
	}
	if staging {
		opts = opts.WithRoot(tuf.StagingRoot()).WithRepositoryBaseURL(tuf.StagingMirror)
	}
	c, err := tuf.New(opts)
	if err != nil {
		return nil, fmt.Errorf("sigstore TUF: %w", err)
	}
	s := &Sigstore{Staging: staging}
	if s.Trusted, err = root.GetTrustedRoot(c); err != nil {
		return nil, fmt.Errorf("sigstore trusted root: %w", err)
	}
	sc, err := root.GetSigningConfig(c)
	if err != nil {
		s.ServicesErr = fmt.Errorf("sigstore signing config: %w", err)
		return s, nil
	}
	svc, err := root.SelectService(sc.RekorLogURLs(), []uint32{1, 2}, time.Now())
	if err != nil {
		s.ServicesErr = fmt.Errorf("no Rekor log in the signing config: %w", err)
		return s, nil
	}
	s.Rekor, s.RekorVersion = svc.URL, svc.MajorAPIVersion
	if tsas, err := root.SelectServices(sc.TimestampAuthorityURLs(), sc.TimestampAuthorityURLsConfig(), []uint32{1}, time.Now()); err == nil && len(tsas) > 0 {
		s.TSA = tsas[0].URL
	}
	return s, nil
}

// NewBundle starts a bundle for a DSSE envelope signed by the key whose
// keyid (hint) the envelope names. The bundle's copy of the envelope leaves
// the signature's keyid empty and names the key in the verification
// material's hint instead: the keyid is not signed (DSSE signs only the PAE
// of type and payload), and sigstore-go skips any signature whose keyid is
// not its own SSH-style fingerprint of the key, so a record's RFC 7638 keyid
// there would make every bundle fail with "accepted signatures do not match
// threshold". Payload, type and signature stay byte-identical to the record.
func NewBundle(env *dsse.Envelope) (*protobundle.Bundle, error) {
	if len(env.Signatures) != 1 {
		return nil, errors.New("tlog: one signature expected")
	}
	payload, err := base64.StdEncoding.DecodeString(env.Payload)
	if err != nil {
		return nil, err
	}
	sig, err := base64.StdEncoding.DecodeString(env.Signatures[0].Sig)
	if err != nil {
		return nil, err
	}
	return &protobundle.Bundle{
		MediaType: BundleMediaType,
		VerificationMaterial: &protobundle.VerificationMaterial{
			Content: &protobundle.VerificationMaterial_PublicKey{PublicKey: &protocommon.PublicKeyIdentifier{Hint: env.Signatures[0].KeyID}},
		},
		Content: &protobundle.Bundle_DsseEnvelope{DsseEnvelope: &protodsse.Envelope{
			Payload: payload, PayloadType: env.PayloadType,
			Signatures: []*protodsse.Signature{{Sig: sig}},
		}},
	}, nil
}

// Log timestamps the signature (when the instance offers a TSA) and adds the
// Rekor v2 entry, completing b.
func (s *Sigstore) Log(ctx context.Context, b *protobundle.Bundle, keyPEM []byte) error {
	if s.TSA != "" {
		ts, err := sign.NewTimestampAuthority(&sign.TimestampAuthorityOptions{URL: s.TSA, Timeout: 30 * time.Second, Retries: 2}).
			GetTimestamp(ctx, b.GetDsseEnvelope().GetSignatures()[0].GetSig())
		if err != nil {
			return fmt.Errorf("timestamp: %w", err)
		}
		b.VerificationMaterial.TimestampVerificationData = &protobundle.TimestampVerificationData{
			Rfc3161Timestamps: []*protocommon.RFC3161SignedTimestamp{{SignedTimestamp: ts}},
		}
	}
	if s.Rekor == "" {
		return s.ServicesErr
	}
	r := sign.NewRekor(&sign.RekorOptions{BaseURL: s.Rekor, Version: s.RekorVersion, Timeout: 60 * time.Second, Retries: 2})
	if err := r.GetTransparencyLogEntry(ctx, keyPEM, b); err != nil {
		return fmt.Errorf("rekor: %w", err)
	}
	return nil
}

// Verify checks a bundle under pub (keyid kid): Rekor inclusion, the
// timestamp when there is one, and the DSSE signature.
func (s *Sigstore) Verify(b *bundle.Bundle, kid string, pub *ecdsa.PublicKey) (*verify.VerificationResult, error) {
	v, err := signature.LoadVerifier(pub, crypto.SHA256)
	if err != nil {
		return nil, err
	}
	keys := root.NewTrustedPublicKeyMaterialFromMapping(map[string]*root.ExpiringKey{kid: root.NewExpiringKey(v, time.Time{}, time.Time{})})
	tm := root.TrustedMaterialCollection{s.Trusted, keys}
	vo := []verify.VerifierOption{verify.WithTransparencyLog(1)}
	observed := len(b.GetVerificationMaterial().GetTimestampVerificationData().GetRfc3161Timestamps()) > 0
	for _, e := range b.GetVerificationMaterial().GetTlogEntries() {
		observed = observed || e.GetIntegratedTime() > 0 // Rekor v1
	}
	if observed {
		vo = append(vo, verify.WithObserverTimestamps(1))
	} else {
		vo = append(vo, verify.WithNoObserverTimestamps())
	}
	ver, err := verify.NewVerifier(tm, vo...)
	if err != nil {
		return nil, err
	}
	return ver.Verify(b, verify.NewPolicy(verify.WithoutArtifactUnsafe(), verify.WithKey()))
}
