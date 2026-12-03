package manifest

import (
	"bytes"
	"strings"
	"testing"

	"github.com/sigstore/sigstore-go/pkg/root"
	"github.com/sigstore/sigstore-go/pkg/testing/ca"
	"github.com/sigstore/sigstore-go/pkg/verify"
)

const (
	ciIdentity = "https://github.com/vgallant-ai/vgain-private-compute/.github/workflows/release-manifests.yml@refs/heads/main"
	ciIssuer   = "https://token.actions.githubusercontent.com"
)

// testVerifier is NewVerifier without the SCT requirement: the virtual
// Sigstore's Fulcio embeds no SCT. Everything else is as in production.
func testVerifier(t *testing.T, tm root.TrustedMaterial, s Signer) *Verifier {
	t.Helper()
	v, err := NewVerifierWithOptions(tm, s, verify.WithTransparencyLog(1), verify.WithObserverTimestamps(1))
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func signed(t *testing.T, vs *ca.VirtualSigstore, identity, issuer string, b []byte) *ca.TestEntity {
	t.Helper()
	e, err := vs.Sign(identity, issuer, b)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func TestVerifySignedManifests(t *testing.T) {
	repo := repoRoot(t)
	vs, err := ca.NewVirtualSigstore()
	if err != nil {
		t.Fatal(err)
	}
	v := testVerifier(t, vs, Signer{Identity: ciIdentity, Issuer: ciIssuer})
	rep, bro := readRel(t, repo, replicaRel), readRel(t, repo, brokerRel)
	_, rb := predicate(t, Options{Repo: repo}, rep)
	_, bb := predicate(t, Options{Repo: repo}, bro)

	rp, err := v.VerifyEntity(rb, signed(t, vs, ciIdentity, ciIssuer, rb))
	if err != nil {
		t.Fatal(err)
	}
	bp, err := v.VerifyEntity(bb, signed(t, vs, ciIdentity, ciIssuer, bb))
	if err != nil {
		t.Fatal(err)
	}
	// The chain the auditor walks: broker → the replica release it accepts.
	if !bp.Measures(bro.TD.Accepted()) || !rp.Measures(rep.TD.Accepted()) {
		t.Fatal("manifests do not carry their releases' measurements")
	}
	got, err := bp.AcceptedRelease(rep.TD.Accepted())
	if err != nil || got != replicaRel {
		t.Fatalf("broker accepts %q, %v", got, err)
	}
	if got, err := bp.AcceptedRelease(readRel(t, repo, nextRel).TD.Accepted()); err != nil || got != nextRel {
		t.Fatalf("broker accepts %q, %v", got, err)
	}
	other := rep.TD.Accepted()
	other.RTMR2 = strings.Repeat("0", 96)
	if _, err := bp.AcceptedRelease(other); err == nil {
		t.Fatal("broker accepts measurements it does not name")
	}
	if _, err := rp.AcceptedRelease(rep.TD.Accepted()); err == nil {
		t.Fatal("a replica manifest accepted a slot")
	}

	refuse := func(name string, m []byte, e verify.SignedEntity, v *Verifier, want string) {
		t.Run(name, func(t *testing.T) {
			_, err := v.VerifyEntity(m, e)
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("got %v, want an error containing %q", err, want)
			}
		})
	}
	sig := "manifest signature"
	refuse("another project's pipeline", bb, signed(t, vs, "https://github.com/someone/fork/.github/workflows/release-manifests.yml@refs/heads/main", ciIssuer, bb), v, sig)
	refuse("another branch", bb, signed(t, vs, "https://github.com/vgallant-ai/vgain-private-compute/.github/workflows/release-manifests.yml@refs/heads/dev", ciIssuer, bb), v, sig)
	refuse("another OIDC issuer", bb, signed(t, vs, ciIdentity, "https://gitlab.com", bb), v, sig)
	tampered := bytes.Replace(bb, []byte(rep.TD.RTMR2), []byte(strings.Repeat("0", 96)), 1)
	refuse("accepted list changed after signing", tampered, signed(t, vs, ciIdentity, ciIssuer, bb), v, sig)
	other2, err := ca.NewVirtualSigstore()
	if err != nil {
		t.Fatal(err)
	}
	refuse("a Sigstore we do not trust", bb, signed(t, other2, ciIdentity, ciIssuer, bb), v, sig)

	// Properly signed, but not a well-formed manifest.
	bad := func(name, old, new, want string) {
		m := bytes.Replace(bb, []byte(old), []byte(new), 1)
		if bytes.Equal(m, bb) {
			t.Fatalf("%s: %q not in the manifest", name, old)
		}
		refuse(name, m, signed(t, vs, ciIdentity, ciIssuer, m), v, want)
	}
	bad("another predicate type", PredicateType, PredicateType+"x", "is not a release manifest")
	bad("unknown field", `"kind": "broker"`, `"kind": "broker", "note": "x"`, "unknown field")
	bad("initdata subject not the MRCONFIGID", `"sha384": "`+bro.TD.MRConfigID, `"sha384": "`+strings.Repeat("1", 96), "subjects are not")
	bad("debug TD", `"td_attributes": "0000001000000000"`, `"td_attributes": "0100001000000000"`, "DEBUG")
	bad("release name with a path", `"release": "`+brokerRel, `"release": "../`+brokerRel, "release name")

	if _, err := NewVerifier(vs, Signer{Identity: ciIdentity}); err == nil {
		t.Fatal("a verifier without an issuer")
	}
}
