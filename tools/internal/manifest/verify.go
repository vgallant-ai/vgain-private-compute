package manifest

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/sigstore/sigstore-go/pkg/bundle"
	"github.com/sigstore/sigstore-go/pkg/fulcio/certificate"
	"github.com/sigstore/sigstore-go/pkg/root"
	"github.com/sigstore/sigstore-go/pkg/verify"

	"github.com/vgallant-ai/vgain-private-compute/internal/record"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee"
)

// Signer is the CI job whose keyless signature a release manifest must
// carry: its Fulcio certificate's identity (SAN) and OIDC issuer, the values
// cosign verify-blob takes as --certificate-identity and
// --certificate-oidc-issuer, plus the runner the job ran on. Releases are
// signed by GitHub Actions: GitHubSigner gives the identity of the release
// workflow on the default branch.
type Signer struct {
	Identity string
	Issuer   string
	// RunnerEnvironment is the Fulcio runner-environment extension
	// (OID 1.3.6.1.4.1.57264.1.11) the certificate must carry; empty
	// checks nothing. For GitHub it must be GitHubHosted: a self-hosted
	// runner is a machine the operator controls, so its signature would
	// prove no more than the operator's own.
	RunnerEnvironment string
}

const (
	// GitHubIssuer is the OIDC issuer of GitHub Actions jobs.
	GitHubIssuer = "https://token.actions.githubusercontent.com"
	// GitHubHosted is the runner environment of GitHub's own runners.
	GitHubHosted = "github-hosted"
	// ReleaseWorkflow is the workflow that signs release manifests.
	ReleaseWorkflow = ".github/workflows/release-manifests.yml"
	// ReleaseRef is the ref it signs from: the protected default branch.
	ReleaseRef = "refs/heads/main"
)

// GitHubSigner is the release workflow of repo
// ("https://github.com/vgallant-ai/vgain-private-compute") on ReleaseRef, run on a
// GitHub-hosted runner. Its identity is what cosign verify-blob takes as
// --certificate-identity "<repo>/.github/workflows/release-manifests.yml@refs/heads/main".
func GitHubSigner(repo string) Signer {
	return Signer{Identity: strings.TrimSuffix(repo, "/") + "/" + ReleaseWorkflow + "@" + ReleaseRef, Issuer: GitHubIssuer, RunnerEnvironment: GitHubHosted}
}

// Verifier checks release manifests signed by one Signer.
type Verifier struct {
	Signer Signer
	v      *verify.Verifier
	id     verify.CertificateIdentity
}

// NewVerifier checks signatures as cosign verify-blob does against tm (the
// public Sigstore trusted root): a Fulcio certificate for s with an embedded
// SCT, a transparency-log entry, and a signing time observed by the log or a
// timestamp authority inside the certificate's validity.
func NewVerifier(tm root.TrustedMaterial, s Signer) (*Verifier, error) {
	if s.Issuer == GitHubIssuer && s.RunnerEnvironment != GitHubHosted {
		return nil, errors.New("manifest signer: a GitHub Actions signer must require a GitHub-hosted runner")
	}
	return NewVerifierWithOptions(tm, s, verify.WithSignedCertificateTimestamps(1), verify.WithTransparencyLog(1), verify.WithObserverTimestamps(1))
}

// NewVerifierWithOptions is NewVerifier with the caller's verifier options
// in place of cosign's. Tests use it: sigstore-go's virtual Sigstore
// (pkg/testing/ca) has no CT log, so its certificates carry no SCT.
func NewVerifierWithOptions(tm root.TrustedMaterial, s Signer, opts ...verify.VerifierOption) (*Verifier, error) {
	if s.Identity == "" || s.Issuer == "" {
		return nil, errors.New("manifest signer: both the identity and the OIDC issuer are required")
	}
	san, err := verify.NewSANMatcher(s.Identity, "")
	if err != nil {
		return nil, err
	}
	iss, err := verify.NewIssuerMatcher(s.Issuer, "")
	if err != nil {
		return nil, err
	}
	id, err := verify.NewCertificateIdentity(san, iss, certificate.Extensions{RunnerEnvironment: s.RunnerEnvironment})
	if err != nil {
		return nil, err
	}
	v, err := verify.NewVerifier(tm, opts...)
	if err != nil {
		return nil, err
	}
	return &Verifier{Signer: s, v: v, id: id}, nil
}

// Verify checks a manifest's Sigstore bundle (cosign sign-blob
// --new-bundle-format) over the manifest's exact bytes, then the manifest.
func (v *Verifier) Verify(manifest, bundleJSON []byte) (*Predicate, error) {
	var b bundle.Bundle
	if err := b.UnmarshalJSON(bundleJSON); err != nil {
		return nil, fmt.Errorf("manifest bundle: %w", err)
	}
	return v.VerifyEntity(manifest, &b)
}

// VerifyEntity is Verify for an already parsed signed entity.
func (v *Verifier) VerifyEntity(manifest []byte, e verify.SignedEntity) (*Predicate, error) {
	pol := verify.NewPolicy(verify.WithArtifact(bytes.NewReader(manifest)), verify.WithCertificateIdentity(v.id))
	if _, err := v.v.Verify(e, pol); err != nil {
		return nil, fmt.Errorf("manifest signature (want %s from %s%s): %w", v.Signer.Identity, v.Signer.Issuer, runnerNote(v.Signer.RunnerEnvironment), err)
	}
	return Parse(manifest)
}

// Parse reads a manifest and checks that it is internally consistent: one
// image subject and one initdata subject whose SHA-384 is the MRCONFIGID,
// measurements a quote can carry (no DEBUG), and a broker's appraisal.
// It does not check a signature (Verifier does).
func Parse(manifest []byte) (*Predicate, error) {
	var st record.Statement
	if err := strictJSON(manifest, &st); err != nil {
		return nil, fmt.Errorf("manifest: %w", err)
	}
	if st.Type != record.StatementType || st.PredicateType != PredicateType {
		return nil, fmt.Errorf("manifest: statement %q / predicate %q is not a release manifest", st.Type, st.PredicateType)
	}
	var p Predicate
	if err := strictJSON(st.Predicate, &p); err != nil {
		return nil, fmt.Errorf("manifest predicate: %w", err)
	}
	if !releaseName.MatchString(p.Release) {
		return nil, fmt.Errorf("manifest: release name %q", p.Release)
	}
	if err := p.TD.check(); err != nil {
		return nil, fmt.Errorf("manifest %s: %w", p.Release, err)
	}
	if p.Initdata.SHA384 != p.TD.MRConfigID {
		return nil, fmt.Errorf("manifest %s: MRCONFIGID is not the initdata's SHA-384", p.Release)
	}
	subjects := 2
	if p.Kind == "trustee" {
		subjects = 3 // and the Attestation Service image
	}
	if len(st.Subject) != subjects || len(st.Subject[0].Digest) != 1 || !isHex(st.Subject[0].Digest["sha256"], 64) ||
		st.Subject[1].Name != "initdata:"+p.Release || len(st.Subject[1].Digest) != 1 || st.Subject[1].Digest["sha384"] != p.TD.MRConfigID ||
		(subjects == 3 && (len(st.Subject[2].Digest) != 1 || !isHex(st.Subject[2].Digest["sha256"], 64))) {
		return nil, fmt.Errorf("manifest %s: subjects are not the image(s) and the initdata", p.Release)
	}
	switch p.Kind {
	case "replica":
		if p.Appraisal != nil {
			return nil, fmt.Errorf("manifest %s: a replica has no appraisal", p.Release)
		}
		if s := p.Software; s != nil && (!isHex(s.VerityRoot, 64) || s.HashOffset <= 0 || !strings.Contains(s.BaseImage, "@sha256:")) {
			return nil, fmt.Errorf("manifest %s: software disk %+v", p.Release, *s)
		}
	case "broker":
		// accepted_trustee is empty in a broker release from before Trustee
		// had its own enclave; its records then name no Trustee enclave.
		if p.Appraisal == nil || len(p.Appraisal.Accepted) == 0 || len(p.Appraisal.Checkers) == 0 {
			return nil, fmt.Errorf("manifest %s: a broker must name the releases it accepts and its checkers", p.Release)
		}
	case "trustee":
		if p.Appraisal != nil || len(p.ModelDisks) != 0 || p.Software != nil || len(p.Containers) != 3 { // pause, the Attestation Service, the front
			return nil, fmt.Errorf("manifest %s: a Trustee release runs the Attestation Service and its front and nothing else", p.Release)
		}
	default:
		return nil, fmt.Errorf("manifest %s: kind %q", p.Release, p.Kind)
	}
	return &p, nil
}

// Measures reports whether a quote's measurements are this release's.
func (p *Predicate) Measures(m trustee.Accepted) bool { return p.TD.Accepted() == m }

// AcceptedRelease names the replica release a broker manifest accepts with
// measurements m ("" with an error when it accepts none, or one not
// committed under releases/, which then has no manifest of its own).
func (p *Predicate) AcceptedRelease(m trustee.Accepted) (string, error) {
	if p.Kind != "broker" || p.Appraisal == nil {
		return "", fmt.Errorf("%s is not a broker release", p.Release)
	}
	i := slices.IndexFunc(p.Appraisal.Accepted, func(a AcceptedRelease) bool { return a.Accepted == m })
	switch {
	case i < 0:
		return "", fmt.Errorf("broker release %s's signed manifest does not accept these measurements", p.Release)
	case p.Appraisal.Accepted[i].Release == "":
		return "", fmt.Errorf("broker release %s accepts these measurements, but as no committed replica release", p.Release)
	}
	return p.Appraisal.Accepted[i].Release, nil
}

// AcceptedTrusteeRelease names the Trustee release a broker manifest
// accepts with measurements m, as AcceptedRelease does for replicas.
func (p *Predicate) AcceptedTrusteeRelease(m trustee.Accepted) (string, error) {
	if p.Kind != "broker" || p.Appraisal == nil {
		return "", fmt.Errorf("%s is not a broker release", p.Release)
	}
	i := slices.IndexFunc(p.Appraisal.AcceptedTrustee, func(a AcceptedRelease) bool { return a.Accepted == m })
	switch {
	case i < 0:
		return "", fmt.Errorf("broker release %s's signed manifest does not accept this Trustee enclave", p.Release)
	case p.Appraisal.AcceptedTrustee[i].Release == "":
		return "", fmt.Errorf("broker release %s accepts this Trustee enclave, but as no committed Trustee release", p.Release)
	}
	return p.Appraisal.AcceptedTrustee[i].Release, nil
}

func strictJSON(b []byte, v any) error {
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return err
	}
	if dec.More() {
		return errors.New("trailing data")
	}
	return nil
}

func runnerNote(env string) string {
	if env == "" {
		return ""
	}
	return " on a " + env + " runner"
}
