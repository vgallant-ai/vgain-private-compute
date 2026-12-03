package manifest

import (
	"testing"

	"github.com/sigstore/sigstore-go/pkg/fulcio/certificate"
	"github.com/sigstore/sigstore-go/pkg/testing/ca"
)

// The virtual Sigstore cannot put a runner-environment extension in its
// certificates, so the runner rule is checked on certificate summaries:
// the same CertificateIdentity the policy applies to each bundle.
func TestGitHubSignerRequiresGitHubHostedRunner(t *testing.T) {
	vs, err := ca.NewVirtualSigstore()
	if err != nil {
		t.Fatal(err)
	}
	s := GitHubSigner("https://github.com/vgallant-ai/vgain-private-compute/")
	if want := "https://github.com/vgallant-ai/vgain-private-compute/.github/workflows/release-manifests.yml@refs/heads/main"; s.Identity != want {
		t.Fatalf("identity %q, want %q", s.Identity, want)
	}
	v, err := NewVerifier(vs, s)
	if err != nil {
		t.Fatal(err)
	}
	cert := func(san, issuer, runner string) certificate.Summary {
		return certificate.Summary{SubjectAlternativeName: san, Extensions: certificate.Extensions{Issuer: issuer, RunnerEnvironment: runner}}
	}
	if err := v.id.Verify(cert(s.Identity, GitHubIssuer, GitHubHosted)); err != nil {
		t.Fatalf("release workflow on a GitHub-hosted runner: %v", err)
	}
	for name, c := range map[string]certificate.Summary{
		"self-hosted runner":         cert(s.Identity, GitHubIssuer, "self-hosted"),
		"no runner extension":        cert(s.Identity, GitHubIssuer, ""),
		"another workflow":           cert("https://github.com/vgallant-ai/vgain-private-compute/.github/workflows/other.yml@refs/heads/main", GitHubIssuer, GitHubHosted),
		"a tag, not the main branch": cert("https://github.com/vgallant-ai/vgain-private-compute/.github/workflows/release-manifests.yml@refs/tags/v1", GitHubIssuer, GitHubHosted),
		"a fork":                     cert("https://github.com/someone/vgain-private-compute/.github/workflows/release-manifests.yml@refs/heads/main", GitHubIssuer, GitHubHosted),
		"another issuer":             cert(s.Identity, "https://gitlab.com", GitHubHosted),
	} {
		if err := v.id.Verify(c); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if _, err := NewVerifier(vs, Signer{Identity: s.Identity, Issuer: GitHubIssuer}); err == nil {
		t.Error("a GitHub signer that does not require a GitHub-hosted runner was accepted")
	}
}
