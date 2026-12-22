package manifest

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

const (
	replicaRel = "vpc-2026.12.19-1"
	nextRel    = "vpc-2026.12.21-1" // recorded with brokerRel before it is deployed
	brokerRel  = "vpcb-2026.12.21-1"
	trusteeRel = "vpct-2026.12.03-4"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	r, err := filepath.Abs(filepath.Join("..", "..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(r, "releases", replicaRel, "release.json")); err != nil {
		t.Skipf("committed releases not found: %v", err)
	}
	return r
}

func readRel(t *testing.T, repo, name string) *Release {
	t.Helper()
	r, err := ReadRelease(filepath.Join(repo, "releases", name, "release.json"))
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func predicate(t *testing.T, o Options, r *Release) (*Predicate, []byte) {
	t.Helper()
	st, p, err := Build(o, r)
	if err != nil {
		t.Fatal(err)
	}
	b, err := Marshal(st)
	if err != nil {
		t.Fatal(err)
	}
	return p, b
}

func TestCommittedReleases(t *testing.T) {
	repo := repoRoot(t)
	o := Options{Repo: repo}

	rep := readRel(t, repo, replicaRel)
	p, b := predicate(t, o, rep)
	if p.Initdata.SHA384 != rep.TD.MRConfigID || p.TD.MRConfigID != rep.TD.MRConfigID {
		t.Fatalf("MRCONFIGID %s, initdata %s", p.TD.MRConfigID, p.Initdata.SHA384)
	}
	if len(p.ModelDisks) != 1 || p.ModelDisks[0].Role != "main" {
		t.Fatalf("model disks %+v", p.ModelDisks)
	}
	for _, d := range p.ModelDisks {
		if d.Repo == "" || len(d.Commit) != 40 {
			t.Fatalf("model disk %s names no source: %+v", d.Role, d)
		}
	}
	if bytes.Contains(b, []byte(".vgallant.ai:")) {
		t.Fatal("the private registry host is in the manifest")
	}
	if p.Runtime.RuntimeClass != "kata-qemu-nvidia-gpu-tdx" || p.Runtime.GPUs != "1" {
		t.Fatalf("runtime %+v", p.Runtime)
	}
	var st struct {
		Subject []struct {
			Name   string
			Digest map[string]string
		}
	}
	if err := json.Unmarshal(b, &st); err != nil {
		t.Fatal(err)
	}
	if len(st.Subject) != 2 || st.Subject[0].Name != "ghcr.io/vgallant-ai/vpc-replica" || st.Subject[1].Digest["sha384"] != rep.TD.MRConfigID {
		t.Fatalf("subjects %+v", st.Subject)
	}
	if p.Software == nil {
		t.Fatalf("%s has a software disk", replicaRel)
	}
	// The same inputs give the same bytes (what a verifier relies on).
	if _, b2 := predicate(t, o, rep); !bytes.Equal(b, b2) {
		t.Fatal("two builds differ")
	}

	// From vpc-2026.12.06-1 the software is on its own dm-verity disk, which
	// the manifest names with the base image it is built from. vpc-2026.12.21-1
	// serves another model from another vLLM image, so it names another base
	// and another disk than vpc-2026.12.19-1, and a second model disk for the
	// drafter.
	np, _ := predicate(t, o, readRel(t, repo, nextRel))
	if sw := np.Software; sw == nil || len(sw.VerityRoot) != 64 || sw.HashOffset%4096 != 0 ||
		!strings.HasPrefix(sw.BaseImage, "docker.io/vllm/vllm-openai@sha256:") || sw.VerityRoot == p.Software.VerityRoot || sw.BaseImage == p.Software.BaseImage {
		t.Fatalf("software disk %+v", np.Software)
	}
	if len(np.ModelDisks) != 2 || np.ModelDisks[0].Role != "draft" || np.ModelDisks[1].Role != "main" {
		t.Fatalf("model disks %+v", np.ModelDisks)
	}
	for _, d := range np.ModelDisks {
		if d.Repo == "" || len(d.Commit) != 40 {
			t.Fatalf("model disk %s names no source: %+v", d.Role, d)
		}
	}

	bro := readRel(t, repo, brokerRel)
	bp, _ := predicate(t, o, bro)
	a := bp.Appraisal
	next := readRel(t, repo, nextRel)
	if a == nil || len(a.Accepted) != 2 || a.Accepted[0].Release != replicaRel || a.Accepted[0].Accepted != rep.TD.Accepted() ||
		a.Accepted[1].Release != nextRel || a.Accepted[1].Accepted != next.TD.Accepted() {
		t.Fatalf("accepted %+v", a)
	}
	if len(a.Checkers) != 3 || len(a.GPU.NRASAffirmed) == 0 || len(a.GPU.NRASValidChains) == 0 {
		t.Fatalf("appraisal %+v", a)
	}
	if !strings.HasPrefix(a.TDX.GoTDXGuest, "github.com/google/go-tdx-guest v") || !strings.Contains(a.Checkers[2].Where, "@sha256:") {
		t.Fatalf("pins %q / %q", a.TDX.GoTDXGuest, a.Checkers[2].Where)
	}
	if bp.Containers[1].Env["VPC_ACME_DIRECTORY"] != "https://acme-v02.api.letsencrypt.org/directory" {
		t.Fatalf("broker env %v", bp.Containers[1].Env)
	}

	// The broker attests the Trustee enclave before each appraisal; the
	// release it accepts is the committed one, and that release builds
	// (pause, the Attestation Service and the front).
	tru := readRel(t, repo, trusteeRel)
	if len(a.AcceptedTrustee) != 1 || a.AcceptedTrustee[0].Release != trusteeRel || a.AcceptedTrustee[0].Accepted != tru.TD.Accepted() {
		t.Fatalf("accepted Trustee %+v", a.AcceptedTrustee)
	}
	tp, tb := predicate(t, o, tru)
	if tp.Kind != "trustee" || tp.Initdata.SHA384 != tru.TD.MRConfigID || len(tp.Containers) != 3 || tp.Containers[0].Env != nil {
		t.Fatalf("Trustee manifest %+v", tp)
	}
	if bytes.Contains(tb, []byte(".vgallant.ai:")) {
		t.Fatal("the private registry host is in the Trustee manifest")
	}
	// What the generator writes, the verifier (auditor, customers) reads.
	for _, r := range []*Release{rep, bro, tru} {
		_, b := predicate(t, o, r)
		if _, err := Parse(b); err != nil {
			t.Fatalf("%s: %v", r.Release, err)
		}
	}
}

// fakeRepo copies a release's inputs into a scratch tree (no git: replica
// manifests do not consult it).
func fakeRepo(t *testing.T, repo string, r *Release) string {
	t.Helper()
	d := t.TempDir()
	for _, f := range []string{"deploy/models.json"} {
		cp(t, filepath.Join(repo, f), filepath.Join(d, f))
	}
	src := filepath.Join(repo, r.Deploy)
	es, err := os.ReadDir(src)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range es {
		if !e.IsDir() {
			cp(t, filepath.Join(src, e.Name()), filepath.Join(d, r.Deploy, e.Name()))
		}
	}
	return d
}

func cp(t *testing.T, from, to string) {
	t.Helper()
	b, err := os.ReadFile(from)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(to), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(to, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

func edit(t *testing.T, path, old, new string) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(b, []byte(old)) {
		t.Fatalf("%s: %q not found", path, old)
	}
	if err := os.WriteFile(path, bytes.Replace(b, []byte(old), []byte(new), 1), 0o644); err != nil {
		t.Fatal(err)
	}
}

func wantErr(t *testing.T, o Options, r *Release, sub string) {
	t.Helper()
	_, _, err := Build(o, r)
	if err == nil || !strings.Contains(err.Error(), sub) {
		t.Fatalf("got %v, want an error containing %q", err, sub)
	}
}

func TestRefusals(t *testing.T) {
	repo := repoRoot(t)
	rep := readRel(t, repo, replicaRel)
	commit := strings.Repeat("a", 40)

	t.Run("initdata changed after deploy", func(t *testing.T) {
		d := fakeRepo(t, repo, rep)
		edit(t, filepath.Join(d, rep.Deploy, "initdata.measured.toml"), "VPC_SLOTS=r00,r01", "VPC_SLOTS=r00,r09")
		wantErr(t, Options{Repo: d, Commit: commit}, rep, "the deployed initdata is not initdata.measured.toml")
	})
	t.Run("release.json names another MRCONFIGID", func(t *testing.T) {
		d := fakeRepo(t, repo, rep)
		r := *rep
		r.TD.MRConfigID = strings.Repeat("0", 96)
		wantErr(t, Options{Repo: d, Commit: commit}, &r, "is not the initdata's SHA-384")
	})
	t.Run("model disk not the measured one", func(t *testing.T) {
		d := fakeRepo(t, repo, rep)
		edit(t, filepath.Join(d, "deploy", "models.json"), `"fingerprint": "e3cb`, `"fingerprint": "f3cb`) // the main disk of replicaRel
		wantErr(t, Options{Repo: d, Commit: commit}, rep, "does not match the measured root")
	})
	t.Run("release named in the wrong place", func(t *testing.T) {
		d := fakeRepo(t, repo, rep)
		r := *rep
		r.Release = "vpc-other"
		wantErr(t, Options{Repo: d, Commit: commit}, &r, "the measured VPC_RELEASE")
	})
	t.Run("debug TD", func(t *testing.T) {
		d := t.TempDir()
		b, _ := os.ReadFile(filepath.Join(repo, "releases", replicaRel, "release.json"))
		p := filepath.Join(d, "release.json")
		os.WriteFile(p, bytes.Replace(b, []byte(`"td_attributes": "0000001000000000"`), []byte(`"td_attributes": "0100001000000000"`), 1), 0o644)
		if _, err := ReadRelease(p); err == nil || !strings.Contains(err.Error(), "DEBUG") {
			t.Fatalf("got %v", err)
		}
	})
	t.Run("broker rules differ from the image", func(t *testing.T) {
		if err := exec.Command("git", "-C", repo, "rev-parse", "HEAD").Run(); err != nil {
			t.Skip("no git history")
		}
		// A clone with one more commit that changes the appraisal code. The
		// working tree keeps the image's code, so only the commit the
		// manifest names differs from the image's.
		d := t.TempDir()
		if out, err := exec.Command("git", "clone", "-q", "--no-hardlinks", repo, d).CombinedOutput(); err != nil {
			t.Fatalf("clone: %v %s", err, out)
		}
		gitIn := func(args ...string) string {
			t.Helper()
			out, err := exec.Command("git", append([]string{"-C", d}, args...)...).CombinedOutput()
			if err != nil {
				t.Fatalf("git %v: %v %s", args, err, out)
			}
			return strings.TrimSpace(string(out))
		}
		f := filepath.Join(d, "internal", "appraise", "zz_changed.go")
		if err := os.WriteFile(f, []byte("package appraise\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		gitIn("add", "internal/appraise/zz_changed.go")
		gitIn("-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-q", "-m", "change the rules")
		changed := gitIn("rev-parse", "HEAD")
		if err := os.Remove(f); err != nil {
			t.Fatal(err)
		}
		wantErr(t, Options{Repo: d, Commit: changed}, readRel(t, d, brokerRel), "differs between the image's commit")
	})
}

func TestPublicRef(t *testing.T) {
	for in, want := range map[string]string{
		"registry.example.vgallant.ai:5000/vpc/replica@sha256:ab": "vpc/replica@sha256:ab",
		"registry.k8s.io/pause:3.10.1":                            "registry.k8s.io/pause:3.10.1",
		"ghcr.io/vgallant.ai/x@sha256:ab":                         "ghcr.io/vgallant.ai/x@sha256:ab",
	} {
		if got := publicRef(in); got != want {
			t.Errorf("publicRef(%q) = %q, want %q", in, got, want)
		}
	}
}
