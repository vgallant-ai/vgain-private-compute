// Package manifest builds a release manifest: the
// reference values a verifier compares an enclave's quote with, as an in-toto
// Statement v1. GitHub Actions builds it on the release commit and signs it
// keylessly (Fulcio, Rekor), so the values sit in a public log under the
// pipeline's identity rather than the operator's machine.
//
// What can be recomputed from the source tree is recomputed:
//
//   - the initdata document the deploy step measured, checked against the
//     annotation in the deployed pod spec: its SHA-384 is the enclave's
//     MRCONFIGID;
//   - from the agent policy inside it: each container's image digest,
//     command and measured VPC_* environment (key-list signer, accepted
//     replica releases, ACME directory, model-disk dm-verity roots);
//   - from the pod spec: the Kata runtime class, TD sizing and kernel
//     command line (they shape RTMR0-2);
//   - the model disks' rebuild inputs (deploy/models.json), checked against
//     the dm-verity roots the policy pins.
//
// MRTD and RTMR0-2 are not rebuilt from source yet: they come from the
// committed release.json, read from a verified quote of the release, and the
// manifest says so (td.source).
//
// A broker release also states the rules its appraisal enforces. Build
// refuses when the code that enforces them differs from the image's source
// commit, so the rules stated are the rules running.
//
// A Trustee release is one enclave with two containers: the
// upstream Trustee Attestation Service, pinned by digest to the image
// deploy/mkdeploy.py names, and the vpc-trustee front (the workload, which
// carries VPC_RELEASE).
package manifest

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"crypto/sha512"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"

	"go.yaml.in/yaml/v3"

	"github.com/vgallant-ai/vgain-private-compute/internal/record"
	"github.com/vgallant-ai/vgain-private-compute/internal/tdxq"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee"
)

// PredicateType names this manifest format.
const PredicateType = "https://vgallant.ai/vgain-private-compute/release-manifest/v1"

// RulePaths is the code a broker's appraisal rules live in (repo-relative).
// A broker manifest is refused when any of it differs from the image's
// source commit.
var RulePaths = []string{
	"internal/appraise", "internal/evidence", "internal/nras", "internal/tdxq",
	"internal/tlsid", "internal/trustee", "go.mod", "go.sum",
}

// Release is releases/<release>/release.json, committed when a release is
// deployed.
type Release struct {
	Release      string `json:"release"`
	Kind         string `json:"kind"`          // "replica", "broker" or "trustee"
	Deploy       string `json:"deploy"`        // deploy output directory, repo-relative
	SourceCommit string `json:"source_commit"` // the image's /opt/vpc/SOURCE_COMMIT
	TD           TD     `json:"td"`
}

// TD is the measurements a quote of this release carries.
type TD struct {
	MRTD         string `json:"mr_td"`
	MRConfigID   string `json:"mr_config_id"`
	RTMR0        string `json:"rtmr_0"`
	RTMR1        string `json:"rtmr_1"`
	RTMR2        string `json:"rtmr_2"`
	TDAttributes string `json:"td_attributes"` // as the quote carries them (8 bytes, hex)
	Source       string `json:"source"`        // how MRTD and RTMR0-2 were obtained
}

// Accepted is the entry brokers and Trustee compare with.
func (t TD) Accepted() trustee.Accepted {
	return trustee.Accepted{MRTD: t.MRTD, MRConfigID: t.MRConfigID, RTMR0: t.RTMR0, RTMR1: t.RTMR1, RTMR2: t.RTMR2}
}

// Predicate is the manifest.
type Predicate struct {
	Release    string        `json:"release"`
	Kind       string        `json:"kind"`
	Source     Source        `json:"source"`
	TD         TD            `json:"td"`
	Initdata   Initdata      `json:"initdata"`
	Runtime    Runtime       `json:"runtime"`
	Containers []Container   `json:"containers"`
	ModelDisks []ModelDisk   `json:"model_disks,omitempty"`
	Software   *SoftwareDisk `json:"software_disk,omitempty"`
	Appraisal  *Appraisal    `json:"appraisal,omitempty"`
}

// Source is where the manifest and the image came from.
type Source struct {
	Repository  string `json:"repository,omitempty"`
	Commit      string `json:"commit"`              // the commit this manifest was built from
	ImageCommit string `json:"image_source_commit"` // the commit the image was built from
}

// Initdata is the Kata initdata document; its SHA-384 is MRCONFIGID.
type Initdata struct {
	Path      string `json:"path"`
	Algorithm string `json:"algorithm"`
	SHA384    string `json:"sha384"`
	SHA256    string `json:"sha256"`
}

// Runtime is the Kata runtime the pod asks for.
type Runtime struct {
	RuntimeClass string            `json:"runtime_class"`
	Annotations  map[string]string `json:"kata_annotations"`
	MemoryLimit  string            `json:"memory_limit,omitempty"`
	GPUs         string            `json:"gpus,omitempty"`
}

// Container is one container the agent policy admits.
type Container struct {
	Image string            `json:"image"` // repository path and digest (the private registry host is left out)
	Args  []string          `json:"args"`
	Env   map[string]string `json:"measured_env,omitempty"` // VPC_* literal values
}

// ModelDisk is one dm-verity model disk and how to rebuild it: the weights'
// source (Hugging Face repository and commit), the Modelwrap release that
// packs it, and the fingerprint the rebuild must give. Build checks each
// fingerprint against the measured root.
type ModelDisk struct {
	Role            string `json:"role"`
	Repo            string `json:"hf_repo"`
	Commit          string `json:"hf_commit"`
	Modelwrap       string `json:"modelwrap_version"`
	ModelwrapSHA256 string `json:"modelwrap_sha256"`
	PackSchema      string `json:"pack_schema"`
	Fingerprint     string `json:"fingerprint"`
	VerityRoot      string `json:"verity_root_sha256"`
	HashOffset      int64  `json:"verity_hash_offset"`
	SizeBytes       int64  `json:"size_bytes"`
}

// SoftwareDisk is the replica's dm-verity software disk, mounted at
// /usr/local: the vLLM image's /usr/local with the reviewed patches, built by
// image/build-software.sh at the image's source commit from the base image
// named here. A rebuild must give the measured root (VPC_SW_ROOTHASH).
type SoftwareDisk struct {
	BaseImage  string `json:"base_image"`
	Build      string `json:"build"`
	VerityRoot string `json:"verity_root_sha256"`
	HashOffset int64  `json:"verity_hash_offset"`
}

// Appraisal is what a broker release requires before it certifies a slot.
type Appraisal struct {
	Accepted        []AcceptedRelease `json:"accepted_replicas"`
	AcceptedTrustee []AcceptedRelease `json:"accepted_trustee"` // Trustee enclave releases, attested before each appraisal
	Checkers        []Checker         `json:"checkers"`         // every one must pass
	TDX             TDXRules          `json:"tdx"`
	GPU             GPURules          `json:"gpu"`
	Binding         string            `json:"binding"`
}

// Checker is one independent verdict the broker requires.
type Checker struct {
	Name  string `json:"name"`
	Where string `json:"where"`
	What  string `json:"what"`
}

// AcceptedRelease is one replica (or Trustee) release the broker accepts.
type AcceptedRelease struct {
	Release string `json:"release,omitempty"` // from releases/, when committed there
	trustee.Accepted
}

// TDXRules is the CPU side.
type TDXRules struct {
	TCBStatus        []string `json:"tcb_status"`
	TCBEvaluationMin int      `json:"tcb_evaluation_min"` // Intel TCB evaluation data number
	DebugAllowed     bool     `json:"debug_allowed"`
	Collateral       string   `json:"collateral"`
	GoTDXGuest       string   `json:"go_tdx_guest"`
	Measurements     string   `json:"measurements"`
	TrusteeCPUPolicy string   `json:"trustee_cpu_policy_sha256"`
}

// GPURules is the GPU side.
type GPURules struct {
	NRASAffirmed     []string `json:"nras_claims_true"`
	NRASValidChains  []string `json:"nras_cert_chains_valid"`
	DriverVersions   string   `json:"driver_versions"`
	TrusteeGPUPolicy string   `json:"trustee_gpu_policy_sha256"`
}

// Models is deploy/models.json: every model disk a recorded replica release
// uses, each with its role (the VPC_<ROLE>_ROOTHASH it is pinned by). A
// release's disks are the entries whose fingerprints match the roots its
// policy pins; entries of other releases are left out of its manifest.
type Models struct {
	Modelwrap struct {
		Version string `json:"version"`
		SHA256  string `json:"sha256"`
	} `json:"modelwrap"`
	Disks []struct {
		Role        string `json:"role"`
		Repo        string `json:"hf_repo"`
		Commit      string `json:"hf_commit"`
		PackSchema  string `json:"pack_schema"`
		Fingerprint string `json:"fingerprint"` // Modelwrap .info: <root>_<hash offset>_<uuid>
		SizeBytes   int64  `json:"size_bytes"`
	} `json:"disks"`
}

// Options are the inputs that do not come from the tree.
type Options struct {
	Repo       string // repository root
	Commit     string // commit being built (CI_COMMIT_SHA); "" = git HEAD
	Repository string // CI_PROJECT_URL
}

var hexRe = regexp.MustCompile(`^[0-9a-f]+$`)

func isHex(s string, n int) bool { return len(s) == n && hexRe.MatchString(s) }

// ReadRelease reads and checks a release.json.
func ReadRelease(path string) (*Release, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var r Release
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&r); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	switch {
	case !releaseName.MatchString(r.Release):
		return nil, fmt.Errorf("%s: release name %q", path, r.Release)
	case r.Kind != "replica" && r.Kind != "broker" && r.Kind != "trustee":
		return nil, fmt.Errorf("%s: kind %q", path, r.Kind)
	case r.Deploy == "" || filepath.IsAbs(r.Deploy) || strings.Contains(r.Deploy, ".."):
		return nil, fmt.Errorf("%s: deploy must be a repo-relative directory", path)
	case !isHex(r.SourceCommit, 40):
		return nil, fmt.Errorf("%s: source_commit must be a full commit hash", path)
	}
	if err := r.TD.check(); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &r, nil
}

// releaseName is what a release may be called: it is also the manifest's
// file name in the evidence store (releases/<release>.json).
var releaseName = regexp.MustCompile(`^[a-z0-9][a-z0-9.-]{0,62}$`)

func (t TD) check() error {
	switch {
	case !isHex(t.MRTD, 96) || !isHex(t.MRConfigID, 96) || !isHex(t.RTMR0, 96) || !isHex(t.RTMR1, 96) || !isHex(t.RTMR2, 96):
		return errors.New("MRTD, MRCONFIGID and RTMR0-2 must be 96 lowercase hex")
	case !isHex(t.TDAttributes, 16):
		return errors.New("td_attributes must be 16 lowercase hex")
	case t.Source == "":
		return errors.New("td.source must say how the measurements were obtained")
	}
	// TDATTRIBUTES bit 0 is DEBUG: a debuggable TD is never a release.
	if a, _ := hex.DecodeString(t.TDAttributes); a[0]&1 != 0 {
		return fmt.Errorf("td_attributes %s has DEBUG set", t.TDAttributes)
	}
	return nil
}

// Build makes the statement for one release.
func Build(o Options, rel *Release) (*record.Statement, *Predicate, error) {
	if o.Commit == "" {
		out, err := git(o.Repo, "rev-parse", "HEAD")
		if err != nil {
			return nil, nil, err
		}
		o.Commit = out
	}
	if !isHex(o.Commit, 40) {
		return nil, nil, fmt.Errorf("commit %q: want a full commit hash", o.Commit)
	}
	dir := filepath.Join(o.Repo, filepath.FromSlash(rel.Deploy))
	measured, err := os.ReadFile(filepath.Join(dir, "initdata.measured.toml"))
	if err != nil {
		return nil, nil, err
	}
	sts, file, err := deployedStatefulSet(dir)
	if err != nil {
		return nil, nil, err
	}
	ann := sts.Spec.Template.Metadata.Annotations
	deployed, err := gunzipB64(ann["io.katacontainers.config.hypervisor.cc_init_data"])
	if err != nil {
		return nil, nil, fmt.Errorf("%s: cc_init_data: %w", file, err)
	}
	if !bytes.Equal(deployed, measured) {
		return nil, nil, fmt.Errorf("%s: the deployed initdata is not initdata.measured.toml", file)
	}
	alg, pd, err := ParseInitdata(measured)
	if err != nil {
		return nil, nil, err
	}
	if alg != "sha384" {
		return nil, nil, fmt.Errorf("initdata algorithm %q, want sha384 (MRCONFIGID is 48 bytes)", alg)
	}
	s384, s256 := sha512.Sum384(measured), sha256.Sum256(measured)
	cfg := hex.EncodeToString(s384[:])
	if rel.TD.MRConfigID != cfg {
		return nil, nil, fmt.Errorf("release.json mr_config_id %s… is not the initdata's SHA-384 %s…", rel.TD.MRConfigID[:16], cfg[:16])
	}
	p := &Predicate{
		Release: rel.Release, Kind: rel.Kind,
		Source: Source{Repository: o.Repository, Commit: o.Commit, ImageCommit: rel.SourceCommit},
		TD:     rel.TD,
		Initdata: Initdata{Path: filepath.ToSlash(filepath.Join(rel.Deploy, "initdata.measured.toml")), Algorithm: alg,
			SHA384: cfg, SHA256: hex.EncodeToString(s256[:])},
	}
	ps := sts.Spec.Template.Spec
	p.Runtime = Runtime{RuntimeClass: ps.RuntimeClassName, Annotations: map[string]string{}}
	for k, v := range ann {
		if strings.HasPrefix(k, "io.katacontainers.") && k != "io.katacontainers.config.hypervisor.cc_init_data" {
			p.Runtime.Annotations[k] = v
		}
	}
	if !strings.Contains(p.Runtime.RuntimeClass, "tdx") {
		return nil, nil, fmt.Errorf("%s: runtime class %q is not a TDX one", file, p.Runtime.RuntimeClass)
	}
	want := 1
	if rel.Kind == "trustee" {
		want = 2 // the Attestation Service and the front
	}
	if len(ps.Containers) != want {
		return nil, nil, fmt.Errorf("%s: want %d container(s) in a %s pod, found %d", file, want, rel.Kind, len(ps.Containers))
	}
	var lims []string
	for _, c := range ps.Containers {
		lims = append(lims, c.Resources.Limits["memory"])
	}
	p.Runtime.MemoryLimit, p.Runtime.GPUs = strings.Join(lims, " + "), ps.Containers[0].Resources.Limits["nvidia.com/pgpu"]
	var workload *Container
	var workloadRef string
	for _, c := range pd.Containers {
		ct := Container{Image: publicRef(c.Image), Args: c.OCI.Process.Args, Env: map[string]string{}}
		for _, e := range c.OCI.Process.Env {
			k, v, _ := strings.Cut(e, "=")
			if strings.HasPrefix(k, "VPC_") && !strings.Contains(v, "$(") {
				ct.Env[k] = v
			}
		}
		if len(ct.Env) == 0 {
			ct.Env = nil
		}
		p.Containers = append(p.Containers, ct)
		if strings.Contains(c.Image, "@sha256:") && ct.Env["VPC_RELEASE"] != "" {
			if workload != nil {
				return nil, nil, errors.New("the agent policy admits more than one workload image")
			}
			workload, workloadRef = &p.Containers[len(p.Containers)-1], c.Image
		}
	}
	if workload == nil {
		return nil, nil, errors.New("the agent policy admits no workload image pinned by digest")
	}
	if workload.Env["VPC_RELEASE"] != rel.Release {
		return nil, nil, fmt.Errorf("the measured VPC_RELEASE is %q, not %q", workload.Env["VPC_RELEASE"], rel.Release)
	}
	name, dig, _ := strings.Cut(publicRef(workloadRef), "@sha256:")
	if !isHex(dig, 64) {
		return nil, nil, fmt.Errorf("image %q: digest", workloadRef)
	}
	subjects := []record.Subject{
		record.SHA256Subject(name, dig),
		{Name: "initdata:" + rel.Release, Digest: map[string]string{"sha384": cfg}},
	}
	switch rel.Kind {
	case "replica":
		if workload.Env["VPC_KEYLIST_PUB"] == "" {
			return nil, nil, errors.New("a replica release must pin the key-list signer (VPC_KEYLIST_PUB)")
		}
		if p.ModelDisks, err = modelDisks(o.Repo, workload.Env); err != nil {
			return nil, nil, err
		}
		if p.Software, err = softwareDisk(o, rel.SourceCommit, workload.Env); err != nil {
			return nil, nil, err
		}
	case "broker":
		if p.Appraisal, err = appraisal(o, rel, workload.Env); err != nil {
			return nil, nil, err
		}
	case "trustee":
		as, err := trusteeService(o, p.Containers, workload)
		if err != nil {
			return nil, nil, err
		}
		n, d, _ := strings.Cut(as.Image, "@sha256:")
		subjects = append(subjects, record.SHA256Subject(n, d))
	}
	st, err := record.New(PredicateType, p, subjects...)
	return st, p, err
}

// Marshal is the manifest's byte form: what CI signs, and what a verifier
// rebuilding the manifest at the same commit gets byte for byte.
func Marshal(st *record.Statement) ([]byte, error) {
	b, err := json.MarshalIndent(st, "", " ")
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}

// publicRef leaves the operator's private registry host out of an image
// reference; the digest is what identifies the image.
func publicRef(ref string) string {
	host, rest, ok := strings.Cut(ref, "/")
	if ok && (host == "vgallant.ai" || strings.HasSuffix(strings.Split(host, ":")[0], ".vgallant.ai")) {
		return rest
	}
	return ref
}

func gunzipB64(s string) ([]byte, error) {
	gz, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		return nil, err
	}
	zr, err := gzip.NewReader(bytes.NewReader(gz))
	if err != nil {
		return nil, err
	}
	return io.ReadAll(io.LimitReader(zr, 8<<20))
}

// policyData is the part of genpolicy's agent policy the manifest reads.
type policyData struct {
	Containers []struct {
		Image string `json:"image"`
		OCI   struct {
			Process struct {
				Args []string `json:"Args"`
				Env  []string `json:"Env"`
			} `json:"Process"`
		} `json:"OCI"`
	} `json:"containers"`
}

var algRe = regexp.MustCompile(`(?m)^algorithm\s*=\s*"([^"]*)"\s*$`)

// ParseInitdata reads a Kata initdata TOML document: its digest algorithm
// and the policy_data object of the agent policy it carries (a TOML literal
// string, so the Rego text appears verbatim).
func ParseInitdata(b []byte) (string, *policyData, error) {
	s := string(b)
	m := algRe.FindAllStringSubmatch(s, -1)
	if len(m) != 1 {
		return "", nil, errors.New("initdata: want exactly one algorithm line")
	}
	const mark = "\npolicy_data := "
	if strings.Count(s, mark) != 1 {
		return "", nil, errors.New("initdata: want exactly one policy_data in the agent policy")
	}
	var pd policyData
	if err := json.NewDecoder(strings.NewReader(s[strings.Index(s, mark)+len(mark):])).Decode(&pd); err != nil {
		return "", nil, fmt.Errorf("initdata: policy_data: %w", err)
	}
	if len(pd.Containers) == 0 {
		return "", nil, errors.New("initdata: policy_data admits no container")
	}
	return m[0][1], &pd, nil
}

type stsDoc struct {
	Kind string `json:"kind"`
	Spec struct {
		Template struct {
			Metadata struct {
				Annotations map[string]string `json:"annotations"`
			} `json:"metadata"`
			Spec struct {
				RuntimeClassName string `json:"runtimeClassName"`
				Containers       []struct {
					Resources struct {
						Limits map[string]string `json:"limits"`
					} `json:"resources"`
				} `json:"containers"`
			} `json:"spec"`
		} `json:"template"`
	} `json:"spec"`
}

// deployedStatefulSet reads the one StatefulSet in the deployed
// (policy-annotated) objects: the *.yaml in dir that is not *.unsigned.yaml.
func deployedStatefulSet(dir string) (*stsDoc, string, error) {
	ms, err := filepath.Glob(filepath.Join(dir, "*.yaml"))
	if err != nil {
		return nil, "", err
	}
	ms = slices.DeleteFunc(ms, func(s string) bool { return strings.HasSuffix(s, ".unsigned.yaml") })
	if len(ms) != 1 {
		return nil, "", fmt.Errorf("%s: want one deployed *.yaml, found %d", dir, len(ms))
	}
	f, err := os.Open(ms[0])
	if err != nil {
		return nil, "", err
	}
	defer f.Close()
	var found *stsDoc
	dec := yaml.NewDecoder(f)
	for {
		var doc any
		err := dec.Decode(&doc)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, ms[0], fmt.Errorf("%s: %w", ms[0], err)
		}
		if doc == nil {
			continue
		}
		j, err := json.Marshal(doc)
		if err != nil {
			return nil, ms[0], fmt.Errorf("%s: %w", ms[0], err)
		}
		var s stsDoc
		if err := json.Unmarshal(j, &s); err != nil {
			return nil, ms[0], fmt.Errorf("%s: %w", ms[0], err)
		}
		if s.Kind == "StatefulSet" {
			if found != nil {
				return nil, ms[0], fmt.Errorf("%s: more than one StatefulSet", ms[0])
			}
			found = &s
		}
	}
	if found == nil {
		return nil, ms[0], fmt.Errorf("%s: no StatefulSet", ms[0])
	}
	return found, ms[0], nil
}

// modelDisks joins deploy/models.json with the roots the policy pins.
func modelDisks(repo string, env map[string]string) ([]ModelDisk, error) {
	b, err := os.ReadFile(filepath.Join(repo, "deploy", "models.json"))
	if err != nil {
		return nil, err
	}
	var m Models
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return nil, fmt.Errorf("deploy/models.json: %w", err)
	}
	if m.Modelwrap.Version == "" || !isHex(m.Modelwrap.SHA256, 64) {
		return nil, errors.New("deploy/models.json: modelwrap version and sha256 required")
	}
	seen := map[string]bool{}
	for _, d := range m.Disks {
		parts := strings.Split(d.Fingerprint, "_")
		if d.Role == "" || strings.ToLower(d.Role) != d.Role || len(parts) != 3 || !isHex(parts[0], 64) {
			return nil, fmt.Errorf("deploy/models.json: disk %q: role and fingerprint <root>_<hash offset>_<uuid> required", d.Role)
		}
		if seen[d.Fingerprint] {
			return nil, fmt.Errorf("deploy/models.json: fingerprint %s listed twice", d.Fingerprint)
		}
		seen[d.Fingerprint] = true
	}
	var roles []string
	for k := range env {
		if r, ok := strings.CutSuffix(k, "_ROOTHASH"); ok && strings.HasPrefix(r, "VPC_") && r != "VPC_SW" {
			roles = append(roles, strings.ToLower(strings.TrimPrefix(r, "VPC_")))
		}
	}
	sort.Strings(roles)
	var out []ModelDisk
	for _, role := range roles {
		up := strings.ToUpper(role)
		root, off := env["VPC_"+up+"_ROOTHASH"], env["VPC_"+up+"_HASHOFFSET"]
		i := -1
		for j, d := range m.Disks {
			if parts := strings.Split(d.Fingerprint, "_"); d.Role == role && parts[0] == root && parts[1] == off {
				i = j
			}
		}
		if i < 0 {
			return nil, fmt.Errorf("model disk %s: no deploy/models.json entry for it (each fingerprint does not match the measured root %q and offset %q)", role, root, off)
		}
		d := m.Disks[i]
		o, err := strconv.ParseInt(off, 10, 64)
		if err != nil || o <= 0 || d.SizeBytes <= o {
			return nil, fmt.Errorf("model disk %s: hash offset %q and size %d", role, off, d.SizeBytes)
		}
		if d.PackSchema == "" {
			return nil, fmt.Errorf("model disk %s: pack schema required", role)
		}
		if d.Repo == "" || !isHex(d.Commit, 40) {
			return nil, fmt.Errorf("model disk %s: deploy/models.json needs its Hugging Face repository and 40-hex commit", role)
		}
		out = append(out, ModelDisk{Role: role, Modelwrap: m.Modelwrap.Version,
			ModelwrapSHA256: m.Modelwrap.SHA256, PackSchema: d.PackSchema, Fingerprint: d.Fingerprint,
			VerityRoot: root, HashOffset: o, SizeBytes: d.SizeBytes, Repo: d.Repo, Commit: d.Commit})
	}
	return out, nil
}

var baseRe = regexp.MustCompile(`(?m)^BASE=\$\{BASE:-([^}\s]+@sha256:[0-9a-f]{64})\}$`)

// softwareDisk names the software disk a replica release mounts, if its
// policy pins one: the root and offset it measures, and the base image that
// image/build-release.sh names at the image's commit.
func softwareDisk(o Options, src string, env map[string]string) (*SoftwareDisk, error) {
	root, off := env["VPC_SW_ROOTHASH"], env["VPC_SW_HASHOFFSET"]
	if root == "" && off == "" {
		return nil, nil
	}
	n, err := strconv.ParseInt(off, 10, 64)
	if !isHex(root, 64) || err != nil || n <= 0 || n%4096 != 0 {
		return nil, fmt.Errorf("software disk: root %q and hash offset %q", root, off)
	}
	if !isHex(src, 40) {
		return nil, fmt.Errorf("software disk: image source commit %q", src)
	}
	b, err := git(o.Repo, "show", src+":image/build-release.sh")
	if err != nil {
		return nil, fmt.Errorf("software disk: image/build-release.sh at %s: %w", src[:12], err)
	}
	m := baseRe.FindStringSubmatch(b)
	if m == nil {
		return nil, fmt.Errorf("software disk: no BASE image by digest in image/build-release.sh at %s", src[:12])
	}
	return &SoftwareDisk{BaseImage: m[1], Build: "image/build-software.sh at image_source_commit",
		VerityRoot: root, HashOffset: n}, nil
}

// appraisal states a broker release's rules, from the code at the image's
// commit (Build refuses if the tree differs from it).
func appraisal(o Options, rel *Release, env map[string]string) (*Appraisal, error) {
	if err := sameRules(o, rel.SourceCommit); err != nil {
		return nil, err
	}
	var acc []trustee.Accepted
	if err := json.Unmarshal([]byte(env["VPC_ACCEPT"]), &acc); err != nil || len(acc) == 0 {
		return nil, errors.New("a broker release must pin its accepted replica releases (VPC_ACCEPT)")
	}
	var tacc []trustee.Accepted
	if err := json.Unmarshal([]byte(env["VPC_TRUSTEE_ACCEPT"]), &tacc); err != nil || len(tacc) == 0 {
		return nil, errors.New("a broker release must pin its accepted Trustee releases (VPC_TRUSTEE_ACCEPT)")
	}
	known, err := releasesOf(o.Repo, "replica")
	if err != nil {
		return nil, err
	}
	knownT, err := releasesOf(o.Repo, "trustee")
	if err != nil {
		return nil, err
	}
	asImage, asBuild, err := trusteePin(filepath.Join(o.Repo, "deploy", "mkdeploy.py"))
	if err != nil {
		return nil, err
	}
	a := &Appraisal{
		Checkers: []Checker{
			{"intel_dcap", "in the broker enclave", "Intel DCAP quote verification (go-tdx-guest) against Intel PCS collateral, with revocation"},
			{"nras", "in the broker enclave", "NVIDIA Remote Attestation Service token, its claims and certificate chains checked in the enclave"},
			{"trustee", "in its own enclave (a Trustee release in accepted_trustee, attested by the broker before every appraisal): Confidential Containers Trustee " +
				asBuild + " attestation service, image " + publicRef(asImage),
				"a third, independent appraisal of the same evidence; it cannot pass what the enclave's own checks refuse"},
		},
		Binding: `REPORTDATA = hex(SHA-256("attest-v1" || 0x00 || SHA-256(TLS SPKI) || nonce)); the GPU nonce is the same digest`,
	}
	named := func(xs []trustee.Accepted, rels map[string]TD) []AcceptedRelease {
		var out []AcceptedRelease
		for _, x := range xs {
			ar := AcceptedRelease{Accepted: x}
			for _, name := range sortedKeys(rels) {
				if rels[name].Accepted() == x {
					ar.Release = name
				}
			}
			out = append(out, ar)
		}
		return out
	}
	a.Accepted, a.AcceptedTrustee = named(acc, known), named(tacc, knownT)
	cpu, err := trustee.CPUPolicy(acc)
	if err != nil {
		return nil, err
	}
	affirm, chains, err := nrasRules(filepath.Join(o.Repo, "internal", "nras", "nras.go"))
	if err != nil {
		return nil, err
	}
	gtg, err := moduleVersion(o.Repo, "github.com/google/go-tdx-guest")
	if err != nil {
		return nil, err
	}
	a.TDX = TDXRules{
		TCBStatus:        []string{"UpToDate"},
		TCBEvaluationMin: tdxq.MinTCBEvaluation,
		DebugAllowed:     false,
		Collateral:       "Intel PCS, unexpired, revocation checked; TCB info and QE identity of the newer of Intel's standard TCB evaluation and tcb_evaluation_min",
		GoTDXGuest:       gtg,
		Measurements:     "MRTD, MRCONFIGID and RTMR0-2 equal one accepted replica release",
		TrusteeCPUPolicy: sha(cpu),
	}
	a.GPU = GPURules{
		NRASAffirmed: affirm, NRASValidChains: chains,
		DriverVersions:   "any version with a matching NVIDIA-signed reference integrity manifest (RIM)",
		TrusteeGPUPolicy: sha(trustee.GPUPolicy),
	}
	return a, nil
}

// sameRules checks that the appraisal code the manifest is built from (the
// working tree, which vpc-manifest is compiled against) is the image's.
func sameRules(o Options, src string) error {
	short := src[:12]
	if _, err := git(o.Repo, append([]string{"diff", "--quiet", src, "--"}, RulePaths...)...); err != nil {
		return fmt.Errorf("the appraisal code (%s) differs from the image's commit %s, or git cannot compare them (a shallow clone?): build a new broker release: %w",
			strings.Join(RulePaths, ", "), short, err)
	}
	if _, err := git(o.Repo, append([]string{"diff", "--quiet", src, o.Commit, "--"}, RulePaths...)...); err != nil {
		return fmt.Errorf("the appraisal code differs between the image's commit %s and %s: %w", short, o.Commit[:12], err)
	}
	out, err := git(o.Repo, append([]string{"ls-files", "--others", "--exclude-standard", "--"}, RulePaths...)...)
	if err != nil {
		return err
	}
	if out != "" {
		return fmt.Errorf("untracked files in the appraisal code: %s", strings.ReplaceAll(out, "\n", ", "))
	}
	return nil
}

var (
	asImageRe = regexp.MustCompile(`(?s)AS_IMAGE\s*=\s*\(\s*"([^"]+)"\s*"([^"]+)"\s*\)`)
	asBuildRe = regexp.MustCompile(`"build_name":\s*"([^"]+)"`)
)

// trusteePin reads the Trustee attestation service image and build name
// deploy/mkdeploy.py deploys.
func trusteePin(path string) (string, string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", "", err
	}
	im, bn := asImageRe.FindAllSubmatch(b, -1), asBuildRe.FindAllSubmatch(b, -1)
	if len(im) != 1 || len(bn) != 1 {
		return "", "", fmt.Errorf("%s: want one AS_IMAGE and one build_name", path)
	}
	ref := string(im[0][1]) + string(im[0][2])
	if _, d, ok := strings.Cut(ref, "@sha256:"); !ok || !isHex(d, 64) {
		return "", "", fmt.Errorf("%s: AS_IMAGE %q is not pinned by digest", path, ref)
	}
	return ref, string(bn[0][1]), nil
}

func sha(s string) string {
	h := sha256.Sum256([]byte(s))
	return hex.EncodeToString(h[:])
}

func sortedKeys[V any](m map[string]V) []string {
	k := make([]string, 0, len(m))
	for x := range m {
		k = append(k, x)
	}
	sort.Strings(k)
	return k
}

// trusteeService checks a Trustee release's other container: the
// Attestation Service image deploy/mkdeploy.py pins, its config a measured
// JSON value.
func trusteeService(o Options, cs []Container, workload *Container) (*Container, error) {
	asImage, _, err := trusteePin(filepath.Join(o.Repo, "deploy", "mkdeploy.py"))
	if err != nil {
		return nil, err
	}
	var as *Container
	for i := range cs {
		c := &cs[i]
		if c == workload || !strings.Contains(c.Image, "@sha256:") {
			continue // the front, the pause container
		}
		if as != nil {
			return nil, errors.New("a Trustee release admits more than one service image")
		}
		as = c
	}
	switch {
	case as == nil:
		return nil, errors.New("a Trustee release admits no Attestation Service image")
	case as.Image != publicRef(asImage):
		return nil, fmt.Errorf("the Attestation Service image %s is not the one deploy/mkdeploy.py pins", as.Image)
	case !json.Valid([]byte(as.Env["VPC_AS_CONFIG"])):
		return nil, errors.New("the Attestation Service config (VPC_AS_CONFIG) is not a measured JSON value")
	}
	return as, nil
}

// releasesOf maps each committed release of a kind to its measurements.
func releasesOf(repo, kind string) (map[string]TD, error) {
	ms, err := filepath.Glob(filepath.Join(repo, "releases", "*", "release.json"))
	if err != nil {
		return nil, err
	}
	out := map[string]TD{}
	for _, m := range ms {
		r, err := ReadRelease(m)
		if err != nil {
			return nil, err
		}
		if r.Kind == kind {
			out[r.Release] = r.TD
		}
	}
	return out, nil
}

// nrasRules reads the claim lists package nras enforces (mustAffirm,
// mustValidChains) from its source, without exporting them.
func nrasRules(path string) ([]string, []string, error) {
	f, err := parser.ParseFile(token.NewFileSet(), path, nil, 0)
	if err != nil {
		return nil, nil, err
	}
	lists := map[string][]string{}
	for _, d := range f.Decls {
		g, ok := d.(*ast.GenDecl)
		if !ok || g.Tok != token.VAR {
			continue
		}
		for _, s := range g.Specs {
			vs := s.(*ast.ValueSpec)
			for i, n := range vs.Names {
				if i >= len(vs.Values) {
					continue
				}
				cl, ok := vs.Values[i].(*ast.CompositeLit)
				if !ok {
					continue
				}
				var l []string
				for _, e := range cl.Elts {
					bl, ok := e.(*ast.BasicLit)
					if !ok || bl.Kind != token.STRING {
						l = nil
						break
					}
					v, _ := strconv.Unquote(bl.Value)
					l = append(l, v)
				}
				lists[n.Name] = l
			}
		}
	}
	a, c := lists["mustAffirm"], lists["mustValidChains"]
	if len(a) == 0 || len(c) == 0 {
		return nil, nil, fmt.Errorf("%s: mustAffirm and mustValidChains not found as string lists", path)
	}
	return a, c, nil
}

func moduleVersion(repo, mod string) (string, error) {
	b, err := os.ReadFile(filepath.Join(repo, "go.mod"))
	if err != nil {
		return "", err
	}
	for _, l := range strings.Split(string(b), "\n") {
		f := strings.Fields(l)
		if len(f) >= 2 && f[0] == mod {
			return mod + " " + f[1], nil
		}
		if len(f) >= 3 && f[0] == "require" && f[1] == mod {
			return mod + " " + f[2], nil
		}
	}
	return "", fmt.Errorf("go.mod does not require %s", mod)
}

func git(dir string, args ...string) (string, error) {
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("git %s: %w: %s", strings.Join(args, " "), err, strings.TrimSpace(stderr.String()))
	}
	return strings.TrimSpace(string(out)), nil
}
