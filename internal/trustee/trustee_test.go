package trustee

import (
	"context"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"strings"
	"testing"

	"google.golang.org/grpc"

	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee/aspb"
)

// fakeAS records what the client sends and answers with a fixed token.
type fakeAS struct {
	aspb.AttestationServiceClient
	token    string
	eval     *aspb.AttestationRequest
	policies map[string]string
}

func (f *fakeAS) AttestationEvaluate(_ context.Context, in *aspb.AttestationRequest, _ ...grpc.CallOption) (*aspb.AttestationResponse, error) {
	f.eval = in
	return &aspb.AttestationResponse{AttestationToken: f.token}, nil
}

func (f *fakeAS) SetAttestationPolicy(_ context.Context, in *aspb.SetPolicyRequest, _ ...grpc.CallOption) (*aspb.SetPolicyResponse, error) {
	if f.policies == nil {
		f.policies = map[string]string{}
	}
	p, err := base64.RawURLEncoding.DecodeString(in.GetPolicy())
	if err != nil {
		return nil, err
	}
	f.policies[in.GetPolicyId()] = string(p)
	return &aspb.SetPolicyResponse{}, nil
}

func jwt(t *testing.T, claims any) string {
	b, err := json.Marshal(claims)
	if err != nil {
		t.Fatal(err)
	}
	return "eyJhbGciOiJFUzI1NiJ9." + base64.RawURLEncoding.EncodeToString(b) + ".c2ln"
}

func sub(status string, hw, cfg, ex int) map[string]any {
	return map[string]any{"ear_status": status, "ear_appraisal_policy_ids": []string{"vpc_cpu"},
		"ear_trustworthiness_vector": map[string]int{"hardware": hw, "configuration": cfg, "executables": ex}}
}

var acc = Accepted{MRTD: strings.Repeat("11", 48), MRConfigID: strings.Repeat("22", 48),
	RTMR0: strings.Repeat("33", 48), RTMR1: strings.Repeat("44", 48), RTMR2: strings.Repeat("55", 48)}

func TestCPUPolicy(t *testing.T) {
	if _, err := CPUPolicy(nil); err == nil {
		t.Fatal("a policy with no accepted release was made")
	}
	p, err := CPUPolicy([]Accepted{acc})
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"mr_config_id": "` + acc.MRConfigID + `"`, `input.tdx.td_attributes.debug == false`,
		`input.tdx.tcb_status == "UpToDate"`, `input.tdx.quote.body.rtmr_2 == a.rtmr_2`} {
		if !strings.Contains(p, want) {
			t.Fatalf("policy lacks %s", want)
		}
	}
}

// Every rollout accepts the old and the new replica release at once; on
// 3 Dec two releases on one line (1107 columns) made Trustee refuse the
// policy and the brokers refuse every replica.
func TestPolicyLineWidth(t *testing.T) {
	many := make([]Accepted, 16)
	for i := range many {
		many[i] = acc
	}
	p, err := CPUPolicy(many)
	if err != nil {
		t.Fatal(err)
	}
	for name, pol := range map[string]string{"cpu": p, "gpu": GPUPolicy} {
		for i, line := range strings.Split(pol, "\n") {
			if n := len([]rune(line)) + 7*strings.Count(line, "\t"); n > MaxPolicyColumns/2 {
				t.Fatalf("%s policy line %d is %d columns (limit %d, kept to half): %.60s", name, i+1, n, MaxPolicyColumns, line)
			}
		}
	}
	if got := strings.Count(p, `"mr_config_id"`); got != len(many) {
		t.Fatalf("policy lists %d releases, want %d", got, len(many))
	}
}

func TestSetPolicies(t *testing.T) {
	f := &fakeAS{}
	c := &Client{AS: f, PolicyID: "vpc"}
	if err := c.SetPolicies(context.Background(), []Accepted{acc}); err != nil {
		t.Fatal(err)
	}
	if len(f.policies) != 2 || !strings.Contains(f.policies["vpc_cpu"], acc.RTMR1) || f.policies["vpc_gpu"] != GPUPolicy {
		t.Fatalf("policies %v", f.policies)
	}
}

func TestEvaluateSendsBindingRaw(t *testing.T) {
	var d [32]byte
	for i := range d {
		d[i] = byte(i + 1)
	}
	mrc, _ := hex.DecodeString(acc.MRConfigID)
	gpu := []byte(`{"nonce":"` + hex.EncodeToString(d[:]) + `","arch":"blackwell","evidence_list":[{"evidence":"RVY=","certificate":"Q0VSVA=="}]}`)
	f := &fakeAS{token: jwt(t, map[string]any{"submods": map[string]any{"cpu0": sub("affirming", 2, 2, 3), "gpu0": sub("affirming", 2, 3, 3)}})}
	c := &Client{AS: f, PolicyID: "vpc"}
	v, err := c.Evaluate(context.Background(), Input{Quote: []byte("QUOTE"), GPU: gpu, Digest: d, MRConfigID: mrc})
	if err != nil {
		t.Fatal(err)
	}
	if err := v.Check(true); err != nil {
		t.Fatal(err)
	}
	r := f.eval
	if len(r.GetPolicyIds()) != 1 || r.GetPolicyIds()[0] != "vpc" || len(r.GetVerificationRequests()) != 2 {
		t.Fatalf("request %v", r)
	}
	tdx, nv := r.GetVerificationRequests()[0], r.GetVerificationRequests()[1]
	raw := func(s string) string { b, _ := base64.RawURLEncoding.DecodeString(s); return string(b) }
	// TDX: REPORTDATA holds the 64 hex characters; NVIDIA: the nonce is the digest bytes.
	if tdx.GetTee() != "tdx" || raw(tdx.GetRawRuntimeData()) != string(evidence.ReportData(d)) || raw(tdx.GetInitDataDigest()) != string(mrc) {
		t.Fatalf("tdx request %v", tdx)
	}
	if nv.GetTee() != "nvidia" || raw(nv.GetRawRuntimeData()) != string(d[:]) {
		t.Fatalf("nvidia request %v", nv)
	}
	var ev struct {
		List []map[string]string `json:"device_evidence_list"`
	}
	if json.Unmarshal([]byte(raw(nv.GetEvidence())), &ev) != nil || len(ev.List) != 1 || ev.List[0]["arch"] != "BLACKWELL" || ev.List[0]["evidence"] != "RVY=" {
		t.Fatalf("nvidia evidence %s", raw(nv.GetEvidence()))
	}
	var td map[string]any
	if json.Unmarshal([]byte(raw(tdx.GetEvidence())), &td) != nil || td["quote"] != base64.StdEncoding.EncodeToString([]byte("QUOTE")) || td["cc_eventlog"] != nil {
		t.Fatalf("tdx evidence %s", raw(tdx.GetEvidence()))
	}
}

func TestEvaluateRefuses(t *testing.T) {
	ctx := context.Background()
	if _, err := (&Client{AS: &fakeAS{token: "not-a-jwt"}}).Evaluate(ctx, Input{Quote: []byte("q")}); err == nil || !strings.Contains(err.Error(), "not a JWT") {
		t.Fatalf("non-JWT answer: %v", err)
	}
	if _, err := (&Client{AS: &fakeAS{token: "a.!!.c"}}).Evaluate(ctx, Input{Quote: []byte("q")}); err == nil {
		t.Fatal("undecodable claims accepted")
	}
	for _, g := range []string{`{"evidence_list":[]}`, `not json`} {
		if _, err := (&Client{AS: &fakeAS{token: jwt(t, map[string]any{})}}).Evaluate(ctx, Input{Quote: []byte("q"), GPU: []byte(g)}); err == nil || !strings.Contains(err.Error(), "NRAS request body") {
			t.Fatalf("GPU body %s: %v", g, err)
		}
	}
}

func TestVerdictCheck(t *testing.T) {
	good := func() map[string]Submod {
		return map[string]Submod{
			"cpu0": {Status: "affirming", Vector: map[string]int{"hardware": 2, "configuration": 2, "executables": 3}},
			"gpu0": {Status: "affirming", Vector: map[string]int{"hardware": 2, "configuration": 3, "executables": 3}},
		}
	}
	if err := (&Verdict{Submods: good()}).Check(true); err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name string
		gpu  bool
		mut  func(m map[string]Submod)
		want string
	}{
		{"no CPU appraisal", false, func(m map[string]Submod) { delete(m, "cpu0") }, "no cpu0"},
		{"no GPU appraisal when GPU evidence was sent", true, func(m map[string]Submod) { delete(m, "gpu0") }, "no gpu0"},
		{"CPU contraindicated", false, func(m map[string]Submod) { s := m["cpu0"]; s.Status = "contraindicated"; m["cpu0"] = s }, "contraindicated"},
		{"CPU warning", false, func(m map[string]Submod) { s := m["cpu0"]; s.Status = "warning"; m["cpu0"] = s }, "warning"},
		{"executables not an accepted release", false, func(m map[string]Submod) { m["cpu0"].Vector["executables"] = 33 }, "executables is 33"},
		{"TCB out of date", false, func(m map[string]Submod) { m["cpu0"].Vector["hardware"] = 97 }, "hardware is 97"},
		{"debug TD", false, func(m map[string]Submod) { m["cpu0"].Vector["configuration"] = 36 }, "configuration is 36"},
		{"GPU secure boot off", true, func(m map[string]Submod) { m["gpu0"].Vector["configuration"] = 36 }, "configuration is 36"},
		{"GPU RIM mismatch", true, func(m map[string]Submod) { m["gpu0"].Vector["executables"] = 33 }, "executables is 33"},
		{"missing vector entry", false, func(m map[string]Submod) { delete(m["cpu0"].Vector, "hardware") }, "hardware is 0"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m := good()
			c.mut(m)
			err := (&Verdict{Submods: m}).Check(c.gpu)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("err = %v, want %q", err, c.want)
			}
		})
	}
}
