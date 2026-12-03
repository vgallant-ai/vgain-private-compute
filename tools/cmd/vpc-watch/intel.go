package main

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"
)

// Intel's and upstream projects' data the platform depends on: follow Kata,
// CoCo, NVIDIA and Intel security advisories, raise TCB floors when they
// publish fixes, and alert when the host PCCS's Intel data is within 7 days
// of expiry.

// pccsItems are what the host's PCCS serves for making quotes (QGS asks it for
// the PCK certificate chain) and for local checks: each has a nextUpdate
// after which a verifier must refuse it. Paths are the PCS v4 API's.
func pccsItems(fmspc string) []struct{ name, path, kind string } {
	return []struct{ name, path, kind string }{
		{"TDX TCB info (FMSPC " + fmspc + ")", "/tdx/certification/v4/tcb?fmspc=" + fmspc, "tcb"},
		{"TDX QE identity", "/tdx/certification/v4/qe/identity", "qe"},
		{"PCK CRL (platform CA)", "/sgx/certification/v4/pckcrl?ca=platform&encoding=der", "crl-der"},
		{"PCK CRL (processor CA)", "/sgx/certification/v4/pckcrl?ca=processor&encoding=der", "crl-der"},
		{"root CA CRL", "/sgx/certification/v4/rootcacrl", "crl-hex"},
	}
}

// pccsExpiry reads when each item the host PCCS serves expires. The PCCS has
// a self-signed certificate (the QCNL's use_secure_cert is false), so it is
// not authenticated here: the dates only decide whether to tell the
// operator to look, and nothing else is trusted from them.
func pccsExpiry(ctx context.Context, base, fmspc string) (map[string]time.Time, map[string]string) {
	hc := &http.Client{Timeout: 30 * time.Second, Transport: &http.Transport{
		TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}} // #nosec G402 -- see above
	defer hc.CloseIdleConnections()
	exp, errs := map[string]time.Time{}, map[string]string{}
	for _, it := range pccsItems(fmspc) {
		t, err := func() (time.Time, error) {
			b, err := get(ctx, hc, strings.TrimRight(base, "/")+it.path, "")
			if err != nil {
				return time.Time{}, err
			}
			return nextUpdate(it.kind, b)
		}()
		if err != nil {
			errs[it.name] = err.Error()
			continue
		}
		exp[it.name] = t
	}
	return exp, errs
}

// nextUpdate reads the nextUpdate of one PCS v4 answer.
func nextUpdate(kind string, b []byte) (time.Time, error) {
	switch kind {
	case "tcb", "qe":
		var d struct {
			TCB *struct {
				NextUpdate time.Time `json:"nextUpdate"`
			} `json:"tcbInfo"`
			QE *struct {
				NextUpdate time.Time `json:"nextUpdate"`
			} `json:"enclaveIdentity"`
		}
		if err := json.Unmarshal(b, &d); err != nil {
			return time.Time{}, err
		}
		switch {
		case kind == "tcb" && d.TCB != nil && !d.TCB.NextUpdate.IsZero():
			return d.TCB.NextUpdate, nil
		case kind == "qe" && d.QE != nil && !d.QE.NextUpdate.IsZero():
			return d.QE.NextUpdate, nil
		}
		return time.Time{}, fmt.Errorf("no nextUpdate in the %s answer", kind)
	case "crl-hex":
		der, err := hex.DecodeString(strings.TrimSpace(string(b)))
		if err != nil {
			return time.Time{}, fmt.Errorf("root CA CRL is not hex: %w", err)
		}
		b = der
		fallthrough
	case "crl-der":
		crl, err := x509.ParseRevocationList(b)
		if err != nil {
			return time.Time{}, err
		}
		if crl.NextUpdate.IsZero() {
			return time.Time{}, fmt.Errorf("CRL without nextUpdate")
		}
		return crl.NextUpdate, nil
	}
	return time.Time{}, fmt.Errorf("kind %q", kind)
}

// pccsConditions turns the expiry dates into conditions: an item that
// expires within warn (or has expired) is one.
func pccsConditions(exp map[string]time.Time, errs map[string]string, now time.Time, warn time.Duration) map[string]condition {
	conds := map[string]condition{}
	for name, t := range exp {
		at := t.UTC().Format(time.RFC3339)
		switch {
		case !now.Before(t):
			conds["pccs-expiry:"+name] = condition{fmt.Sprintf("the host PCCS serves Intel data that has EXPIRED: %s, nextUpdate %s. "+
				"Its nightly refresh from Intel PCS is not happening: check `systemctl status pccs` and /opt/intel/sgx-dcap-pccs/logs/pccs_server.log", name, at), 0}
		case t.Sub(now) < warn:
			conds["pccs-expiry:"+name] = condition{fmt.Sprintf("the host PCCS's %s expires at %s, within %d days. "+
				"Its nightly refresh from Intel PCS should have replaced it: check `systemctl status pccs` and its log", name, at, int(warn.Hours()/24)), 0}
		}
	}
	for name, e := range errs {
		conds["pccs-unreadable:"+name] = condition{fmt.Sprintf("the host PCCS's %s could not be read: %s", name, e), 30 * time.Minute}
	}
	return conds
}

// Intel's TCB evaluation data numbers (PCS v4): each TCB recovery (an IPU
// with security fixes) adds one.
const intelTCBEvals = "https://api.trustedservices.intel.com/tdx/certification/v4/tcbevaluationdatanumbers"

type tcbEval struct {
	Number   int       `json:"tcbEvaluationDataNumber"`
	Recovery time.Time `json:"tcbRecoveryEventDate"`
}

func intelEvaluations(ctx context.Context) ([]tcbEval, error) {
	hc := &http.Client{Timeout: 30 * time.Second}
	defer hc.CloseIdleConnections()
	b, err := get(ctx, hc, intelTCBEvals, "")
	if err != nil {
		return nil, err
	}
	var d struct {
		T struct {
			Evals []tcbEval `json:"tcbEvalNumbers"`
		} `json:"tcbEvaluationDataNumbers"`
	}
	if err := json.Unmarshal(b, &d); err != nil {
		return nil, err
	}
	if len(d.T.Evals) == 0 {
		return nil, fmt.Errorf("Intel PCS listed no TCB evaluation numbers")
	}
	sort.Slice(d.T.Evals, func(i, j int) bool { return d.T.Evals[i].Number > d.T.Evals[j].Number })
	return d.T.Evals, nil
}

// advisory is one published GitHub security advisory.
type advisory struct {
	ID        string    `json:"ghsa_id"`
	CVE       string    `json:"cve_id"`
	Severity  string    `json:"severity"`
	Summary   string    `json:"summary"`
	URL       string    `json:"html_url"`
	Published time.Time `json:"published_at"`
}

// repoAdvisories lists a public repository's published security advisories
// (GitHub REST API, no token: 60 requests an hour, so they are read every
// few hours).
func repoAdvisories(ctx context.Context, repo string) ([]advisory, error) {
	hc := &http.Client{Timeout: 30 * time.Second}
	defer hc.CloseIdleConnections()
	b, err := get(ctx, hc, "https://api.github.com/repos/"+repo+"/security-advisories?state=published&per_page=100&sort=published&direction=desc",
		"application/vnd.github+json")
	if err != nil {
		return nil, err
	}
	var out []advisory
	return out, json.Unmarshal(b, &out)
}

func get(ctx context.Context, hc *http.Client, u, accept string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "vpc-watch")
	if accept != "" {
		req.Header.Set("Accept", accept)
	}
	resp, err := hc.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != 200 {
		return nil, fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	return b, nil
}
