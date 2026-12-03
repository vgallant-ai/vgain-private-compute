// vpc-watch is the operator's monitor.
// A systemd timer runs one pass every few minutes. It alerts by mail on:
//
//   - any CAA change on the API name or a name above it, as two public
//     resolvers (Cloudflare, Google) see it;
//   - a CAA "issue" for an account that no verifying broker genesis of a
//     published broker release holds, or a missing issuewild ";";
//   - a CT certificate without a verifying record (vpc-audit FAIL), or CT
//     unreadable for 6 hours (INCOMPLETE);
//   - verifier disagreement on a broker (/healthz checkers_disagree), a
//     broker that cannot push its records, or no broker answering;
//   - Intel data the host PCCS serves (TDX TCB info, QE identity, CRLs) that
//     expires within 7 days or has expired (the PCCS makes quotes' PCK
//     chains, and it once served expired data for weeks unnoticed);
//   - a new Intel TCB evaluation (a TCB recovery), and a standing alert while
//     Intel's newest is above the quote floor (tdxq.MinTCBEvaluation);
//   - a new published security advisory of a component the enclaves run
//     (Kata, CoCo Trustee and guest components, go-tdx-guest, NVIDIA nvtrust,
//     vLLM), read from GitHub every few hours (docs/ADVISORIES.md says what
//     to do with one).
//
// A condition alerts once it has lasted its grace period, repeats daily
// while it lasts, and sends "resolved" when it is gone. Nothing here is
// trusted by customers; it only tells the operator to look.
//
//	vpc-watch -store /srv/vpc/transparency -broker-mrconfigid <hex> -brokers ip:8443,ip:8443 \
//	          -audit /usr/local/bin/vpc-audit -mail-env /etc/vpc-watch/mail.env -state /var/lib/vpc-watch
package main

import (
	"bufio"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/mail"
	"net/smtp"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/secure-systems-lab/go-securesystemslib/dsse"

	"github.com/vgallant-ai/vgain-private-compute/internal/appraise"
	"github.com/vgallant-ai/vgain-private-compute/internal/record"
	"github.com/vgallant-ai/vgain-private-compute/internal/tdxq"
	"github.com/vgallant-ai/vgain-private-compute/internal/tlsid"
	"github.com/vgallant-ai/vgain-private-compute/tools/internal/store"
)

type config struct {
	name, zone, store, audit, mailEnv, to, stateDir string
	brokers, brokerMRC                              []string
	auditEvery                                      time.Duration
	dryMail                                         bool

	pccs, fmspc   string
	pccsWarn      time.Duration
	upstream      bool
	advisoryRepos []string
	upstreamEvery time.Duration
	tcbFloor      int
}

// Components whose advisories are watched: what the enclaves and their host
// run (Kata 4.4 and its guest components, Trustee, the quote verifier, the
// GPU attestation SDK, the inference engine).
const defaultAdvisoryRepos = "kata-containers/kata-containers,confidential-containers/trustee," +
	"confidential-containers/guest-components,google/go-tdx-guest,NVIDIA/nvtrust,vllm-project/vllm"

func main() {
	home, _ := os.UserHomeDir()
	var c config
	var brokers, mrc string
	flag.StringVar(&c.name, "name", "api.private.vgallant.ai", "the API name")
	flag.StringVar(&c.zone, "zone", "vgallant.ai", "the zone apex (CAA is watched from the name up to here)")
	flag.StringVar(&c.store, "store", "/srv/vpc/transparency", "evidence store directory")
	flag.StringVar(&brokers, "brokers", "", "broker host:port list (empty: none running)")
	flag.StringVar(&mrc, "broker-mrconfigid", "", "published broker releases' MRCONFIGIDs (hex, comma-separated)")
	flag.StringVar(&c.audit, "audit", "", "vpc-audit binary (empty: no CT audit)")
	flag.DurationVar(&c.auditEvery, "audit-every", time.Hour, "time between CT audits")
	flag.StringVar(&c.mailEnv, "mail-env", "", "SMTP settings file: SMTP_HOST, SMTP_PORT (implicit TLS), SMTP_USER, SMTP_PASS, MAIL_FROM")
	flag.StringVar(&c.to, "to", "security@vgallant.ai", "alert recipient")
	flag.StringVar(&c.stateDir, "state", filepath.Join(home, ".local", "state", "vpc-watch"), "state directory")
	flag.BoolVar(&c.dryMail, "dry-mail", false, "print alerts instead of mailing them")
	flag.StringVar(&c.pccs, "pccs", "https://localhost:8081", "the host PCCS (empty: not watched)")
	flag.StringVar(&c.fmspc, "pccs-fmspc", "00A06D080000", "the platform's FMSPC (its TDX TCB info is watched)")
	flag.DurationVar(&c.pccsWarn, "pccs-warn", 7*24*time.Hour, "alert when PCCS data expires within this")
	flag.BoolVar(&c.upstream, "upstream", true, "watch Intel's TCB evaluations and the components' advisories")
	var repos string
	flag.StringVar(&repos, "advisory-repos", defaultAdvisoryRepos, "GitHub repositories whose security advisories are watched")
	flag.DurationVar(&c.upstreamEvery, "upstream-every", 6*time.Hour, "time between reads of Intel's TCB evaluations and the advisories")
	testMail := flag.Bool("test-mail", false, "send one test alert and exit (proves the mail path; no pass, no state)")
	flag.Parse()
	if *testMail {
		if err := sendMail(c, []string{"TEST: alert path check at " + time.Now().UTC().Format(time.RFC3339) +
			"\nNothing is wrong. This message proves that the monitor's alerts reach this mailbox."}); err != nil {
			fmt.Fprintln(os.Stderr, "test mail:", err)
			os.Exit(1)
		}
		fmt.Println("test mail sent to", c.to)
		return
	}
	if brokers != "" {
		c.brokers = strings.Split(brokers, ",")
	}
	if mrc != "" {
		c.brokerMRC = strings.Split(strings.ToLower(mrc), ",")
	}
	if repos != "" {
		c.advisoryRepos = strings.Split(repos, ",")
	}
	c.tcbFloor = tdxq.MinTCBEvaluation
	log := slog.New(slog.NewJSONHandler(os.Stderr, nil))
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()
	if err := run(ctx, log, c); err != nil {
		log.Error("pass failed", "err", err)
		os.Exit(1)
	}
}

// state is kept between passes.
type state struct {
	CAA       map[string][]string  `json:"caa"`        // name → sorted records, last agreed view
	Since     map[string]time.Time `json:"since"`      // condition key → first seen
	Sent      map[string]time.Time `json:"sent"`       // condition key → last alert
	Messages  map[string]string    `json:"messages"`   // condition key → text of the last alert
	Audit     map[string]string    `json:"audit"`      // audit conditions, kept between audits
	LastAudit time.Time            `json:"last_audit"` // when vpc-audit last ran

	Upstream     map[string]string   `json:"upstream"`      // Intel/advisory conditions, kept between reads
	LastUpstream time.Time           `json:"last_upstream"` // when they were last read
	IntelTCB     int                 `json:"intel_tcb"`     // newest Intel TCB evaluation seen
	Advisories   map[string][]string `json:"advisories"`    // repository → advisory IDs seen
}

type condition struct {
	text  string
	grace time.Duration
}

func run(ctx context.Context, log *slog.Logger, c config) error {
	if err := os.MkdirAll(c.stateDir, 0o700); err != nil {
		return err
	}
	sp := filepath.Join(c.stateDir, "state.json")
	st := &state{}
	if b, err := os.ReadFile(sp); err == nil {
		_ = json.Unmarshal(b, st)
	}
	for _, m := range []*map[string]time.Time{&st.Since, &st.Sent} {
		if *m == nil {
			*m = map[string]time.Time{}
		}
	}
	if st.CAA == nil {
		st.CAA = map[string][]string{}
	}
	if st.Messages == nil {
		st.Messages = map[string]string{}
	}
	if st.Audit == nil {
		st.Audit = map[string]string{}
	}
	if st.Upstream == nil {
		st.Upstream = map[string]string{}
	}
	if st.Advisories == nil {
		st.Advisories = map[string][]string{}
	}
	conds := map[string]condition{}
	var events []string // one-shot alerts

	// 1. CAA.
	accounts, gerr := genesisAccounts(ctx, c)
	if gerr != nil {
		conds["genesis-unreadable"] = condition{"broker genesis records could not be read: " + gerr.Error(), 30 * time.Minute}
	}
	for _, n := range climb(c.name, c.zone) {
		cf, err1 := doh(ctx, "https://cloudflare-dns.com/dns-query", n)
		gg, err2 := doh(ctx, "https://dns.google/resolve", n)
		if err1 != nil || err2 != nil {
			conds["caa-unreadable:"+n] = condition{fmt.Sprintf("CAA for %s could not be read: %v %v", n, err1, err2), 30 * time.Minute}
			continue
		}
		if !slices.Equal(cf, gg) {
			conds["caa-resolvers:"+n] = condition{fmt.Sprintf("resolvers disagree on CAA for %s:\n  Cloudflare %q\n  Google %q", n, cf, gg), 30 * time.Minute}
			continue
		}
		if old, seen := st.CAA[n]; seen && !slices.Equal(old, cf) {
			events = append(events, fmt.Sprintf("CAA changed on %s\n  was %q\n  now %q", n, old, cf))
		}
		st.CAA[n] = cf
		if n == c.name {
			for k, v := range checkCAA(cf, accounts, gerr == nil) {
				conds[k] = condition{v, 15 * time.Minute}
			}
		}
	}

	// 2. Brokers.
	if len(c.brokers) == 0 {
		conds["no-broker"] = condition{"no broker is running: nothing renews certificates", 30 * time.Minute}
	}
	answered := 0
	for _, b := range c.brokers {
		h, err := healthz(ctx, b)
		if err != nil {
			conds["broker-unreachable:"+b] = condition{fmt.Sprintf("broker %s does not answer /healthz: %v", b, err), 30 * time.Minute}
			continue
		}
		answered++
		if h.PushError != "" {
			conds["records-push:"+h.Broker] = condition{fmt.Sprintf("broker %s cannot push its records: %s", h.Broker, h.PushError), 15 * time.Minute}
		}
		for slot, s := range h.Slots {
			if s.Disagree {
				conds["disagree:"+h.Broker+":"+slot] = condition{fmt.Sprintf("verifiers disagree on slot %s (broker %s, %s): %s", slot, h.Broker, s.At.Format(time.RFC3339), s.Result), 0}
			}
		}
	}
	if len(c.brokers) > 0 && answered == 0 {
		conds["no-broker"] = condition{"no broker answers /healthz", 30 * time.Minute}
	}

	// 3. CT audit (hourly; its conditions persist until the next audit).
	if c.audit != "" && time.Since(st.LastAudit) >= c.auditEvery {
		st.Audit = runAudit(ctx, c)
		st.LastAudit = time.Now()
	}
	for k, v := range st.Audit {
		g := time.Duration(0)
		if k == "ct-incomplete" {
			g = 6 * time.Hour
		}
		conds[k] = condition{v, g}
	}

	// 4. The host PCCS (every pass: it is local).
	if c.pccs != "" {
		exp, errs := pccsExpiry(ctx, c.pccs, c.fmspc)
		for k, v := range pccsConditions(exp, errs, time.Now(), c.pccsWarn) {
			conds[k] = v
		}
	}

	// 5. Intel's TCB evaluations and the components' advisories (every few
	// hours; their conditions persist until the next read).
	if c.upstream && time.Since(st.LastUpstream) >= c.upstreamEvery {
		st.Upstream, events = readUpstream(ctx, c, st, events)
		st.LastUpstream = time.Now()
	}
	for k, v := range st.Upstream {
		g := time.Duration(0)
		if strings.Contains(k, "unreadable") {
			g = 12 * time.Hour
		}
		conds[k] = condition{v, g}
	}

	// 6. Alert.
	now := time.Now()
	var out []string
	for _, e := range events {
		out = append(out, "EVENT: "+e)
	}
	keys := make([]string, 0, len(conds))
	for k := range conds {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		cd := conds[k]
		if _, ok := st.Since[k]; !ok {
			st.Since[k] = now
		}
		if now.Sub(st.Since[k]) < cd.grace {
			continue
		}
		if last, ok := st.Sent[k]; !ok || now.Sub(last) >= 24*time.Hour || st.Messages[k] != cd.text {
			out = append(out, "ALERT: "+cd.text)
			st.Sent[k], st.Messages[k] = now, cd.text
		}
	}
	for k := range st.Since {
		if _, ok := conds[k]; ok {
			continue
		}
		if _, sent := st.Sent[k]; sent {
			out = append(out, "RESOLVED: "+st.Messages[k])
		}
		delete(st.Since, k)
		delete(st.Sent, k)
		delete(st.Messages, k)
	}
	for _, o := range out {
		log.Warn("monitor", "alert", o)
	}
	log.Info("pass", "conditions", len(conds), "events", len(events), "mailed", len(out))
	if len(out) > 0 {
		if err := sendMail(c, out); err != nil {
			return fmt.Errorf("mail: %w (state not saved, so the alerts repeat next pass)", err)
		}
	}
	b, _ := json.MarshalIndent(st, "", " ")
	tmp := sp + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, sp)
}

// readUpstream reads Intel's TCB evaluation numbers and every watched
// repository's advisories. It returns the standing conditions and adds an
// event for each new evaluation and each advisory not seen before (on a
// repository's first read, only those published in the last 30 days).
func readUpstream(ctx context.Context, c config, st *state, events []string) (map[string]string, []string) {
	conds := map[string]string{}
	if evs, err := intelEvaluations(ctx); err != nil {
		conds["intel-tcb-unreadable"] = "Intel's TCB evaluation numbers could not be read: " + err.Error()
	} else {
		top := evs[0]
		day := top.Recovery.UTC().Format("2 Jan 2006")
		if st.IntelTCB != 0 && top.Number > st.IntelTCB {
			events = append(events, fmt.Sprintf("Intel published TCB evaluation %d (TCB recovery of %s). "+
				"Read its Intel security advisories and plan the platform update (docs/ADVISORIES.md)", top.Number, day))
		}
		st.IntelTCB = top.Number
		if top.Number > c.tcbFloor {
			conds["tcb-floor"] = fmt.Sprintf("Intel's newest TCB evaluation is %d (TCB recovery of %s), above the quote floor %d. "+
				"Update the platform to that recovery (BIOS with its TDX module and microcode), then raise tdxq.MinTCBEvaluation "+
				"and Trustee's tcb_update_type (docs/ADVISORIES.md)", top.Number, day, c.tcbFloor)
		}
	}
	for _, repo := range c.advisoryRepos {
		as, err := repoAdvisories(ctx, repo)
		if err != nil {
			conds["advisories-unreadable:"+repo] = fmt.Sprintf("the security advisories of %s could not be read: %v", repo, err)
			continue
		}
		seen, first := st.Advisories[repo], st.Advisories[repo] == nil
		ids := slices.Clone(seen)
		for _, a := range as {
			if slices.Contains(seen, a.ID) {
				continue
			}
			ids = append(ids, a.ID)
			if first && time.Since(a.Published) > 30*24*time.Hour {
				continue
			}
			id := a.ID
			if a.CVE != "" {
				id += " / " + a.CVE
			}
			events = append(events, fmt.Sprintf("new %s security advisory %s (%s, published %s): %s\n  %s\n"+
				"  Assess it against the running releases (docs/ADVISORIES.md)", repo, id, a.Severity,
				a.Published.UTC().Format("2 Jan 2006"), strings.TrimSpace(a.Summary), a.URL))
		}
		sort.Strings(ids)
		if ids == nil {
			ids = []string{}
		}
		st.Advisories[repo] = ids
	}
	return conds, events
}

// climb lists name and every name above it down to the zone apex: the CAA
// tree a CA walks (RFC 8659 §3), which also decides wildcards one level up.
func climb(name, zone string) []string {
	var ns []string
	for n := name; ; {
		ns = append(ns, n)
		if n == zone {
			return ns
		}
		_, p, ok := strings.Cut(n, ".")
		if !ok || !strings.HasSuffix(p, zone) {
			return ns
		}
		n = p
	}
}

// doh reads CAA records for name through a DNS-over-HTTPS JSON API.
func doh(ctx context.Context, base, name string) ([]string, error) {
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, base+"?type=CAA&name="+url.QueryEscape(name), nil)
	req.Header.Set("Accept", "application/dns-json")
	resp, err := (&http.Client{Timeout: 20 * time.Second}).Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var r struct {
		Status int `json:"Status"`
		Answer []struct {
			Type int    `json:"type"`
			Data string `json:"data"`
		} `json:"Answer"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&r); err != nil {
		return nil, err
	}
	if r.Status != 0 && r.Status != 3 {
		return nil, fmt.Errorf("DNS status %d", r.Status)
	}
	var out []string
	for _, a := range r.Answer {
		if a.Type == 257 {
			out = append(out, a.Data)
		}
	}
	sort.Strings(out)
	return out, nil
}

// caaRecord parses `0 issue "letsencrypt.org; accounturi=…"`.
func caaRecord(s string) (tag, value string, ok bool) {
	f := strings.SplitN(s, " ", 3)
	if len(f) != 3 {
		return "", "", false
	}
	v := f[2]
	if len(v) < 2 || v[0] != '"' || v[len(v)-1] != '"' {
		return "", "", false
	}
	return strings.ToLower(f[1]), v[1 : len(v)-1], true
}

// checkCAA: every issue names an account a verifying broker genesis holds,
// with tls-alpn-01 only; issuewild ";" is present.
func checkCAA(recs []string, accounts map[string]string, known bool) map[string]string {
	bad := map[string]string{}
	wild := false
	for _, r := range recs {
		tag, v, ok := caaRecord(r)
		if !ok {
			bad["caa-parse:"+r] = "CAA record does not parse: " + r
			continue
		}
		switch tag {
		case "issuewild":
			wild = wild || strings.TrimSpace(v) == ";"
			if strings.TrimSpace(v) != ";" {
				bad["caa-issuewild"] = "CAA issuewild allows a CA: " + r
			}
		case "issue":
			params := map[string]string{}
			parts := strings.Split(v, ";")
			for _, p := range parts[1:] {
				k, val, _ := strings.Cut(strings.TrimSpace(p), "=")
				params[strings.ToLower(k)] = val
			}
			acct := params["accounturi"]
			switch {
			case strings.TrimSpace(parts[0]) == "":
				// issue ";" (no CA): fine
			case acct == "":
				bad["caa-noaccount:"+r] = "CAA issue without accounturi: " + r
			case params["validationmethods"] != "tls-alpn-01":
				bad["caa-method:"+r] = "CAA issue without validationmethods=tls-alpn-01: " + r
			case known && accounts[acct] == "":
				bad["caa-account:"+acct] = "CAA names an ACME account that no verifying broker genesis holds: " + acct
			}
		}
	}
	if !wild {
		bad["caa-issuewild"] = `CAA has no issuewild ";"`
	}
	return bad
}

// genesisAccounts reads the latest genesis record of each broker from the
// store and keeps the accounts of those that verify now and run a published
// broker release: account URI → broker.
func genesisAccounts(ctx context.Context, c config) (map[string]string, error) {
	d := store.Dir(c.store)
	ix, err := store.ReadIndex(d)
	if err != nil {
		return nil, err
	}
	latest := map[string]store.Entry{}
	for _, e := range ix.Records {
		if e.Type == "genesis" && e.Time.After(latest[e.Broker].Time) {
			latest[e.Broker] = e
		}
	}
	out := map[string]string{}
	getter := &appraise.Cache{}
	for broker, e := range latest {
		b, err := store.Blob(d, e.SHA256)
		if err != nil {
			return nil, err
		}
		var env dsse.Envelope
		if err := json.Unmarshal(b, &env); err != nil {
			return nil, err
		}
		g, err := record.CheckGenesis(ctx, &env, func(h string) ([]byte, error) { return store.Blob(d, h) }, getter, time.Time{})
		if err != nil || !slices.Contains(c.brokerMRC, g.Measurements.MRConfigID) {
			continue // its accounts are not vouched for: CAA naming them alerts
		}
		for _, a := range g.Broker.Accounts {
			out[a.URL] = broker
		}
	}
	return out, nil
}

type health struct {
	Broker    string `json:"broker"`
	PushError string `json:"records_push_error"`
	Slots     map[string]struct {
		Result   string    `json:"result"`
		At       time.Time `json:"at"`
		Disagree bool      `json:"checkers_disagree"`
	} `json:"slots"`
}

// healthz reads a broker's status. It is information only (the broker's TLS
// key is not checked here; the records are what is verified).
func healthz(ctx context.Context, addr string) (*health, error) {
	var got [32]byte
	hc := &http.Client{Timeout: 20 * time.Second, Transport: &http.Transport{TLSClientConfig: tlsid.PinnedClientConfig([32]byte{}, &got)}}
	defer hc.CloseIdleConnections()
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, "https://"+addr+"/healthz", nil)
	resp, err := hc.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return nil, fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	var h health
	return &h, json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&h)
}

// runAudit runs vpc-audit and turns its report into conditions.
func runAudit(ctx context.Context, c config) map[string]string {
	args := []string{"-json", "-store", c.store, "-domain", c.name, "-broker-mrconfigid", strings.Join(c.brokerMRC, ",")}
	out, err := exec.CommandContext(ctx, c.audit, args...).Output()
	var rep struct {
		Result       string            `json:"result"`
		CTErrors     map[string]string `json:"ct_errors"`
		StoreError   string            `json:"store_error"`
		Certificates []struct {
			Verdict string   `json:"verdict"`
			Serial  string   `json:"serial"`
			Names   []string `json:"names"`
			Issuer  string   `json:"issuer"`
			Why     string   `json:"why"`
		} `json:"certificates"`
	}
	conds := map[string]string{}
	if jerr := json.Unmarshal(out, &rep); jerr != nil {
		conds["ct-incomplete"] = fmt.Sprintf("the CT audit did not run: %v %v", err, jerr)
		return conds
	}
	for _, f := range rep.Certificates {
		if f.Verdict == "FAIL" {
			conds["ct:"+f.Serial] = fmt.Sprintf("CT shows a certificate without a verifying record: serial %s %v (%s): %s", f.Serial, f.Names, f.Issuer, f.Why)
		}
	}
	if rep.Result == "INCOMPLETE" {
		conds["ct-incomplete"] = fmt.Sprintf("the CT audit is incomplete: CT %v store %q", rep.CTErrors, rep.StoreError)
	}
	return conds
}

func readEnv(path string) (map[string]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	env := map[string]string{}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		l := strings.TrimSpace(sc.Text())
		if l == "" || strings.HasPrefix(l, "#") {
			continue
		}
		k, v, ok := strings.Cut(strings.TrimPrefix(l, "export "), "=")
		if ok {
			env[k] = strings.Trim(v, `"'`)
		}
	}
	return env, sc.Err()
}

// sendMail sends one message listing the alerts (SMTP with implicit TLS,
// RFC 8314).
func sendMail(c config, lines []string) error {
	subject := "VGAIN Private Compute monitor: " + strings.SplitN(lines[0], "\n", 2)[0]
	body := strings.Join(lines, "\n\n") + "\n"
	if c.dryMail || c.mailEnv == "" {
		fmt.Printf("To: %s\nSubject: %s\n\n%s", c.to, subject, body)
		return nil
	}
	env, err := readEnv(c.mailEnv)
	if err != nil {
		return err
	}
	from, err := mail.ParseAddress(env["MAIL_FROM"])
	if err != nil {
		return fmt.Errorf("MAIL_FROM: %w", err)
	}
	host, port := env["SMTP_HOST"], env["SMTP_PORT"]
	if host == "" || port == "" {
		return errors.New("no SMTP host")
	}
	conn, err := tls.DialWithDialer(&net.Dialer{Timeout: 30 * time.Second}, "tcp", net.JoinHostPort(host, port), &tls.Config{ServerName: host, MinVersion: tls.VersionTLS12})
	if err != nil {
		return err
	}
	cl, err := smtp.NewClient(conn, host)
	if err != nil {
		conn.Close()
		return err
	}
	defer cl.Close()
	if err := cl.Auth(smtp.PlainAuth("", env["SMTP_USER"], env["SMTP_PASS"], host)); err != nil {
		return err
	}
	if err := cl.Mail(from.Address); err != nil {
		return err
	}
	if err := cl.Rcpt(c.to); err != nil {
		return err
	}
	w, err := cl.Data()
	if err != nil {
		return err
	}
	msg := fmt.Sprintf("From: %s\r\nTo: %s\r\nSubject: %s\r\nDate: %s\r\nMIME-Version: 1.0\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n%s",
		from.String(), c.to, subject, time.Now().Format(time.RFC1123Z), strings.ReplaceAll(body, "\n", "\r\n"))
	if _, err := io.WriteString(w, msg); err != nil {
		return err
	}
	if err := w.Close(); err != nil {
		return err
	}
	return cl.Quit()
}
