package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/x509"
	"encoding/asn1"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"
)

// ctCert is one issuance seen in CT: the final certificate when a source
// has it, else the precertificate (same serial, key, names and validity).
type ctCert struct {
	Cert    *x509.Certificate
	Precert bool
	Sources []string
}

// poison is the RFC 6962 §3.1 precertificate poison extension.
var poison = asn1.ObjectIdentifier{1, 3, 6, 1, 4, 1, 11129, 2, 4, 3}

func isPrecert(c *x509.Certificate) bool {
	for _, e := range c.Extensions {
		if e.Id.Equal(poison) {
			return true
		}
	}
	return false
}

func serialHex(c *x509.Certificate) string { return c.SerialNumber.Text(16) }

func spkiSHA256(c *x509.Certificate) string {
	s := sha256.Sum256(c.RawSubjectPublicKeyInfo)
	return hex.EncodeToString(s[:])
}

// certKey identifies an issuance: a certificate and its precertificate share
// serial, issuer and key.
func certKey(c *x509.Certificate) string {
	is := sha256.Sum256(c.RawIssuer)
	return serialHex(c) + "/" + hex.EncodeToString(is[:8]) + "/" + spkiSHA256(c)
}

// certSet merges what the CT sources return.
type certSet map[string]*ctCert

func (s certSet) add(der []byte, source string) error {
	c, err := x509.ParseCertificate(der)
	if err != nil {
		return fmt.Errorf("%s: certificate does not parse: %w", source, err)
	}
	pre := isPrecert(c)
	k := certKey(c)
	cur := s[k]
	if cur == nil {
		s[k] = &ctCert{Cert: c, Precert: pre, Sources: []string{source}}
		return nil
	}
	if cur.Precert && !pre {
		cur.Cert, cur.Precert = c, false
	}
	if !slices.Contains(cur.Sources, source) {
		cur.Sources = append(cur.Sources, source)
	}
	return nil
}

// names is every name the certificate could be presented for: its DNS SANs
// and, conservatively, its subject CN.
func names(c *x509.Certificate) []string {
	n := slices.Clone(c.DNSNames)
	if cn := c.Subject.CommonName; cn != "" && !slices.Contains(n, cn) {
		n = append(n, cn)
	}
	for i := range n {
		n[i] = strings.ToLower(strings.TrimSuffix(n[i], "."))
	}
	sort.Strings(n)
	return n
}

// covers says whether name can serve domain or a name under it: the domain
// itself, any sub-domain (or a wildcard below it), or a wildcard one label
// up (RFC 6125 §6.4.3: "*.private.vgallant.ai" covers "api.private.vgallant.ai").
func covers(name, domain string) bool {
	_, parent, _ := strings.Cut(domain, ".")
	return name == domain || strings.HasSuffix(name, "."+domain) || (parent != "" && name == "*."+parent)
}

func coversAny(c *x509.Certificate, domain string) bool {
	for _, n := range names(c) {
		if covers(n, domain) {
			return true
		}
	}
	return false
}

// stagingIssuer: Let's Encrypt's staging hierarchy names itself "(STAGING)";
// browsers do not trust it, so prod audits skip it (and say so).
func stagingIssuer(c *x509.Certificate) bool {
	if strings.Contains(c.Issuer.CommonName, "(STAGING)") {
		return true
	}
	for _, o := range c.Issuer.Organization {
		if strings.Contains(o, "(STAGING)") {
			return true
		}
	}
	return false
}

// fetch GETs u, retrying transient failures up to tries times. crt.sh
// answers the same query with 200, 404 or 502 at random, so for it a 404 is
// transient too (flaky404).
func fetch(ctx context.Context, hc *http.Client, u string, hdr http.Header, limit int64, tries int, flaky404 bool) ([]byte, error) {
	var last error
	for try := 0; try < tries; try++ {
		if try > 0 {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(time.Duration(min(try*try*3, 30)) * time.Second):
			}
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
		if err != nil {
			return nil, err
		}
		req.Header.Set("User-Agent", "vgain-private-compute-audit")
		for k, v := range hdr {
			req.Header[k] = v
		}
		resp, err := hc.Do(req)
		if err != nil {
			last = err
			continue
		}
		b, err := io.ReadAll(io.LimitReader(resp.Body, limit))
		resp.Body.Close()
		switch {
		case err != nil:
			last = err
		case resp.StatusCode == 200:
			return b, nil
		case resp.StatusCode == 429 || resp.StatusCode >= 500 || (flaky404 && resp.StatusCode == 404):
			last = fmt.Errorf("HTTP %d", resp.StatusCode)
		default:
			return nil, fmt.Errorf("HTTP %d: %.200s", resp.StatusCode, b)
		}
	}
	return nil, last
}

// certSpotter lists SSLMate Cert Spotter's issuances for domain, its
// sub-domains and wildcards matching it. Cert Spotter returns unexpired
// issuances only, with precertificates and certificates merged.
func certSpotter(ctx context.Context, hc *http.Client, domain, apiKey string, s certSet) (int, error) {
	var hdr http.Header
	if apiKey != "" {
		hdr = http.Header{"Authorization": {"Bearer " + apiKey}}
	}
	after, n := "", 0
	for page := 0; page < 200; page++ {
		q := url.Values{"domain": {domain}, "include_subdomains": {"true"}, "match_wildcards": {"true"}, "expand": {"cert_der"}}
		if after != "" {
			q.Set("after", after)
		}
		b, err := fetch(ctx, hc, "https://api.certspotter.com/v1/issuances?"+q.Encode(), hdr, 64<<20, 4, false)
		if err != nil {
			return n, fmt.Errorf("certspotter: %w", err)
		}
		var is []struct {
			ID      json.RawMessage `json:"id"`
			CertDER []byte          `json:"cert_der"`
		}
		if err := json.Unmarshal(b, &is); err != nil {
			return n, fmt.Errorf("certspotter: answer is not an issuance list: %w", err)
		}
		if len(is) == 0 {
			return n, nil
		}
		for _, i := range is {
			if len(i.CertDER) == 0 {
				return n, errors.New("certspotter: issuance without cert_der")
			}
			if err := s.add(i.CertDER, "certspotter"); err != nil {
				return n, err
			}
			n++
		}
		after = strings.Trim(string(is[len(is)-1].ID), `"`)
	}
	return n, errors.New("certspotter: more than 200 pages")
}

// crtsh lists crt.sh's entries (expired ones too) for domain, its
// sub-domains, and the wildcard one label up, then downloads each.
func crtsh(ctx context.Context, hc *http.Client, domain string, s certSet) (int, error) {
	_, parent, _ := strings.Cut(domain, ".")
	ids := map[int64]bool{}
	for _, q := range []string{domain, "%." + domain, "*." + parent} {
		b, err := fetch(ctx, hc, "https://crt.sh/?output=json&q="+url.QueryEscape(q), nil, 64<<20, 8, true)
		if err != nil {
			return 0, fmt.Errorf("crt.sh %s: %w", q, err)
		}
		var es []struct {
			ID int64 `json:"id"`
		}
		if err := json.Unmarshal(bytes.TrimSpace(b), &es); err != nil {
			return 0, fmt.Errorf("crt.sh %s: answer is not JSON", q)
		}
		for _, e := range es {
			ids[e.ID] = true
		}
	}
	keys := make([]int64, 0, len(ids))
	for id := range ids {
		keys = append(keys, id)
	}
	slices.Sort(keys)
	for _, id := range keys {
		b, err := fetch(ctx, hc, "https://crt.sh/?d="+strconv.FormatInt(id, 10), nil, 1<<20, 8, true)
		if err != nil {
			return 0, fmt.Errorf("crt.sh certificate %d: %w", id, err)
		}
		if blk, _ := pem.Decode(b); blk != nil {
			b = blk.Bytes
		}
		if err := s.add(b, "crt.sh"); err != nil {
			return 0, err
		}
	}
	return len(keys), nil
}

// pemFile adds the certificates in a PEM file (tests and staging rounds,
// whose CT logs public monitors may not index).
func pemFile(path string, s certSet) (int, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	n := 0
	for {
		var blk *pem.Block
		blk, b = pem.Decode(b)
		if blk == nil {
			return n, nil
		}
		if blk.Type != "CERTIFICATE" {
			continue
		}
		if err := s.add(blk.Bytes, "file"); err != nil {
			return n, err
		}
		n++
	}
}
