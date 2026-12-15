package main

// Revocation of the certificates a release is configured to end.
//
// VPC_REVOKE, part of the measured configuration so customers can read it,
// lists certificates by the SHA-256 of their DER encoding, with their serial
// for readers. POST /v1/revoke carries the certificates themselves (PEM) and
// starts one run:
//
//  1. Each certificate must be on the list, unexpired, and for names under
//     the domain only.
//  2. Under the issuance lock, every running slot is probed. A certificate
//     a slot serves is never revoked.
//  3. The broker's account at the CA that issued each certificate (named by
//     its issuer; the primary CA's for one from neither) proves control of
//     every name with TLS-ALPN-01 (RFC 8737) through the shared responder. The order is
//     never finalized, so nothing is issued. An account that holds valid
//     authorizations for all of a certificate's identifiers may revoke it
//     (RFC 8555 §7.6).
//  4. Each certificate is revoked with reason cessationOfOperation (RFC 5280
//     §5.3.1, code 5). Let's Encrypt records that reason for any revocation
//     by an account other than the one that ordered the certificate, so the
//     broker asks for it.
//  5. The authorizations are deactivated (RFC 8555 §7.5.2).
//
// The CA checks CAA when it validates, so a run succeeds only once CAA names
// this broker's account. A failed run is not retried by itself, and runs
// start at least revokeGap apart, so an early trigger costs at most one
// failed validation per name per gap, within the CA's limit of five an hour.
// Starting a run needs no credential: it can revoke only what the measured
// list names.

import (
	"context"
	"crypto/sha256"
	"crypto/x509"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/go-acme/lego/v5/acme"
	"github.com/go-acme/lego/v5/acme/api"
	"github.com/go-acme/lego/v5/challenge"

	"github.com/vgallant-ai/vgain-private-compute/internal/httpx"
	"github.com/vgallant-ai/vgain-private-compute/internal/issue"
)

const (
	revokeGap     = 20 * time.Minute
	revokeLockTTL = 15 * time.Minute
	revokeReason  = 5 // cessationOfOperation
)

// revokePoll is how often a pending authorization is polled (tests shorten it).
var revokePoll = 3 * time.Second

// Revocation is one entry of VPC_REVOKE.
type Revocation struct {
	SHA256 string `json:"sha256"` // of the certificate's DER encoding
	Serial string `json:"serial"` // lowercase hex, as CT monitors show it
}

var (
	hex64    = regexp.MustCompile(`^[0-9a-f]{64}$`)
	serialRE = regexp.MustCompile(`^[0-9a-f]{1,40}$`)
)

// parseRevoke reads VPC_REVOKE. Unset means nothing to revoke.
func parseRevoke(s string) ([]Revocation, error) {
	if s == "" {
		return nil, nil
	}
	var rs []Revocation
	if err := json.Unmarshal([]byte(s), &rs); err != nil {
		return nil, fmt.Errorf("VPC_REVOKE: %w", err)
	}
	seen := map[string]bool{}
	for _, r := range rs {
		if !hex64.MatchString(r.SHA256) || !serialRE.MatchString(r.Serial) || seen[r.SHA256] {
			return nil, fmt.Errorf("VPC_REVOKE: entry %+v: want a unique lowercase hex sha256 and serial", r)
		}
		seen[r.SHA256] = true
	}
	return rs, nil
}

// revokeState is what /healthz reports for one listed certificate.
type revokeState struct {
	Serial string    `json:"serial"`
	Result string    `json:"result"` // listed, revoked, already revoked, or why not
	At     time.Time `json:"at,omitzero"`
}

func certSHA(c *x509.Certificate) string {
	h := sha256.Sum256(c.Raw)
	return hex.EncodeToString(h[:])
}

func under(domain, name string) bool {
	n := strings.ToLower(strings.TrimSuffix(name, "."))
	return n == domain || strings.HasSuffix(n, "."+domain)
}

// revocable parses the request's certificates and checks each against the
// list: listed, the listed serial, names under the domain, unexpired.
func (b *broker) revocable(body []byte, now time.Time) ([]*x509.Certificate, error) {
	listed := map[string]string{}
	for _, r := range b.cfg.Revoke {
		listed[r.SHA256] = r.Serial
	}
	var out []*x509.Certificate
	seen := map[string]bool{}
	for rest := body; ; {
		var blk *pem.Block
		blk, rest = pem.Decode(rest)
		if blk == nil {
			break
		}
		if blk.Type != "CERTIFICATE" {
			continue
		}
		c, err := x509.ParseCertificate(blk.Bytes)
		if err != nil {
			return nil, err
		}
		h, serial := certSHA(c), c.SerialNumber.Text(16)
		want, ok := listed[h]
		switch {
		case !ok:
			return nil, fmt.Errorf("certificate %s (sha256 %s) is not on this release's list", serial, h)
		case want != serial:
			return nil, fmt.Errorf("certificate sha256 %s has serial %s, the list says %s", h, serial, want)
		case !now.Before(c.NotAfter):
			return nil, fmt.Errorf("certificate %s has expired", serial)
		case len(c.DNSNames) == 0 || len(c.IPAddresses)+len(c.EmailAddresses)+len(c.URIs) > 0:
			return nil, fmt.Errorf("certificate %s: want DNS names only", serial)
		}
		for _, n := range c.DNSNames {
			if !under(b.cfg.Domain, n) {
				return nil, fmt.Errorf("certificate %s names %s, outside %s", serial, n, b.cfg.Domain)
			}
		}
		if !seen[h] {
			seen[h] = true
			out = append(out, c)
		}
	}
	if len(out) == 0 {
		return nil, errors.New("send the certificates to revoke as PEM")
	}
	return out, nil
}

// handleRevoke starts a run for the listed certificates in the request.
func (b *broker) handleRevoke(ctx context.Context) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if len(b.cfg.Revoke) == 0 {
			httpx.Error(w, 404, "invalid_request_error", "nothing_to_revoke", "This release revokes no certificates.")
			return
		}
		body, err := io.ReadAll(io.LimitReader(r.Body, 1<<20))
		if err != nil {
			httpx.Error(w, 400, "invalid_request_error", "unreadable", "The request body could not be read.")
			return
		}
		certs, err := b.revocable(body, time.Now())
		if err != nil {
			httpx.Error(w, 400, "invalid_request_error", "not_revocable", err.Error())
			return
		}
		code, msg, left := b.startRevoke(certs, time.Now())
		switch code {
		case http.StatusAccepted:
			var serials []string
			for _, c := range left {
				serials = append(serials, c.SerialNumber.Text(16))
			}
			go b.revoke(ctx, left)
			httpx.JSON(w, code, map[string]any{"started": serials})
		case http.StatusOK:
			httpx.JSON(w, code, map[string]any{"result": msg})
		default:
			httpx.Error(w, code, "invalid_request_error", "revoke_refused", msg)
		}
	}
}

// startRevoke admits one run at a time, revokeGap apart, once the accounts
// exist; it drops certificates already revoked.
func (b *broker) startRevoke(certs []*x509.Certificate, now time.Time) (int, string, []*x509.Certificate) {
	b.mu.Lock()
	defer b.mu.Unlock()
	switch {
	case b.stage != "ready":
		return http.StatusServiceUnavailable, "The broker is still starting.", nil
	case b.revoking:
		return http.StatusConflict, "A revocation run is in progress.", nil
	case !b.revokeAt.IsZero() && now.Before(b.revokeAt.Add(revokeGap)):
		return http.StatusTooManyRequests, "The next run may start at " + b.revokeAt.Add(revokeGap).UTC().Format(time.RFC3339) + ".", nil
	}
	var left []*x509.Certificate
	for _, c := range certs {
		if r := b.revokes[certSHA(c)].Result; r != "revoked" && r != "already revoked" {
			left = append(left, c)
		}
	}
	if len(left) == 0 {
		return http.StatusOK, "nothing left to revoke", nil
	}
	b.revoking, b.revokeAt, b.revokeErr = true, now, ""
	return http.StatusAccepted, "", left
}

func (b *broker) setRevoke(h, result string) {
	b.mu.Lock()
	st := b.revokes[h]
	st.Result, st.At = result, time.Now().UTC()
	b.revokes[h] = st
	b.mu.Unlock()
	b.log.Info("revocation", "sha256", h, "serial", st.Serial, "result", result)
}

func (b *broker) revoke(ctx context.Context, certs []*x509.Certificate) {
	ctx, cancel := context.WithTimeout(ctx, revokeLockTTL-time.Minute)
	defer cancel()
	err := b.revokeRun(ctx, certs)
	b.mu.Lock()
	b.revoking = false
	if err != nil {
		b.revokeErr = err.Error()
	}
	b.mu.Unlock()
	if err != nil {
		b.log.Warn("revocation run failed", "err", err)
	}
}

func (b *broker) revokeRun(ctx context.Context, certs []*x509.Certificate) error {
	var lock *issue.Lock
	for lock == nil {
		var err error
		if lock, err = issue.TryLock(ctx, b.rdb, "vpc:acme:lock", revokeLockTTL); err != nil {
			return err
		}
		if lock == nil {
			select {
			case <-ctx.Done():
				return errors.New("the issuance lock stayed taken")
			case <-time.After(15 * time.Second):
			}
		}
	}
	defer lock.Unlock(context.Background())

	// Never a certificate a slot serves. A running slot that cannot be read
	// stops the run.
	served := map[string]string{}
	for _, s := range b.cfg.Slots {
		p, err := b.probe(ctx, s)
		if err != nil {
			return fmt.Errorf("slot %s could not be checked: %w", s, err)
		}
		if p != nil && len(p.Chain) > 0 {
			served[certSHA(p.Chain[0])] = s
		}
	}
	var todo []*x509.Certificate
	for _, c := range certs {
		if s, ok := served[certSHA(c)]; ok {
			b.setRevoke(certSHA(c), "refused: slot "+s+" serves it")
			continue
		}
		todo = append(todo, c)
	}
	if len(todo) == 0 {
		return nil
	}
	b.mu.Lock()
	accts := slices.Clone(b.accounts)
	b.mu.Unlock()
	if len(accts) == 0 {
		return errors.New("no ACME account registered yet")
	}
	var errs []error
	for _, g := range revokeGroups(todo, accts) {
		core, err := api.New(&http.Client{Timeout: 60 * time.Second}, "vgain-private-compute-broker", g.acct.Directory, g.acct.URL, g.acct.User.Key)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		res, err := revokeAt(ctx, core, b.alpn, g.certs)
		for _, h := range slices.Sorted(maps.Keys(res)) {
			b.setRevoke(h, res[h])
		}
		if err != nil {
			errs = append(errs, fmt.Errorf("%s: %w", g.acct.Directory, err))
		}
	}
	return errors.Join(errs...)
}

type revokeGroup struct {
	acct  *issue.Account
	certs []*x509.Certificate
}

// revokeGroups sends each certificate to the CA that issued it: only that CA
// can revoke it. One from neither CA goes to the primary, as before.
func revokeGroups(certs []*x509.Certificate, accts []*issue.Account) []revokeGroup {
	var gs []revokeGroup
	for _, a := range accts {
		var mine []*x509.Certificate
		for _, c := range certs {
			if ia := issuerAccount(c, accts); ia == a || (ia == nil && a == accts[0]) {
				mine = append(mine, c)
			}
		}
		if len(mine) > 0 {
			gs = append(gs, revokeGroup{a, mine})
		}
	}
	return gs
}

// revokeAt proves control of every name the certificates carry, revokes
// each, and returns each one's result by SHA-256.
func revokeAt(ctx context.Context, core *api.Core, p challenge.Provider, certs []*x509.Certificate) (map[string]string, error) {
	var names []string
	for _, c := range certs {
		for _, n := range c.DNSNames {
			if n = strings.ToLower(n); !slices.Contains(names, n) {
				names = append(names, n)
			}
		}
	}
	slices.Sort(names)
	order, err := core.Orders.New(ctx, names, nil)
	if err != nil {
		return nil, fmt.Errorf("order (never finalized): %w", err)
	}
	defer func() {
		dctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), time.Minute)
		defer cancel()
		for _, u := range order.Authorizations {
			_ = core.Authorizations.Deactivate(dctx, u)
		}
	}()
	for _, u := range order.Authorizations {
		if err := authorize(ctx, core, p, u); err != nil {
			return nil, err
		}
	}
	out := map[string]string{}
	failed := 0
	reason := uint(revokeReason)
	for _, c := range certs {
		err := core.Certificates.Revoke(ctx, acme.RevokeCertMessage{
			Certificate: base64.RawURLEncoding.EncodeToString(c.Raw), Reason: &reason})
		var pd *acme.ProblemDetails
		switch {
		case err == nil:
			out[certSHA(c)] = "revoked"
		case errors.As(err, &pd) && pd.Type == acme.AlreadyRevokedErrorType:
			out[certSHA(c)] = "already revoked"
		default:
			out[certSHA(c)] = "error: " + err.Error()
			failed++
		}
	}
	if failed > 0 {
		return out, fmt.Errorf("%d of %d certificates not revoked", failed, len(certs))
	}
	return out, nil
}

// authorize completes one authorization with TLS-ALPN-01.
func authorize(ctx context.Context, core *api.Core, p challenge.Provider, u string) error {
	az, err := core.Authorizations.Get(ctx, u)
	if err != nil {
		return err
	}
	name := az.Identifier.Value
	switch az.Status {
	case acme.StatusValid:
		return nil
	case acme.StatusPending:
	default:
		return fmt.Errorf("%s: authorization %s", name, az.Status)
	}
	i := slices.IndexFunc(az.Challenges, func(c acme.Challenge) bool { return c.Type == string(challenge.TLSALPN01) })
	if i < 0 {
		return fmt.Errorf("%s: the CA offers no tls-alpn-01 challenge", name)
	}
	ch := az.Challenges[i]
	ka, err := core.GetKeyAuthorization(ch.Token)
	if err != nil {
		return err
	}
	if err := p.Present(ctx, name, ch.Token, ka); err != nil {
		return err
	}
	defer p.CleanUp(context.WithoutCancel(ctx), name, ch.Token, ka)
	c, err := core.Challenges.New(ctx, ch.URL)
	if err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	wait := max(c.RetryAfter, revokePoll)
	deadline := time.Now().Add(3 * time.Minute)
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(wait):
		}
		if az, err = core.Authorizations.Get(ctx, u); err != nil {
			return err
		}
		switch az.Status {
		case acme.StatusValid:
			return nil
		case acme.StatusPending, acme.StatusProcessing:
			if time.Now().After(deadline) {
				return fmt.Errorf("%s: not validated within 3 minutes", name)
			}
		default:
			for _, c := range az.Challenges {
				if c.Error != nil {
					return fmt.Errorf("%s: authorization %s: %w", name, az.Status, c.Err())
				}
			}
			return fmt.Errorf("%s: authorization %s", name, az.Status)
		}
	}
}
