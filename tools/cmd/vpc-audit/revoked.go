package main

// Revocation. A certificate that fails the audit but that its CA has revoked
// is reported REVOKED: it is listed with why it would fail, and it does not
// fail the result. Revocation is how a domain holder retires a certificate
// it cannot account for. Not every browser checks revocation, so the report
// keeps such certificates in view until they expire.
//
// The CA's CRL (RFC 5280 §5) decides. The issuer certificate comes from the
// certificate's AIA caIssuers URL and must have signed the certificate. The
// CRL comes from the certificate's CRL distribution point and must be signed
// by that issuer. Both are fetched over plain HTTP, as RFC 5280 intends: the
// signatures carry the trust. An entry stays on the CRL until the
// certificate has expired (RFC 5280 §3.3), so a listed serial counts
// whatever the CRL's age. A CRL that cannot be read leaves the verdict
// FAIL. certificateHold, a suspension, does not count.

import (
	"context"
	"crypto/x509"
	"encoding/pem"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// Revoked is the CRL entry that revoked a certificate.
type Revoked struct {
	At            time.Time `json:"at"`
	Reason        string    `json:"reason"`
	CRL           string    `json:"crl"`
	CRLThisUpdate time.Time `json:"crl_this_update"`
}

var reasonNames = map[int]string{0: "unspecified", 1: "keyCompromise", 2: "cACompromise", 3: "affiliationChanged",
	4: "superseded", 5: "cessationOfOperation", 6: "certificateHold", 8: "removeFromCRL", 9: "privilegeWithdrawn",
	10: "aACompromise"}

func reasonName(code int) string {
	if n, ok := reasonNames[code]; ok {
		return n
	}
	return fmt.Sprintf("reason %d", code)
}

func httpURL(u string) bool {
	return strings.HasPrefix(u, "http://") || strings.HasPrefix(u, "https://")
}

// revocation reads c's CRL: the entry if its CA revoked it, nil if the CRL
// does not list it.
func (a *auditor) revocation(ctx context.Context, c *x509.Certificate) (*Revoked, error) {
	hc := a.hc
	if hc == nil {
		hc = &http.Client{Timeout: 90 * time.Second}
	}
	var errs []error
	var issuer *x509.Certificate
	for _, u := range c.IssuingCertificateURL {
		if !httpURL(u) {
			continue
		}
		b, err := fetch(ctx, hc, u, nil, 1<<20, 3, false)
		if err == nil {
			if p, _ := pem.Decode(b); p != nil {
				b = p.Bytes
			}
			var ic *x509.Certificate
			if ic, err = x509.ParseCertificate(b); err == nil {
				if err = c.CheckSignatureFrom(ic); err == nil {
					issuer = ic
					break
				}
			}
		}
		errs = append(errs, fmt.Errorf("issuer %s: %w", u, err))
	}
	if issuer == nil {
		if len(errs) == 0 {
			return nil, errors.New("the certificate names no issuer URL")
		}
		return nil, errors.Join(errs...)
	}
	for _, u := range c.CRLDistributionPoints {
		if !httpURL(u) {
			continue
		}
		b, err := fetch(ctx, hc, u, nil, 64<<20, 3, false)
		if err == nil {
			var crl *x509.RevocationList
			if crl, err = x509.ParseRevocationList(b); err == nil {
				if err = crl.CheckSignatureFrom(issuer); err == nil {
					for _, e := range crl.RevokedCertificateEntries {
						if e.SerialNumber.Cmp(c.SerialNumber) == 0 && e.ReasonCode != 6 {
							return &Revoked{At: e.RevocationTime.UTC(), Reason: reasonName(e.ReasonCode), CRL: u,
								CRLThisUpdate: crl.ThisUpdate.UTC()}, nil
						}
					}
					return nil, nil
				}
			}
		}
		errs = append(errs, fmt.Errorf("CRL %s: %w", u, err))
	}
	if len(errs) == 0 {
		return nil, errors.New("the certificate names no CRL")
	}
	return nil, errors.Join(errs...)
}
