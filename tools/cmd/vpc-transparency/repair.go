package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"

	"github.com/vgallant-ai/vgain-private-compute/internal/record"
	"github.com/vgallant-ai/vgain-private-compute/tools/internal/store"
)

// repair stores every blob a published record names but the evidence store
// lacks, taking it from Valkey and checking its SHA-256 as publish does. A
// publisher built before a record gained a field can log the record without
// the blob only that field names (3 Dec 2026: the Trustee enclave's
// attestation); the record, its signature and its Rekor entry stay as they
// are. It returns the records it repaired, for checking again in full.
func (p *publisher) repair(ctx context.Context, ix *store.Index) (map[string]bool, error) {
	blobs := p.valkeyBlob(ctx)
	fixed := map[string]bool{}
	for _, e := range ix.Records {
		env, err := envelope(p.dir, e.SHA256)
		if err != nil {
			return nil, fmt.Errorf("published record %s: %w", e.SHA256, err)
		}
		st, err := record.Open(env)
		if err != nil {
			return nil, fmt.Errorf("published record %s: %w", e.SHA256, err)
		}
		var names []string
		switch st.PredicateType {
		case record.GenesisType:
			var g record.Genesis
			if err := json.Unmarshal(st.Predicate, &g); err != nil || g.Appraisal == nil {
				return nil, fmt.Errorf("published record %s: genesis predicate: %v", e.SHA256, err)
			}
			names = append(record.Referenced(g.Appraisal), g.StatementSHA256)
		case record.IssuanceType:
			var c record.Issuance
			if err := json.Unmarshal(st.Predicate, &c); err != nil || c.Appraisal == nil {
				return nil, fmt.Errorf("published record %s: issuance predicate: %v", e.SHA256, err)
			}
			names = append(record.Referenced(c.Appraisal), c.ChainSHA256)
		default:
			return nil, fmt.Errorf("published record %s: predicate type %q", e.SHA256, st.PredicateType)
		}
		for _, h := range names {
			_, err := store.Blob(p.dir, h)
			if err == nil {
				continue
			}
			if !errors.Is(err, fs.ErrNotExist) {
				return nil, fmt.Errorf("published record %s: %w", e.SHA256, err)
			}
			b, err := blobs(h)
			if err != nil {
				return nil, fmt.Errorf("published record %s names blob %s, in neither the store nor Valkey: %w", e.SHA256, h, err)
			}
			if record.SHA256Hex(b) != h {
				return nil, fmt.Errorf("published record %s: Valkey's blob %s has another SHA-256", e.SHA256, h)
			}
			if _, err := p.dir.PutBlob(b); err != nil {
				return nil, err
			}
			fixed[e.SHA256] = true
			p.log.Warn("blob restored", "record", e.SHA256, "blob", h)
		}
	}
	return fixed, nil
}

// recheck checks repaired issuance records in full against their genesis,
// at their record time. A failure is reported, not fatal: the record is
// already in the public log, where the auditor reports it too.
func (p *publisher) recheck(ctx context.Context, ix *store.Index, fixed map[string]bool) {
	blobs := func(h string) ([]byte, error) { return store.Blob(p.dir, h) }
	for _, e := range ix.Records {
		if !fixed[e.SHA256] || e.Type != "issuance" {
			continue
		}
		env, err := envelope(p.dir, e.SHA256)
		if err == nil {
			var st *record.Statement
			if st, err = record.Open(env); err == nil {
				var c record.Issuance
				if err = json.Unmarshal(st.Predicate, &c); err == nil {
					g := p.gens[c.Genesis]
					if g == nil {
						err = errors.New("its genesis is not published")
					} else {
						_, err = record.CheckIssuance(ctx, env, g, blobs, p.getter, e.Time)
					}
				}
			}
		}
		if err != nil {
			p.log.Error("published issuance record does not check", "record", e.SHA256, "err", err)
			continue
		}
		p.log.Info("repaired record checks", "record", e.SHA256)
	}
}
