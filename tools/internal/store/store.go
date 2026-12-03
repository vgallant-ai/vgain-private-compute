// Package store is the evidence store: content-addressed blobs
// at sha256/<hex>, one Sigstore bundle per record at bundles/<hex>.json, and
// index.json, the list monitors start from. Rekor v2 has no search, and
// nothing here relies on Rekor v1's; leaving a record out of the index only
// causes an alarm, because the auditor starts from CT and needs a verifying
// record for every certificate.
package store

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// IndexFormat names this index layout.
const IndexFormat = "vgain-private-compute-transparency-index-v1"

// Index is index.json.
type Index struct {
	Format  string    `json:"format"`
	Updated time.Time `json:"updated"`
	Rekor   string    `json:"rekor"`
	Records []Entry   `json:"records"`
}

// Entry is one logged record.
type Entry struct {
	SHA256   string    `json:"record_sha256"` // the envelope JSON, a blob
	Type     string    `json:"type"`          // "genesis" or "issuance"
	Broker   string    `json:"broker"`
	Release  string    `json:"release"`
	KeyID    string    `json:"key_id"`
	Time     time.Time `json:"time"`
	Bundle   string    `json:"bundle"` // path of the Sigstore bundle
	LogIndex int64     `json:"rekor_log_index"`

	// genesis
	StatementSHA256 string `json:"statement_sha256,omitempty"`
	MRConfigID      string `json:"mr_config_id,omitempty"`
	// issuance
	Genesis    string    `json:"genesis_statement_sha256,omitempty"`
	Slot       string    `json:"slot,omitempty"`
	Serial     string    `json:"serial,omitempty"`
	SPKISHA256 string    `json:"spki_sha256,omitempty"`
	LeafSHA256 string    `json:"leaf_sha256,omitempty"`
	Names      []string  `json:"names,omitempty"`
	NotAfter   time.Time `json:"not_after,omitzero"`
}

// Reader reads a store, from a directory or over HTTPS.
type Reader interface {
	Get(path string) ([]byte, error)
}

// releases/<release>.json is a CI-signed release manifest (vpc-manifest);
// .sigstore.json is its keyless signature bundle.
var safePath = regexp.MustCompile(`^(index\.json|sha256/[0-9a-f]{64}|bundles/[0-9a-f]{64}\.json|releases/[a-z0-9][a-z0-9.-]{0,62}\.json(\.sigstore\.json)?)$`)

// Dir is a store on disk.
type Dir string

func (d Dir) Get(p string) ([]byte, error) {
	if !safePath.MatchString(p) {
		return nil, fmt.Errorf("store: path %q", p)
	}
	return os.ReadFile(filepath.Join(string(d), p))
}

// Put writes p atomically (temporary file, then rename).
func (d Dir) Put(p string, b []byte) error {
	if !safePath.MatchString(p) {
		return fmt.Errorf("store: path %q", p)
	}
	full := filepath.Join(string(d), p)
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(full), ".tmp-*")
	if err != nil {
		return err
	}
	if _, err := f.Write(b); err != nil {
		f.Close()
		os.Remove(f.Name())
		return err
	}
	if err := f.Chmod(0o644); err != nil {
		f.Close()
		os.Remove(f.Name())
		return err
	}
	if err := f.Close(); err != nil {
		os.Remove(f.Name())
		return err
	}
	return os.Rename(f.Name(), full)
}

// PutBlob stores b under its SHA-256 (no-op when present) and returns it.
func (d Dir) PutBlob(b []byte) (string, error) {
	s := sha256.Sum256(b)
	h := hex.EncodeToString(s[:])
	if _, err := os.Stat(filepath.Join(string(d), "sha256", h)); err == nil {
		return h, nil
	}
	return h, d.Put("sha256/"+h, b)
}

// HTTP is a published store.
type HTTP struct {
	Base string // e.g. https://transparency.vgallant.ai
	HC   *http.Client
}

func (h HTTP) Get(p string) ([]byte, error) {
	if !safePath.MatchString(p) {
		return nil, fmt.Errorf("store: path %q", p)
	}
	resp, err := h.HC.Get(strings.TrimSuffix(h.Base, "/") + "/" + p)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != 200 {
		return nil, fmt.Errorf("%s: HTTP %d", p, resp.StatusCode)
	}
	return b, nil
}

// ReadIndex reads index.json (an empty index when the store is new).
func ReadIndex(r Reader) (*Index, error) {
	b, err := r.Get("index.json")
	if errors.Is(err, os.ErrNotExist) {
		return &Index{Format: IndexFormat}, nil
	}
	if err != nil {
		return nil, err
	}
	var ix Index
	if err := json.Unmarshal(b, &ix); err != nil || ix.Format != IndexFormat {
		return nil, errors.New("store: index.json is not a v1 index")
	}
	return &ix, nil
}

// Blob reads a blob and checks its SHA-256.
func Blob(r Reader, h string) ([]byte, error) {
	b, err := r.Get("sha256/" + h)
	if err != nil {
		return nil, err
	}
	s := sha256.Sum256(b)
	if hex.EncodeToString(s[:]) != h {
		return nil, fmt.Errorf("store: blob %s has another SHA-256", h)
	}
	return b, nil
}
