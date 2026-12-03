package main

import (
	"os"
	"path/filepath"
	"testing"
)

// readEAB takes gcloud's JSON as printed, and a missing or incomplete file
// means no fallback CA.
func TestReadEAB(t *testing.T) {
	dir := t.TempDir()
	good := filepath.Join(dir, "b0.json")
	os.WriteFile(good, []byte(`{"b64MacKey": "bWFj", "keyId": "kid-1", "name": "projects/p/locations/global/externalAccountKeys/kid-1"}`), 0o600)
	if e := readEAB(good); e == nil || e.KID != "kid-1" || e.HMAC != "bWFj" {
		t.Fatalf("gcloud format: %+v", e)
	}
	half := filepath.Join(dir, "b1.json")
	os.WriteFile(half, []byte(`{"keyId": "kid-2"}`), 0o600)
	if e := readEAB(half); e != nil {
		t.Fatalf("incomplete key accepted: %+v", e)
	}
	if e := readEAB(filepath.Join(dir, "missing.json")); e != nil {
		t.Fatalf("missing file gave %+v", e)
	}
}
