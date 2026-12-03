package evidence

import (
	"crypto/sha256"
	"encoding/hex"
	"testing"
)

// The binding must equal what the "Verify Without Our Tool" commands compute:
//
//	{ printf 'attest-v1\0'; openssl pkey -pubin -outform DER < spki.pem | openssl dgst -sha256 -binary; cat nonce.bin; } | sha256sum
func TestDigestMatchesShellRecipe(t *testing.T) {
	spki := []byte("not really DER, any bytes work for the recipe")
	nonce := make([]byte, 32)
	for i := range nonce {
		nonce[i] = byte(i)
	}
	k := sha256.Sum256(spki)
	in := append(append(append([]byte("attest-v1"), 0), k[:]...), nonce...)
	want := sha256.Sum256(in)
	if got := Digest(spki, nonce); got != want {
		t.Fatalf("digest %x, want %x", got, want)
	}
	if rd := ReportData(want); string(rd) != hex.EncodeToString(want[:]) || len(rd) != 64 {
		t.Fatalf("report data %q", rd)
	}
}

func TestQuoteFields(t *testing.T) {
	q := make([]byte, 48+584+100)
	for i := range 64 {
		q[48+520+i] = 'a'
	}
	q[48+136] = 0x38
	q[48+184] = 0x77
	q[48+328+48*3] = 0x99
	rd, err := QuoteReportData(q)
	if err != nil || string(rd) != string(make64('a')) {
		t.Fatalf("report data %q %v", rd, err)
	}
	m, err := QuoteMeasurements(q)
	if err != nil || m.MRTD[0] != 0x38 || m.MRConfigID[0] != 0x77 || m.RTMR[3][0] != 0x99 {
		t.Fatalf("measurements %+v %v", m, err)
	}
	if _, err := QuoteReportData(q[:100]); err == nil {
		t.Fatal("short quote accepted")
	}
}

func make64(c byte) []byte {
	b := make([]byte, 64)
	for i := range b {
		b[i] = c
	}
	return b
}
