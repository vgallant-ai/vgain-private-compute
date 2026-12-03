// Package httpx holds small HTTP helpers shared by the public and admin APIs:
// JSON responses and the OpenAI error envelope
// ({"error":{"message","type","param","code"}}), so OpenAI SDKs parse our
// errors and apply their built-in retry rules (retry 408/409/429/5xx, honour
// Retry-After; never retry 400/401/403/404).
package httpx

import (
	"encoding/json"
	"net/http"
	"strconv"
	"time"
)

func JSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
}

type APIError struct {
	Message string  `json:"message"`
	Type    string  `json:"type"`
	Param   *string `json:"param"`
	Code    string  `json:"code"`
}

func Error(w http.ResponseWriter, status int, typ, code, msg string) {
	JSON(w, status, map[string]APIError{"error": {Message: msg, Type: typ, Code: code}})
}

// RetryAfter sets both the standard header (RFC 9110 §10.2.3, whole seconds)
// and the millisecond variant the OpenAI SDKs read first.
func RetryAfter(w http.ResponseWriter, d time.Duration) {
	if d < time.Second {
		d = time.Second
	}
	w.Header().Set("Retry-After", strconv.Itoa(int((d+time.Second-1)/time.Second)))
	w.Header().Set("retry-after-ms", strconv.FormatInt(d.Milliseconds(), 10))
}

func Decode(r *http.Request, v any) error {
	dec := json.NewDecoder(http.MaxBytesReader(nil, r.Body, 1<<20))
	dec.DisallowUnknownFields()
	return dec.Decode(v)
}
