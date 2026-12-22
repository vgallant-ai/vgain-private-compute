package main

import (
	"net/http/httptest"
	"testing"
)

// Browser-based clients: the preflight passes without a key, and every API
// answer (errors included) is readable cross-origin.
func TestAPICORS(t *testing.T) {
	s := &server{}
	h := s.routes()
	for _, path := range []string{"/v1/chat/completions", "/v1/models", "/v1/models/muse-glimmer-1.5"} {
		r := httptest.NewRequest("OPTIONS", path, nil)
		r.Header.Set("Origin", "https://app.example")
		r.Header.Set("Access-Control-Request-Method", "POST")
		r.Header.Set("Access-Control-Request-Headers", "authorization, content-type")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		hd := w.Result().Header
		if w.Code != 204 || hd.Get("Access-Control-Allow-Origin") != "*" ||
			hd.Get("Access-Control-Allow-Headers") != "Authorization, Content-Type, AIR-Attestation, *" ||
			hd.Get("Access-Control-Allow-Methods") != "GET, POST" {
			t.Errorf("preflight %s: %d %v", path, w.Code, hd)
		}
		if hd.Get("Access-Control-Allow-Credentials") != "" {
			t.Errorf("preflight %s allows credentials", path)
		}
	}
	r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	r.Header.Set("Origin", "https://app.example")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	hd := w.Result().Header
	if w.Code != 401 || hd.Get("Access-Control-Allow-Origin") != "*" || hd.Get("Access-Control-Expose-Headers") == "" {
		t.Errorf("keyless POST: %d %v", w.Code, hd)
	}
	// Internal routes get no CORS.
	r = httptest.NewRequest("OPTIONS", "/v1/internal/keylist", nil)
	w = httptest.NewRecorder()
	h.ServeHTTP(w, r)
	if w.Result().Header.Get("Access-Control-Allow-Origin") != "" {
		t.Error("internal route answers a preflight")
	}
}
