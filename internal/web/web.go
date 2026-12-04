// Package web serves the two pages the enclave itself hosts:
//
//   - /keys/new makes a customer key in the browser (WebCrypto) and hands only
//     its SHA-256 to the console window. Its Content
//     Security Policy forbids every network request, so the key cannot leave
//     the page even through a script fault.
//   - /playground chats with the model using a key the customer pastes. The
//     key stays in the page's memory; requests go only to this same site.
//
// Both pages, their script and their style are compiled into the terminator,
// so they are part of the measured image. No third-party fonts or scripts.
package web

import (
	"embed"
	"io/fs"
	"net/http"
)

//go:embed pages/*.html static/*
var files embed.FS

// ConsoleOrigin is the only window the New Key page will hand a key hash to.
const ConsoleOrigin = "https://console.vgallant.ai"

// Trusted Types with no policy: the pages write text and elements only, so
// no string can ever become HTML or script.
const baseCSP = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; " +
	"form-action 'none'; frame-ancestors 'none'; base-uri 'none'; " +
	"require-trusted-types-for 'script'; trusted-types 'none'"

// Page serves one page. keyPage pages may not make any network request and
// keep their opener (the console window) so they can post the hash back.
func Page(name string, keyPage bool) http.Handler {
	b, err := files.ReadFile("pages/" + name)
	if err != nil {
		panic(err)
	}
	csp := baseCSP + "; connect-src 'self'"
	coop := "same-origin"
	if keyPage {
		csp = baseCSP + "; connect-src 'none'"
		coop = "unsafe-none"
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h := w.Header()
		h.Set("Content-Type", "text/html; charset=utf-8")
		h.Set("Content-Security-Policy", csp)
		h.Set("Cross-Origin-Opener-Policy", coop)
		h.Set("Cross-Origin-Resource-Policy", "same-origin")
		h.Set("X-Frame-Options", "DENY")
		h.Set("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=(), usb=()")
		h.Set("Cache-Control", "no-store")
		_, _ = w.Write(b)
	})
}

// Static serves /static/*.
func Static() http.Handler {
	sub, err := fs.Sub(files, ".")
	if err != nil {
		panic(err)
	}
	fsrv := http.FileServerFS(sub)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Cross-Origin-Resource-Policy", "same-origin")
		fsrv.ServeHTTP(w, r)
	})
}
