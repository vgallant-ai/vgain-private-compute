// Package upstream talks to the vLLM engine on loopback inside the enclave
// (OpenAI-compatible HTTP, always streamed): one engine, no pool.
package upstream

import (
	"bufio"
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// StatusError is a non-2xx engine answer received before streaming began.
type StatusError struct {
	Status int
	Body   []byte
}

func (e *StatusError) Error() string { return fmt.Sprintf("engine status %d", e.Status) }

// Usage is the token accounting reported by the engine.
type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
	Details          *struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details,omitempty"`
}

func (u *Usage) Cached() int {
	if u == nil || u.Details == nil {
		return 0
	}
	return u.Details.CachedTokens
}

// Stream yields chat.completion.chunk JSON payloads in order; io.EOF after [DONE].
type Stream interface {
	Next() ([]byte, error)
	Close() error
}

type Engine struct {
	BaseURL string // http://127.0.0.1:8000
	HC      *http.Client
}

func (e *Engine) url(p string) string {
	return strings.TrimSuffix(strings.TrimSuffix(e.BaseURL, "/"), "/v1") + p
}

type sseStream struct{ s *sseReader }

func (s *sseStream) Next() ([]byte, error) { return s.s.next() }
func (s *sseStream) Close() error          { return s.s.body.Close() }

// ChatStream starts a streaming completion. The body is final (model name,
// cache_salt and stream options already set by the proxy).
func (e *Engine) ChatStream(ctx context.Context, body []byte) (Stream, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.url("/v1/chat/completions"), bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := e.HC.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != 200 {
		defer resp.Body.Close()
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return nil, &StatusError{Status: resp.StatusCode, Body: b}
	}
	return &sseStream{s: &sseReader{r: bufio.NewReaderSize(resp.Body, 64<<10), body: resp.Body}}, nil
}

// Ready reports whether the engine answers /health.
func (e *Engine) Ready(ctx context.Context) bool {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, e.url("/health"), nil)
	if err != nil {
		return false
	}
	resp, err := e.HC.Do(req)
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == 200
}

// SetTopLevelString sets a top-level string member of a JSON object.
func SetTopLevelString(body []byte, key, val string) []byte {
	return SetTopLevelRaw(body, key, jsonString(val))
}

// sseReader reads Server-Sent Events "data:" payloads (WHATWG HTML §9.2).
type sseReader struct {
	r    *bufio.Reader
	body io.ReadCloser
}

// next returns the next data payload; io.EOF on [DONE] or end of body.
func (s *sseReader) next() ([]byte, error) {
	var data []byte
	for {
		line, err := s.r.ReadBytes('\n')
		if len(line) == 0 && err != nil {
			if len(data) > 0 {
				return data, nil
			}
			return nil, err
		}
		line = bytes.TrimRight(line, "\r\n")
		if len(line) == 0 { // event boundary
			if data != nil {
				if bytes.Equal(data, []byte("[DONE]")) {
					return nil, io.EOF
				}
				return data, nil
			}
			if err != nil {
				return nil, err
			}
			continue
		}
		if bytes.HasPrefix(line, []byte("data:")) {
			v := bytes.TrimPrefix(line[5:], []byte(" "))
			if data != nil {
				data = append(data, '\n')
			}
			data = append(data, v...)
		}
		if err != nil {
			if data != nil && !bytes.Equal(data, []byte("[DONE]")) {
				return data, nil
			}
			return nil, io.EOF
		}
	}
}
