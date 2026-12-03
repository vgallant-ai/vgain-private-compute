// Package cfdns is a minimal Cloudflare DNS API client (v4 REST): CAA and A
// records for the API name, TXT records for an ACME dns-01 test. The API
// token comes from the environment (CF_API_TOKEN) and is never printed.
package cfdns

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

// CAA is one CAA property (flags 0).
type CAA struct {
	Tag, Value string
}

// FromEnv makes a client with the token in CF_API_TOKEN.
func FromEnv() (*Client, error) {
	t := os.Getenv("CF_API_TOKEN")
	if t == "" {
		return nil, errors.New("CF_API_TOKEN is not set")
	}
	return &Client{token: t, hc: &http.Client{Timeout: 30 * time.Second}}, nil
}

// Client is a Cloudflare API client.
type Client struct {
	token string
	hc    *http.Client
}

type Record struct {
	ID      string          `json:"id,omitempty"`
	Type    string          `json:"type"`
	Name    string          `json:"name"`
	Content string          `json:"content,omitempty"`
	TTL     int             `json:"ttl,omitempty"`
	Proxied *bool           `json:"proxied,omitempty"`
	Data    json.RawMessage `json:"data,omitempty"`
	Comment string          `json:"comment,omitempty"`
}

func (c *Client) do(ctx context.Context, method, path string, in, out any) error {
	var rb io.Reader
	if in != nil {
		b, err := json.Marshal(in)
		if err != nil {
			return err
		}
		rb = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, "https://api.cloudflare.com/client/v4"+path, rb)
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+c.token)
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.hc.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	var env struct {
		Success bool            `json:"success"`
		Errors  json.RawMessage `json:"errors"`
		Result  json.RawMessage `json:"result"`
	}
	if err := json.Unmarshal(b, &env); err != nil || !env.Success {
		return fmt.Errorf("cloudflare %s %s: HTTP %d %s", method, strings.SplitN(path, "?", 2)[0], resp.StatusCode, env.Errors)
	}
	if out != nil {
		return json.Unmarshal(env.Result, out)
	}
	return nil
}

// ZoneID finds a zone by name.
func (c *Client) ZoneID(ctx context.Context, zone string) (string, error) {
	var zs []struct{ ID, Name string }
	if err := c.do(ctx, http.MethodGet, "/zones?name="+url.QueryEscape(zone), nil, &zs); err != nil {
		return "", err
	}
	if len(zs) != 1 {
		return "", fmt.Errorf("zone %s not found", zone)
	}
	return zs[0].ID, nil
}

// List returns the records of one type and name.
func (c *Client) List(ctx context.Context, zid, typ, name string) ([]Record, error) {
	var rs []Record
	err := c.do(ctx, http.MethodGet, "/zones/"+zid+"/dns_records?per_page=100&type="+typ+"&name="+url.QueryEscape(name), nil, &rs)
	return rs, err
}

// SetCAA makes the name's CAA records exactly the set: it adds the missing
// ones first, so the name is never without CAA, then removes the rest.
func (c *Client) SetCAA(ctx context.Context, zid, name string, set []CAA) error {
	have, err := c.List(ctx, zid, "CAA", name)
	if err != nil {
		return err
	}
	key := func(tag, value string) string { return tag + "\x00" + value }
	want := map[string]bool{}
	for _, r := range set {
		want[key(r.Tag, r.Value)] = true
	}
	present := map[string]bool{}
	var stale []Record
	for _, r := range have {
		var d struct {
			Flags int    `json:"flags"`
			Tag   string `json:"tag"`
			Value string `json:"value"`
		}
		_ = json.Unmarshal(r.Data, &d)
		k := key(d.Tag, d.Value)
		if want[k] && d.Flags == 0 && !present[k] {
			present[k] = true
		} else {
			stale = append(stale, r)
		}
	}
	for _, r := range set {
		if present[key(r.Tag, r.Value)] {
			continue
		}
		d, _ := json.Marshal(map[string]any{"flags": 0, "tag": r.Tag, "value": r.Value})
		rec := Record{Type: "CAA", Name: name, TTL: 300, Data: d, Comment: "vpc-caa: attested broker accounts"}
		if err := c.do(ctx, http.MethodPost, "/zones/"+zid+"/dns_records", rec, nil); err != nil {
			return err
		}
		fmt.Printf("  added   CAA 0 %s %q\n", r.Tag, r.Value)
	}
	for _, r := range stale {
		if err := c.do(ctx, http.MethodDelete, "/zones/"+zid+"/dns_records/"+r.ID, nil, nil); err != nil {
			return err
		}
		fmt.Printf("  removed CAA %s\n", r.Data)
	}
	return nil
}

// SetA makes name a single DNS-only (grey cloud) A record to addr.
func (c *Client) SetA(ctx context.Context, zid, name, addr string) error {
	have, err := c.List(ctx, zid, "A", name)
	if err != nil {
		return err
	}
	off := false
	rec := Record{Type: "A", Name: name, Content: addr, TTL: 300, Proxied: &off}
	if len(have) == 0 {
		if err := c.do(ctx, http.MethodPost, "/zones/"+zid+"/dns_records", rec, nil); err != nil {
			return err
		}
		fmt.Printf("  added   A %s %s\n", name, addr)
		return nil
	}
	for i, r := range have {
		if i == 0 {
			if r.Content == addr && r.Proxied != nil && !*r.Proxied {
				continue
			}
			if err := c.do(ctx, http.MethodPut, "/zones/"+zid+"/dns_records/"+r.ID, rec, nil); err != nil {
				return err
			}
			fmt.Printf("  set     A %s %s (DNS only)\n", name, addr)
			continue
		}
		if err := c.do(ctx, http.MethodDelete, "/zones/"+zid+"/dns_records/"+r.ID, nil, nil); err != nil {
			return err
		}
		fmt.Printf("  removed A %s %s\n", name, r.Content)
	}
	return nil
}

// AddTXT adds a TXT record and returns its id.
func (c *Client) AddTXT(ctx context.Context, zid, name, value string) (string, error) {
	var r Record
	err := c.do(ctx, http.MethodPost, "/zones/"+zid+"/dns_records",
		Record{Type: "TXT", Name: name, Content: strconv.Quote(value), TTL: 60, Comment: "acme dns-01 test"}, &r)
	return r.ID, err
}

// Delete removes one record.
func (c *Client) Delete(ctx context.Context, zid, id string) error {
	return c.do(ctx, http.MethodDelete, "/zones/"+zid+"/dns_records/"+id, nil, nil)
}
