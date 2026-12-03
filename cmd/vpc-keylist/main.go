// vpc-keylist signs and delivers the customer key list. The console makes
// the same lists; this tool is for operators and tests.
//
//	vpc-keylist genkey <signer.key>                 make an Ed25519 signer; prints the public key for VPC_KEYLIST_PUB
//	vpc-keylist pub <signer.key>                    print the public key
//	vpc-keylist newkey                              make a customer key (sk-ci-…) and print its SHA-256
//	vpc-keylist hash <key>                          print a key's SHA-256
//	vpc-keylist sign <signer.key> <entries.json> [ttl] [version]
//	                                                sign a list (entries = JSON array of {sha256,sub,plan,paid,not_after?})
//	vpc-keylist push <valkey addr> <list.json>      store the list where enclaves poll it
//	vpc-keylist post <https://host:port> <list.json> hand the list straight to one enclave (its certificate may be self-signed)
package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/tls"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strconv"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/vgallant-ai/vgain-private-compute/internal/keylist"
)

func die(f string, a ...any) {
	fmt.Fprintf(os.Stderr, "vpc-keylist: "+f+"\n", a...)
	os.Exit(1)
}

func readSigner(p string) ed25519.PrivateKey {
	b, err := os.ReadFile(p)
	if err != nil {
		die("%v", err)
	}
	seed, err := base64.StdEncoding.DecodeString(string(bytes.TrimSpace(b)))
	if err != nil || len(seed) != ed25519.SeedSize {
		die("%s is not a base64 Ed25519 seed", p)
	}
	return ed25519.NewKeyFromSeed(seed)
}

func main() {
	if len(os.Args) < 2 {
		die("usage: see the package comment")
	}
	a := os.Args[2:]
	switch os.Args[1] {
	case "genkey":
		if len(a) != 1 {
			die("genkey <signer.key>")
		}
		_, priv, err := ed25519.GenerateKey(rand.Reader)
		if err != nil {
			die("%v", err)
		}
		f, err := os.OpenFile(a[0], os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
		if err != nil {
			die("%v", err)
		}
		fmt.Fprintln(f, base64.StdEncoding.EncodeToString(priv.Seed()))
		f.Close()
		fmt.Println(base64.StdEncoding.EncodeToString(priv.Public().(ed25519.PublicKey)))
	case "pub":
		if len(a) != 1 {
			die("pub <signer.key>")
		}
		fmt.Println(base64.StdEncoding.EncodeToString(readSigner(a[0]).Public().(ed25519.PublicKey)))
	case "newkey":
		b := make([]byte, 32)
		_, _ = rand.Read(b)
		k := keylist.KeyPrefix + base64.RawURLEncoding.EncodeToString(b)
		fmt.Println(k)
		fmt.Println(keylist.HashKey(k))
	case "hash":
		if len(a) != 1 {
			die("hash <key>")
		}
		fmt.Println(keylist.HashKey(a[0]))
	case "sign":
		if len(a) < 2 {
			die("sign <signer.key> <entries.json> [ttl] [version]")
		}
		priv := readSigner(a[0])
		raw, err := os.ReadFile(a[1])
		if err != nil {
			die("%v", err)
		}
		var keys []keylist.Entry
		if err := json.Unmarshal(raw, &keys); err != nil {
			die("entries: %v", err)
		}
		ttl := time.Hour
		if len(a) > 2 {
			if ttl, err = time.ParseDuration(a[2]); err != nil {
				die("ttl: %v", err)
			}
		}
		now := time.Now().UTC()
		ver := now.UnixMilli()
		if len(a) > 3 {
			if ver, err = strconv.ParseInt(a[3], 10, 64); err != nil {
				die("version: %v", err)
			}
		}
		out, err := keylist.Sign(priv, keylist.Body{Format: keylist.Format, Version: ver, IssuedAt: now,
			ExpiresAt: now.Add(ttl), Keys: keys})
		if err != nil {
			die("%v", err)
		}
		os.Stdout.Write(append(out, '\n'))
	case "push":
		if len(a) != 2 {
			die("push <valkey addr> <list.json>")
		}
		raw, err := os.ReadFile(a[1])
		if err != nil {
			die("%v", err)
		}
		rdb := redis.NewClient(&redis.Options{Addr: a[0], Password: os.Getenv("VPC_VALKEY_PASSWORD")})
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := rdb.Set(ctx, "vpc:keylist", bytes.TrimSpace(raw), 0).Err(); err != nil {
			die("%v", err)
		}
		fmt.Println("stored vpc:keylist")
	case "post":
		if len(a) != 2 {
			die("post <https://host:port> <list.json>")
		}
		raw, err := os.ReadFile(a[1])
		if err != nil {
			die("%v", err)
		}
		// The list is signed; the channel needs no trust for integrity.
		hc := &http.Client{Timeout: 10 * time.Second, Transport: &http.Transport{TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}}
		resp, err := hc.Post(a[0]+"/v1/internal/keylist", "application/json", bytes.NewReader(raw))
		if err != nil {
			die("%v", err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		fmt.Printf("%d %s", resp.StatusCode, b)
		if resp.StatusCode != 200 {
			os.Exit(1)
		}
	default:
		die("unknown command %q", os.Args[1])
	}
}
