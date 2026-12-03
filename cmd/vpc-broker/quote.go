package main

import "encoding/base64"

func b64d(s string) ([]byte, error) { return base64.RawURLEncoding.DecodeString(s) }
