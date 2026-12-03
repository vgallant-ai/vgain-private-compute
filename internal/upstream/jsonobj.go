package upstream

import (
	"bytes"
	"encoding/json"
	"sort"
)

// Minimal ordered-ish JSON object helpers: decode a top-level object into raw
// members, edit, re-encode with stable (sorted) key order.

func decodeObject(b []byte) (map[string]json.RawMessage, error) {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	return m, nil
}

func encodeObject(m map[string]json.RawMessage) []byte {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var buf bytes.Buffer
	buf.WriteByte('{')
	for i, k := range keys {
		if i > 0 {
			buf.WriteByte(',')
		}
		kb, _ := json.Marshal(k)
		buf.Write(kb)
		buf.WriteByte(':')
		buf.Write(m[k])
	}
	buf.WriteByte('}')
	return buf.Bytes()
}

func jsonString(s string) json.RawMessage {
	b, _ := json.Marshal(s)
	return b
}

// SetTopLevelRaw sets (or, with a nil value, deletes) a top-level member.
func SetTopLevelRaw(body []byte, key string, val json.RawMessage) []byte {
	m, err := decodeObject(body)
	if err != nil {
		return body
	}
	if val == nil {
		delete(m, key)
	} else {
		m[key] = val
	}
	return encodeObject(m)
}
