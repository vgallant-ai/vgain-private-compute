package record

import "encoding/base64"

// decodeB64 accepts standard or URL-safe base64, padded or not (DSSE allows
// either encoding).
func decodeB64(s string) ([]byte, error) {
	for _, e := range []*base64.Encoding{base64.StdEncoding, base64.URLEncoding, base64.RawStdEncoding, base64.RawURLEncoding} {
		if b, err := e.DecodeString(s); err == nil {
			return b, nil
		}
	}
	return nil, base64.CorruptInputError(0)
}
