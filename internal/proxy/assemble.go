package proxy

import (
	"encoding/json"
	"sort"

	"github.com/vgallant-ai/vgain-private-compute/internal/upstream"
)

// assembler rebuilds a chat.completion from chat.completion.chunk events —
// the merge the OpenAI SDKs do client-side (openai-python
// ChatCompletionStreamState) and LiteLLM's stream_chunk_builder do
// server-side: content and reasoning concatenate, tool calls merge by index
// (id/type/name from the first fragment, arguments appended), logprobs
// concatenate, the last non-null finish_reason wins, usage comes from the
// final chunk. Only choice 0 exists (n=1 is enforced).
type assembler struct {
	id, model, fingerprint string
	created                int64
	content, reasoning     []byte
	sawContent             bool
	tools                  map[int]*toolCall
	logprobs               []json.RawMessage
	sawLogprobs            bool
	refusal                []byte
	finish                 *string
	usage                  *upstream.Usage
}

type toolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type asmChunk struct {
	ID                string  `json:"id"`
	Created           int64   `json:"created"`
	Model             string  `json:"model"`
	SystemFingerprint *string `json:"system_fingerprint"`
	Choices           []struct {
		Index int `json:"index"`
		Delta struct {
			Content          *string `json:"content"`
			Reasoning        *string `json:"reasoning"`
			ReasoningContent *string `json:"reasoning_content"`
			Refusal          *string `json:"refusal"`
			ToolCalls        []struct {
				Index    int     `json:"index"`
				ID       *string `json:"id"`
				Type     *string `json:"type"`
				Function *struct {
					Name      *string `json:"name"`
					Arguments *string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
		Logprobs *struct {
			Content []json.RawMessage `json:"content"`
		} `json:"logprobs"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
	Usage *upstream.Usage `json:"usage"`
}

func (a *assembler) add(chunk []byte) {
	var c asmChunk
	if json.Unmarshal(chunk, &c) != nil {
		return
	}
	if a.id == "" {
		a.id, a.created, a.model = c.ID, c.Created, c.Model
	}
	if c.SystemFingerprint != nil {
		a.fingerprint = *c.SystemFingerprint
	}
	if c.Usage != nil {
		a.usage = c.Usage
	}
	for _, ch := range c.Choices {
		if ch.Index != 0 {
			continue
		}
		d := ch.Delta
		if d.Content != nil {
			a.content = append(a.content, *d.Content...)
			a.sawContent = a.sawContent || *d.Content != ""
		}
		if d.Reasoning != nil {
			a.reasoning = append(a.reasoning, *d.Reasoning...)
		} else if d.ReasoningContent != nil {
			a.reasoning = append(a.reasoning, *d.ReasoningContent...)
		}
		if d.Refusal != nil {
			a.refusal = append(a.refusal, *d.Refusal...)
		}
		for _, tc := range d.ToolCalls {
			if a.tools == nil {
				a.tools = map[int]*toolCall{}
			}
			t := a.tools[tc.Index]
			if t == nil {
				t = &toolCall{Type: "function"}
				a.tools[tc.Index] = t
			}
			if tc.ID != nil && *tc.ID != "" {
				t.ID = *tc.ID
			}
			if tc.Type != nil && *tc.Type != "" {
				t.Type = *tc.Type
			}
			if f := tc.Function; f != nil {
				if f.Name != nil && *f.Name != "" {
					t.Function.Name = *f.Name
				}
				if f.Arguments != nil {
					t.Function.Arguments += *f.Arguments
				}
			}
		}
		if ch.Logprobs != nil {
			a.sawLogprobs = true
			a.logprobs = append(a.logprobs, ch.Logprobs.Content...)
		}
		if ch.FinishReason != nil {
			a.finish = ch.FinishReason
		}
	}
}

// body renders the assembled chat.completion.
func (a *assembler) body() []byte {
	msg := map[string]any{"role": "assistant"}
	switch {
	case a.sawContent:
		msg["content"] = string(a.content)
	case len(a.tools) > 0:
		msg["content"] = nil
	default:
		msg["content"] = ""
	}
	if len(a.reasoning) > 0 {
		msg["reasoning"] = string(a.reasoning)
	}
	if len(a.refusal) > 0 {
		msg["refusal"] = string(a.refusal)
	}
	if len(a.tools) > 0 {
		idx := make([]int, 0, len(a.tools))
		for i := range a.tools {
			idx = append(idx, i)
		}
		sort.Ints(idx)
		calls := make([]*toolCall, 0, len(idx))
		for _, i := range idx {
			calls = append(calls, a.tools[i])
		}
		msg["tool_calls"] = calls
	}
	choice := map[string]any{"index": 0, "message": msg, "finish_reason": a.finish, "logprobs": nil}
	if a.sawLogprobs {
		lp := a.logprobs
		if lp == nil {
			lp = []json.RawMessage{}
		}
		choice["logprobs"] = map[string]any{"content": lp}
	}
	out := map[string]any{"id": a.id, "object": "chat.completion", "created": a.created, "model": a.model,
		"choices": []any{choice}}
	if a.fingerprint != "" {
		out["system_fingerprint"] = a.fingerprint
	}
	if a.usage != nil {
		out["usage"] = a.usage
	}
	b, _ := json.Marshal(out)
	return b
}
