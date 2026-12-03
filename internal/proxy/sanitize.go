package proxy

import (
	"encoding/json"
	"fmt"
)

// allowed lists the request fields forwarded upstream: the OpenAI Chat
// Completions parameters the engine supports, plus the common open-model
// sampling extras. Anything else (vLLM/SGLang engine internals such as
// prompt_logprobs, kv_transfer_params, priority, cache_salt, request_id,
// echo, return_tokens_as_token_ids, mm_processor_kwargs …) is dropped, so a
// customer cannot steer the engine outside the product's contract or read
// another tenant's cache. Unknown fields are dropped silently, matching
// OpenAI-compatible servers' tolerance of extra fields.
var allowed = map[string]bool{
	"messages": true, "model": true, "stream": true, "stream_options": true,
	"max_tokens": true, "max_completion_tokens": true,
	"temperature": true, "top_p": true, "n": true, "stop": true, "seed": true,
	"presence_penalty": true, "frequency_penalty": true, "logit_bias": true,
	"logprobs": true, "top_logprobs": true,
	"tools": true, "tool_choice": true, "parallel_tool_calls": true,
	"response_format": true, "reasoning_effort": true, "user": true,
	"top_k": true, "min_p": true, "repetition_penalty": true,
	"chat_template_kwargs": true,
}

type reqErr struct {
	status int
	code   string
	param  string
	msg    string
}

func (e *reqErr) Error() string { return e.msg }

func bad(param, msg string) *reqErr {
	return &reqErr{status: 400, code: "invalid_request_error", param: param, msg: msg}
}

type normalized struct {
	body        []byte // always a streaming request upstream (see normalize)
	stream      bool   // the CLIENT asked for a stream
	clientUsage bool   // client asked for stream_options.include_usage
	maxTokens   int
	promptEst   int // prompt tokens estimated before the engine reports them
}

// normalize validates a chat-completions body against the subscription's
// limits and returns the body to send upstream: model aliases become
// the product name, and a client cache_salt is dropped.
//
// Upstream, every request streams with running usage
// (stream_options.continuous_usage_stats, a vLLM extension): the live-context
// budget counts the answer as it grows (DECISIONS C2), which needs the engine
// to report it as it goes. A client that asked for a plain response gets the
// stream assembled back into one (see assemble.go).
func normalize(raw []byte, publicModel string, aliases map[string]bool, maxOutput, imageTokens int) (*normalized, *reqErr) {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, bad("", "We could not parse the JSON body of your request.")
	}
	var model string
	if err := json.Unmarshal(m["model"], &model); err != nil || model == "" {
		return nil, bad("model", "you must provide a model parameter")
	}
	if model != publicModel && !aliases[model] {
		return nil, &reqErr{status: 404, code: "model_not_found", param: "model",
			msg: fmt.Sprintf("The model `%s` does not exist or you do not have access to it.", model)}
	}
	var msgs []json.RawMessage
	if err := json.Unmarshal(m["messages"], &msgs); err != nil || len(msgs) == 0 {
		return nil, bad("messages", "'messages' must be a non-empty array")
	}
	for k := range m {
		if !allowed[k] {
			delete(m, k)
		}
	}
	// cache_salt is not in allowed, so a client-sent salt is gone here; the
	// proxy sets the salt derived from the caller's key (for cache
	// privacy). The engine always gets the product name.
	delete(m, "cache_salt")
	m["model"] = mustJSON(publicModel)
	out := &normalized{}
	if v, ok := m["stream"]; ok {
		if err := json.Unmarshal(v, &out.stream); err != nil {
			return nil, bad("stream", "'stream' must be a boolean")
		}
	}
	if v, ok := m["n"]; ok && string(v) != "null" {
		var n int
		if err := json.Unmarshal(v, &n); err != nil || n != 1 {
			return nil, bad("n", "Only n=1 is supported.")
		}
	}
	if v, ok := m["top_logprobs"]; ok && string(v) != "null" {
		var n int
		if err := json.Unmarshal(v, &n); err != nil || n < 0 || n > 20 {
			return nil, bad("top_logprobs", "'top_logprobs' must be an integer between 0 and 20")
		}
	}
	// chat_template_kwargs: only the documented Qwen3 thinking switch.
	if v, ok := m["chat_template_kwargs"]; ok {
		var kw map[string]json.RawMessage
		if json.Unmarshal(v, &kw) != nil {
			return nil, bad("chat_template_kwargs", "'chat_template_kwargs' must be an object")
		}
		if et, ok := kw["enable_thinking"]; ok {
			var b bool
			if json.Unmarshal(et, &b) != nil {
				return nil, bad("chat_template_kwargs", "'enable_thinking' must be a boolean")
			}
			m["chat_template_kwargs"] = mustJSON(map[string]bool{"enable_thinking": b})
		} else {
			delete(m, "chat_template_kwargs")
		}
	}
	// Output cap: honour the client's smaller value, clamp larger ones, set
	// one when absent (an uncapped request would hold a seat until the
	// context window fills).
	want := maxOutput
	for _, k := range []string{"max_completion_tokens", "max_tokens"} {
		if v, ok := m[k]; ok && string(v) != "null" {
			var n int
			if err := json.Unmarshal(v, &n); err != nil || n <= 0 {
				return nil, bad(k, fmt.Sprintf("'%s' must be a positive integer", k))
			}
			if n < want {
				want = n
			}
			break
		}
	}
	delete(m, "max_completion_tokens")
	m["max_tokens"] = mustJSON(want)
	out.maxTokens = want
	if out.stream {
		var so struct {
			IncludeUsage bool `json:"include_usage"`
		}
		if v, ok := m["stream_options"]; ok {
			_ = json.Unmarshal(v, &so)
		}
		out.clientUsage = so.IncludeUsage
	}
	m["stream"] = mustJSON(true)
	m["stream_options"] = mustJSON(map[string]bool{"include_usage": true, "continuous_usage_stats": true})
	out.promptEst = estimatePrompt(m["messages"], m["tools"], imageTokens)
	out.body = mustJSON(m)
	return out, nil
}

// estimatePrompt sizes a prompt before the engine counts it: text at one
// token per 3 bytes (conservative: English runs ~4 bytes a token, CJK ~3),
// a fixed allowance per image (base64 bytes say nothing about vision
// tokens), plus a few tokens of chat-template framing per message. It only
// holds room until the first usage report replaces it with the real count.
func estimatePrompt(messages, tools json.RawMessage, imageTokens int) int {
	var msgs []struct {
		Content   json.RawMessage `json:"content"`
		ToolCalls json.RawMessage `json:"tool_calls"`
	}
	_ = json.Unmarshal(messages, &msgs)
	bytes, images := len(tools), 0
	for _, m := range msgs {
		bytes += len(m.ToolCalls)
		var str string
		if json.Unmarshal(m.Content, &str) == nil {
			bytes += len(str)
			continue
		}
		var parts []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}
		if json.Unmarshal(m.Content, &parts) == nil {
			for _, p := range parts {
				switch p.Type {
				case "text":
					bytes += len(p.Text)
				case "image_url", "input_image":
					images++
				}
			}
		}
	}
	return bytes/3 + images*imageTokens + 8*len(msgs) + 16
}

func mustJSON(v any) json.RawMessage {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return b
}
