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
// the product name, a client cache_salt is dropped, and the thinking
// settings become one reasoning effort (resolveEffort).
//
// Upstream, every request streams with running usage
// (stream_options.continuous_usage_stats, a vLLM extension): the live-context
// budget counts the answer as it grows (DECISIONS C2), which needs the engine
// to report it as it goes. A client that asked for a plain response gets the
// stream assembled back into one (see assemble.go).
func normalize(raw []byte, publicModel string, aliases map[string]bool, maxOutput, imageTokens int, effort string) (*normalized, *reqErr) {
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
	// Thinking settings: see resolveEffort. With no Effort configured, only
	// the documented thinking switch passes (the behaviour before Qwen4).
	if effort == "" {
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
	} else {
		kw, rerr := resolveEffort(m, effort)
		if rerr != nil {
			return nil, rerr
		}
		delete(m, "reasoning_effort")
		m["chat_template_kwargs"] = mustJSON(kw)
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

// effortLevels maps every accepted reasoning_effort value to one of the
// four levels the Qwen4 chat template takes (model card, "Thinking
// Control": xhigh, high, low, off). Other APIs' names map to the nearest
// level, as vLLM's --reasoning-effort-map does: none is OpenAI's "no
// reasoning", and max, medium and minimal are names other APIs use.
var effortLevels = map[string]string{
	"xhigh": "xhigh", "high": "high", "low": "low", "off": "off",
	"none": "off", "max": "xhigh", "medium": "high", "minimal": "low",
}

const effortValues = "xhigh, high, low or off (none, max, medium and minimal are also accepted)"

// EffortLevel is the template level for an accepted reasoning_effort value,
// or "" when the value is not accepted (for checking a configured default).
func EffortLevel(v string) string { return effortLevels[v] }

// effortValue returns the template level and the value as the client sent
// it (for error messages).
func effortValue(param string, v json.RawMessage) (string, string, *reqErr) {
	var s string
	if json.Unmarshal(v, &s) != nil {
		return "", "", bad(param, "'reasoning_effort' must be a string: "+effortValues)
	}
	lvl, ok := effortLevels[s]
	if !ok {
		return "", "", bad(param, fmt.Sprintf("Unsupported reasoning_effort %q. Use %s.", s, effortValues))
	}
	return lvl, s, nil
}

// resolveEffort turns the client's thinking settings into the
// chat_template_kwargs the engine gets: exactly one reasoning_effort level,
// plus preserve_thinking when the client set it. The client may choose
// through the OpenAI field reasoning_effort, the model card's
// chat_template_kwargs.reasoning_effort, or the older
// chat_template_kwargs.enable_thinking switch (false = off). A request that
// chooses nothing gets def. enable_thinking itself never goes upstream, so
// the engine cannot see two settings that disagree (the template refuses
// enable_thinking=false next to an effort other than off).
func resolveEffort(m map[string]json.RawMessage, def string) (map[string]any, *reqErr) {
	var top, inner, topRaw, innerRaw string
	if v, ok := m["reasoning_effort"]; ok && string(v) != "null" {
		lvl, raw, rerr := effortValue("reasoning_effort", v)
		if rerr != nil {
			return nil, rerr
		}
		top, topRaw = lvl, raw
	}
	out := map[string]any{}
	var thinking *bool
	if v, ok := m["chat_template_kwargs"]; ok && string(v) != "null" {
		var kw map[string]json.RawMessage
		if json.Unmarshal(v, &kw) != nil {
			return nil, bad("chat_template_kwargs", "'chat_template_kwargs' must be an object")
		}
		if e, ok := kw["reasoning_effort"]; ok && string(e) != "null" {
			lvl, raw, rerr := effortValue("chat_template_kwargs", e)
			if rerr != nil {
				return nil, rerr
			}
			inner, innerRaw = lvl, raw
		}
		if et, ok := kw["enable_thinking"]; ok && string(et) != "null" {
			var b bool
			if json.Unmarshal(et, &b) != nil {
				return nil, bad("chat_template_kwargs", "'enable_thinking' must be a boolean")
			}
			thinking = &b
		}
		if pt, ok := kw["preserve_thinking"]; ok && string(pt) != "null" {
			var b bool
			if json.Unmarshal(pt, &b) != nil {
				return nil, bad("chat_template_kwargs", "'preserve_thinking' must be a boolean")
			}
			out["preserve_thinking"] = b
		}
	}
	if top != "" && inner != "" && top != inner {
		return nil, bad("reasoning_effort", fmt.Sprintf("reasoning_effort (%q) and chat_template_kwargs.reasoning_effort (%q) disagree; send one.", topRaw, innerRaw))
	}
	lvl, raw := inner, innerRaw
	if lvl == "" {
		lvl, raw = top, topRaw
	}
	if thinking != nil {
		switch {
		case !*thinking && lvl == "":
			lvl = "off"
		case !*thinking && lvl != "off":
			return nil, bad("chat_template_kwargs", fmt.Sprintf("enable_thinking=false turns thinking off, but reasoning_effort asks for %q; send one.", raw))
		case *thinking && lvl == "off":
			return nil, bad("chat_template_kwargs", fmt.Sprintf("enable_thinking=true asks for thinking, but reasoning_effort is %q; send one.", raw))
		}
	}
	if lvl == "" {
		lvl = effortLevels[def]
		if lvl == "off" && thinking != nil && *thinking {
			lvl = "high" // asked for thinking without a level: the model's own default
		}
	}
	out["reasoning_effort"] = lvl
	return out, nil
}

func mustJSON(v any) json.RawMessage {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return b
}
