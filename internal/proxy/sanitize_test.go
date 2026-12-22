package proxy

import (
	"encoding/json"
	"strings"
	"testing"
)

func decode(t *testing.T, b []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	return m
}

func TestNormalizeDropsEngineInternalsAndCapsOutput(t *testing.T) {
	in := `{"model":"qwen3.8-flash","messages":[{"role":"user","content":"hi"}],
	        "prompt_logprobs":5,"cache_salt":"steal","kv_transfer_params":{},"priority":-100,
	        "max_tokens":999999,"temperature":0.2,"stream":true,"stream_options":{"include_usage":false}}`
	n, err := normalize([]byte(in), "qwen3.8-flash", nil, 32768, 1500, "")
	if err != nil {
		t.Fatal(err)
	}
	m := decode(t, n.body)
	for _, k := range []string{"prompt_logprobs", "cache_salt", "kv_transfer_params", "priority"} {
		if _, ok := m[k]; ok {
			t.Errorf("%s was forwarded", k)
		}
	}
	if m["max_tokens"].(float64) != 32768 {
		t.Errorf("max_tokens = %v, want clamp to 32768", m["max_tokens"])
	}
	if so := m["stream_options"].(map[string]any); so["include_usage"] != true || so["continuous_usage_stats"] != true {
		t.Error("gateway must always request running usage (live context grows with the answer)")
	}
	if n.clientUsage {
		t.Error("client did not ask for usage")
	}
	if m["temperature"].(float64) != 0.2 {
		t.Error("allowed field lost")
	}
}

func TestNormalizeDefaultsMaxTokensAndKeepsSmaller(t *testing.T) {
	n, err := normalize([]byte(`{"model":"m","messages":[{"role":"user","content":"x"}]}`), "m", nil, 32768, 1500, "")
	if err != nil || n.maxTokens != 32768 {
		t.Fatalf("default max_tokens: %v %v", n, err)
	}
	n, err = normalize([]byte(`{"model":"m","messages":[{"role":"user","content":"x"}],"max_completion_tokens":100}`), "m", nil, 32768, 1500, "")
	if err != nil || n.maxTokens != 100 {
		t.Fatalf("smaller value should win: %+v %v", n, err)
	}
	if _, ok := decode(t, n.body)["max_completion_tokens"]; ok {
		t.Error("max_completion_tokens should be folded into max_tokens")
	}
	if n.stream || n.clientUsage {
		t.Error("a plain request must be answered plainly, without usage chunks")
	}
}

func TestNormalizeRejects(t *testing.T) {
	cases := map[string]int{
		`{"model":"other","messages":[{"role":"user","content":"x"}]}`:            404,
		`{"messages":[{"role":"user","content":"x"}]}`:                            400,
		`{"model":"m","messages":[]}`:                                             400,
		`{"model":"m","messages":[{"role":"user","content":"x"}],"n":3}`:          400,
		`{"model":"m","messages":[{"role":"user","content":"x"}],"max_tokens":0}`: 400,
		`not json`: 400,
	}
	for in, want := range cases {
		_, err := normalize([]byte(in), "m", nil, 100, 1500, "")
		if err == nil || err.status != want {
			t.Errorf("%s: got %v, want %d", in, err, want)
		}
	}
}

func TestChatTemplateKwargsOnlyThinkingSwitch(t *testing.T) {
	n, err := normalize([]byte(`{"model":"m","messages":[{"role":"user","content":"x"}],"chat_template_kwargs":{"enable_thinking":false,"evil":"{{ x }}"}}`), "m", nil, 100, 1500, "")
	if err != nil {
		t.Fatal(err)
	}
	kw := decode(t, n.body)["chat_template_kwargs"].(map[string]any)
	if len(kw) != 1 || kw["enable_thinking"] != false {
		t.Errorf("chat_template_kwargs = %v", kw)
	}
}

func TestPublicModelHidesEngineName(t *testing.T) {
	p := &Proxy{PublicModel: "qwen3.8-flash"}
	for _, in := range []string{
		`{"id":"x","model":"nvidia/Qwen3.8-Flash-Next-NVFP4","choices":[]}`,
		`{"id":"x","model": "qwen38-flash","choices":[{"delta":{"content":"say \"model\": \"a\""}}]}`,
	} {
		m := decode(t, p.publicModel([]byte(in)))
		if m["model"] != "qwen3.8-flash" {
			t.Fatalf("model = %v for %s", m["model"], in)
		}
	}
	m := decode(t, p.publicModel([]byte(`{"model":"x","system_fingerprint":"vllm-0.34.0rc1-pp2-bb2f284b"}`)))
	if fp, _ := m["system_fingerprint"].(string); len(fp) != 13 || fp[:3] != "fp_" {
		t.Fatalf("system_fingerprint = %v", m["system_fingerprint"])
	}
	if m := decode(t, p.publicModel([]byte(`{"model":"x","system_fingerprint":null}`))); m["system_fingerprint"] != nil {
		t.Fatalf("null fingerprint changed: %v", m["system_fingerprint"])
	}
}

func TestNormalizeAlwaysStreamsUpstream(t *testing.T) {
	n, err := normalize([]byte(`{"model":"m","messages":[{"role":"user","content":"x"}],"stream_options":{"include_usage":true}}`), "m", nil, 100, 1500, "")
	if err != nil {
		t.Fatal(err)
	}
	m := decode(t, n.body)
	if m["stream"] != true || n.stream || n.clientUsage {
		t.Fatalf("plain client request must stream upstream only: stream=%v client=%v usage=%v", m["stream"], n.stream, n.clientUsage)
	}
}

func TestEstimatePrompt(t *testing.T) {
	text := `[{"role":"user","content":"` + string(make([]byte, 0)) + `aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]` // 30 bytes
	if got := estimatePrompt(json.RawMessage(text), nil, 1500); got != 10+8+16 {
		t.Errorf("text estimate = %d", got)
	}
	img := `[{"role":"user","content":[{"type":"text","text":"what is this?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,` +
		string(make([]byte, 0)) + `iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"}}]}]`
	if got := estimatePrompt(json.RawMessage(img), nil, 1500); got != 13/3+1500+8+16 {
		t.Errorf("image estimate = %d: base64 bytes must not count as text", got)
	}
}

func TestAssembleToolCallsAndUsage(t *testing.T) {
	var a assembler
	for _, c := range []string{
		`{"id":"c1","created":7,"model":"m","system_fingerprint":"fp","choices":[{"index":0,"delta":{"role":"assistant","content":""}}],"usage":{"prompt_tokens":10,"completion_tokens":0,"total_tokens":10}}`,
		`{"id":"c1","choices":[{"index":0,"delta":{"reasoning":"think "}}]}`,
		`{"id":"c1","choices":[{"index":0,"delta":{"reasoning":"more"}}]}`,
		`{"id":"c1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"search","arguments":""}}]}}]}`,
		`{"id":"c1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"query\":"}}]}}]}`,
		`{"id":"c1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"kl\"}"}}]}}]}`,
		`{"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
		`{"id":"c1","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":9,"total_tokens":19,"prompt_tokens_details":{"cached_tokens":4}}}`,
	} {
		a.add([]byte(c))
	}
	m := decode(t, a.body())
	ch := m["choices"].([]any)[0].(map[string]any)
	msg := ch["message"].(map[string]any)
	if ch["finish_reason"] != "tool_calls" || msg["content"] != nil || msg["reasoning"] != "think more" {
		t.Fatalf("choice = %v", ch)
	}
	tc := msg["tool_calls"].([]any)[0].(map[string]any)
	fn := tc["function"].(map[string]any)
	if tc["id"] != "call_1" || fn["name"] != "search" || fn["arguments"] != `{"query":"kl"}` {
		t.Fatalf("tool call = %v", tc)
	}
	u := m["usage"].(map[string]any)
	if m["object"] != "chat.completion" || m["id"] != "c1" || u["completion_tokens"].(float64) != 9 ||
		u["prompt_tokens_details"].(map[string]any)["cached_tokens"].(float64) != 4 {
		t.Fatalf("envelope = %v", m)
	}
}

func TestAssembleTextKeepsEmptyStringContent(t *testing.T) {
	var a assembler
	a.add([]byte(`{"id":"c","choices":[{"index":0,"delta":{"content":"Hel"}}]}`))
	a.add([]byte(`{"id":"c","choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}`))
	msg := decode(t, a.body())["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
	if msg["content"] != "Hello" {
		t.Fatal(msg)
	}
	var b assembler
	b.add([]byte(`{"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}`))
	if c := decode(t, b.body())["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)["content"]; c != "" {
		t.Fatalf("no text and no tools -> \"\", got %v", c)
	}
}

// Unit-level check: a client-sent cache_salt never reaches the
// engine, and the three model names are accepted and sent as the product name.
func TestClientCacheSaltDroppedAndAliases(t *testing.T) {
	aliases := map[string]bool{"qwen/qwen4-35b-a3b": true, "Qwen/Qwen4-35B-A3B": true}
	for _, model := range []string{"qwen4-35b-a3b", "qwen/qwen4-35b-a3b", "Qwen/Qwen4-35B-A3B"} {
		n, err := normalize([]byte(`{"model":"`+model+`","messages":[{"role":"user","content":"x"}],"cache_salt":"victim-salt"}`), "qwen4-35b-a3b", aliases, 100, 1500, "")
		if err != nil {
			t.Fatalf("%s: %v", model, err)
		}
		var m map[string]any
		_ = json.Unmarshal(n.body, &m)
		if _, ok := m["cache_salt"]; ok {
			t.Fatalf("%s: client cache_salt forwarded", model)
		}
		if m["model"] != "qwen4-35b-a3b" {
			t.Fatalf("%s: engine model %v", model, m["model"])
		}
	}
	if _, err := normalize([]byte(`{"model":"gpt-4o","messages":[{"role":"user","content":"x"}]}`), "qwen4-35b-a3b", aliases, 100, 1500, ""); err == nil || err.code != "model_not_found" || err.status != 404 {
		t.Fatalf("unknown model: %+v", err)
	}
}

func TestReasoningEffort(t *testing.T) {
	const pre = `{"model":"m","messages":[{"role":"user","content":"x"}]`
	cases := []struct {
		extra string
		want  string // reasoning_effort upstream; "" = request refused
	}{
		{``, "xhigh"}, // default
		{`,"reasoning_effort":"high"`, "high"},
		{`,"reasoning_effort":"medium"`, "medium"},
		{`,"reasoning_effort":"low"`, "low"},
		{`,"reasoning_effort":"none"`, "low"},
		{`,"reasoning_effort":"off"`, "low"},
		{`,"reasoning_effort":"minimal"`, "low"},
		{`,"reasoning_effort":"max"`, "xhigh"},
		{`,"reasoning_effort":null`, "xhigh"},
		{`,"chat_template_kwargs":{"reasoning_effort":"medium"}`, "medium"},
		{`,"chat_template_kwargs":{"reasoning_effort":"low","preserve_thinking":true}`, "low"},
		// the thinking switch of other models: false = the least reasoning
		{`,"chat_template_kwargs":{"enable_thinking":false}`, "low"},
		{`,"chat_template_kwargs":{"enable_thinking":true}`, "xhigh"},
		{`,"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"none"`, "low"},
		{`,"chat_template_kwargs":{"enable_thinking":true},"reasoning_effort":"low"`, "low"},
		{`,"reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"low"}`, "low"},
		{`,"chat_template_kwargs":{"evil":"{{ x }}","current_date":"1999-01-01"}`, "xhigh"},
		// refused: unknown level, conflicts, wrong types
		{`,"reasoning_effort":"ultra"`, ""},
		{`,"reasoning_effort":3`, ""},
		{`,"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"high"`, ""},
		{`,"chat_template_kwargs":{"enable_thinking":"no"}`, ""},
		{`,"reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"high"}`, ""},
		{`,"chat_template_kwargs":[]`, ""},
	}
	for _, c := range cases {
		n, err := normalize([]byte(pre+c.extra+`}`), "m", nil, 100, 1500, "xhigh")
		if c.want == "" {
			if err == nil || err.status != 400 {
				t.Errorf("%s: accepted, want 400", c.extra)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", c.extra, err)
			continue
		}
		m := decode(t, n.body)
		if _, ok := m["reasoning_effort"]; ok {
			t.Errorf("%s: top-level reasoning_effort sent upstream", c.extra)
		}
		kw := m["chat_template_kwargs"].(map[string]any)
		if kw["reasoning_effort"] != c.want || len(kw) != 1 {
			t.Errorf("%s: chat_template_kwargs = %v, want only effort %s", c.extra, kw, c.want)
		}
	}
}

// With no Effort configured the filter behaves as the first releases did: the top-level
// field passes as sent, and chat_template_kwargs keeps only enable_thinking.
func TestNoEffortKeepsOldBehaviour(t *testing.T) {
	n, err := normalize([]byte(`{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"high","enable_thinking":true}}`), "m", nil, 100, 1500, "")
	if err != nil {
		t.Fatal(err)
	}
	m := decode(t, n.body)
	if m["reasoning_effort"] != "low" {
		t.Errorf("reasoning_effort = %v", m["reasoning_effort"])
	}
	if kw := m["chat_template_kwargs"].(map[string]any); len(kw) != 1 || kw["enable_thinking"] != true {
		t.Errorf("chat_template_kwargs = %v", kw)
	}
}

func TestEffortLevel(t *testing.T) {
	if EffortLevel("medium") != "medium" || EffortLevel("off") != "low" || EffortLevel("max") != "xhigh" || EffortLevel("bogus") != "" {
		t.Error("EffortLevel")
	}
}

func TestEffortErrorEchoesClientValue(t *testing.T) {
	_, err := normalize([]byte(`{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"medium","chat_template_kwargs":{"enable_thinking":false}}`), "m", nil, 100, 1500, "xhigh")
	if err == nil || !strings.Contains(err.msg, `"medium"`) {
		t.Fatalf("error %v", err)
	}
}

func TestForcedToolChoiceRefused(t *testing.T) {
	const f = `{"model":"m","messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}]%s}`
	for tc, ok := range map[string]bool{
		``: true, `,"tool_choice":null`: true, `,"tool_choice":"auto"`: true, `,"tool_choice":"none"`: true,
		`,"tool_choice":"required"`: false, `,"tool_choice":{"type":"function","function":{"name":"f"}}`: false, `,"tool_choice":5`: false,
	} {
		n, err := normalize([]byte(strings.Replace(f, "%s", tc, 1)), "m", nil, 32768, 1500, "xhigh")
		if ok && err != nil {
			t.Errorf("%s: refused: %v", tc, err)
		}
		if ok && err == nil && decode(t, n.body)["tools"] == nil {
			t.Errorf("%s: tools lost", tc)
		}
		if !ok && (err == nil || err.status != 400 || err.param != "tool_choice") {
			t.Errorf("%s: want a 400 on tool_choice, got %+v", tc, err)
		}
	}
}
