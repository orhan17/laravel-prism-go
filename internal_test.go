package prism

import (
	"net/http"
	"strings"
	"testing"
	"time"
)

func TestRedact(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"Incorrect API key provided: sk-live-123.", "Incorrect API key provided: [redacted]."},
		{"Incorrect API key provided: sk-proj-ab*********wxyz.", "Incorrect API key provided: [redacted]."},
		{"gsk_ab****cd and xai-12***34", "[redacted] and [redacted]"},
		{"a task-runner** isn't a key", "a task-runner** isn't a key"},
		{"no key here", "no key here"},
	} {
		if got := redact(tc.in, "sk-live-123"); got != tc.want {
			t.Errorf("redact(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	if got := redact("blank key stays", "  "); got != "blank key stays" {
		t.Errorf("blank key: %q", got)
	}
}

func TestErrorDetails(t *testing.T) {
	for _, tc := range []struct{ body, typ, msg string }{
		{`{"error":{"type":"invalid_request_error","message":"Bad"}}`, "invalid_request_error", "Bad"},
		{`{"error":{"status":"RESOURCE_EXHAUSTED","message":"Quota"}}`, "RESOURCE_EXHAUSTED", "Quota"},
		{`{"error":{"code":429,"message":"Slow"}}`, "429", "Slow"},
		{`{"error":{"code":"rate_limit_exceeded"}}`, "", `{"error":{"code":"rate_limit_exceeded"}}`},
		{`{"error":"model not found"}`, "", "model not found"},
		{`{"message":"Unauthorized"}`, "", "Unauthorized"},
		{`{"detail":"Not Found"}`, "", "Not Found"},
		{`upstream timeout`, "", "upstream timeout"},
		{`{}`, "", "{}"},
	} {
		typ, msg := errorDetails([]byte(tc.body))
		if typ != tc.typ || msg != tc.msg {
			t.Errorf("errorDetails(%s) = %q, %q; want %q, %q", tc.body, typ, msg, tc.typ, tc.msg)
		}
	}
	long := strings.Repeat("x", 600)
	if _, msg := errorDetails([]byte(long)); len(msg) != 503 || !strings.HasSuffix(msg, "...") {
		t.Errorf("long body: %d chars", len(msg))
	}
	if got := truncate("abc", 3); got != "abc" {
		t.Errorf("truncate at the limit: %q", got)
	}
}

func TestRetryAfter(t *testing.T) {
	h := http.Header{}
	h.Set("Retry-After", "1.5")
	if got := retryAfter(h, nil); got != 1500*time.Millisecond {
		t.Errorf("header: %s", got)
	}
	h.Set("Retry-After", "0")
	body := []byte(`{"error":{"details":[{"@type":"type.googleapis.com/google.rpc.Help"},{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"7s"}]}}`)
	if got := retryAfter(h, body); got != 7*time.Second {
		t.Errorf("body: %s", got)
	}
	if got := retryAfter(http.Header{}, []byte(`{"error":{"details":[{"@type":"x.RetryInfo","retryDelay":"soon"}]}}`)); got != 0 {
		t.Errorf("bad delay: %s", got)
	}
}

func TestRateLimitHeaders(t *testing.T) {
	now := time.Date(2026, 12, 4, 10, 0, 0, 0, time.UTC)
	h := http.Header{}
	h.Set("x-ratelimit-limit-requests", "500")
	h.Set("x-ratelimit-reset-requests", "1m30s")
	h.Set("x-ratelimit-remaining-tokens", "99")
	h.Set("x-ratelimit-limit-tokens", "nope")
	limits := openAIRateLimits(h, now)
	if len(limits) != 2 {
		t.Fatalf("limits: %+v", limits)
	}
	if limits[0].Name != "requests" || *limits[0].Limit != 500 || limits[0].Remaining != nil || !limits[0].ResetsAt.Equal(now.Add(90*time.Second)) {
		t.Errorf("requests: %+v", limits[0])
	}
	if limits[1].Name != "tokens" || limits[1].Limit != nil || *limits[1].Remaining != 99 || limits[1].ResetsAt != nil {
		t.Errorf("tokens: %+v", limits[1])
	}
	if got := openAIRateLimits(http.Header{}, now); len(got) != 0 {
		t.Errorf("no headers: %+v", got)
	}

	a := http.Header{}
	a.Set("anthropic-ratelimit-requests-limit", "50")
	a.Set("anthropic-ratelimit-requests-remaining", "49")
	a.Set("anthropic-ratelimit-requests-reset", "2026-12-04T10:00:30Z")
	a.Set("anthropic-ratelimit-input-tokens-limit", "x")
	a.Set("anthropic-ratelimit-", "1")
	a.Set("request-id", "req_1")
	al := anthropicRateLimits(a, now)
	if len(al) != 2 || al[0].Name != "input-tokens" || al[0].Limit != nil || al[1].Name != "requests" {
		t.Fatalf("anthropic: %+v", al)
	}
	if *al[1].Limit != 50 || *al[1].Remaining != 49 || !al[1].ResetsAt.Equal(now.Add(30*time.Second)) {
		t.Errorf("requests: %+v", al[1])
	}
}

func TestStripFenceAndDecode(t *testing.T) {
	for in, want := range map[string]string{
		"```json\n{\"a\":1}\n```": `{"a":1}`,
		"```\n{\"a\":1}```":       `{"a":1}`,
		"  {\"a\":1} ":            `{"a":1}`,
		"```{\"a\":1}```":         `{"a":1}`,
	} {
		if got := stripFence(in); got != want {
			t.Errorf("stripFence(%q) = %q, want %q", in, got, want)
		}
	}

	var out struct{ A int }
	res := &StructuredResponse{Structured: map[string]any{"a": 2}}
	if err := res.Decode(&out); err != nil || out.A != 2 {
		t.Errorf("from the map: %v %+v", err, out)
	}
	res = &StructuredResponse{Text: "not json"}
	err := res.Decode(&out)
	if decoding, ok := err.(*StructuredDecodingError); !ok || decoding.Text != "not json" {
		t.Errorf("bad text: %v", err)
	}
}

func TestUsageAndBuildResponse(t *testing.T) {
	one, two := 1, 2
	sum := Usage{PromptTokens: 1, CompletionTokens: 2, CacheReadInputTokens: &one}.
		Add(Usage{PromptTokens: 3, CompletionTokens: 4, CacheReadInputTokens: &two, ThoughtTokens: &two})
	if sum.PromptTokens != 4 || sum.CompletionTokens != 6 || *sum.CacheReadInputTokens != 3 || *sum.ThoughtTokens != 2 || sum.CacheWriteInputTokens != nil {
		t.Errorf("sum: %+v", sum)
	}
	if *sum.ThoughtTokens != 2 || one != 1 {
		t.Error("Add changed its inputs")
	}

	empty := BuildResponse()
	if empty.FinishReason != FinishStop || empty.Text != "" || len(empty.Messages) != 0 {
		t.Errorf("empty: %+v", empty)
	}

	call := ToolCall{ID: "c1", Name: "add"}
	result := ToolResult{ToolCallID: "c1", Result: "2"}
	res := BuildResponse(
		Step{Text: "Adding", FinishReason: FinishToolCalls, ToolCalls: []ToolCall{call}, ToolResults: []ToolResult{result},
			Usage: Usage{PromptTokens: 5}, Messages: []Message{User("1+1?")}},
		Step{Text: "2", FinishReason: FinishStop, Usage: Usage{PromptTokens: 7}, Meta: Meta{ID: "last"},
			Messages:          []Message{User("1+1?"), Assistant("Adding", call), ToolResultMessage{ToolResults: []ToolResult{result}}},
			AdditionalContent: map[string]any{"k": "v"}},
	)
	if res.Text != "2" || res.Meta.ID != "last" || res.Usage.PromptTokens != 12 || len(res.ToolCalls) != 1 || len(res.ToolResults) != 1 {
		t.Errorf("response: %+v", res)
	}
	if len(res.Messages) != 4 || res.Messages[3].(AssistantMessage).Content != "2" || res.AdditionalContent["k"] != "v" {
		t.Errorf("messages: %+v", res.Messages)
	}

	withTools := BuildResponse(Step{Text: "x", FinishReason: FinishToolCalls, ToolCalls: []ToolCall{call}, ToolResults: []ToolResult{result}})
	if len(withTools.Messages) != 2 {
		t.Errorf("tool results message: %+v", withTools.Messages)
	}
}

func TestMergeOptionsSkips(t *testing.T) {
	body := map[string]any{"model": "m"}
	mergeOptions(body, map[string]any{"schema": 1, "seed": 2, "model": "override"}, "schema")
	if _, ok := body["schema"]; ok || body["seed"] != 2 || body["model"] != "override" {
		t.Errorf("body: %+v", body)
	}
	n := 3
	if got := optionalInt(&n); got == &n || *got != 3 {
		t.Error("optionalInt didn't copy")
	}
	if optionalInt(nil) != nil {
		t.Error("nil")
	}
}

func TestFits(t *testing.T) {
	for _, tc := range []struct {
		schema *Schema
		value  any
		want   bool
	}{
		{StringSchema("", ""), "x", true},
		{StringSchema("", ""), 1.0, false},
		{NumberSchema("", ""), 1.5, true},
		{NumberSchema("", ""), "1", false},
		{IntegerSchema("", ""), 2.0, true},
		{IntegerSchema("", ""), 2.5, false},
		{IntegerSchema("", ""), "2", false},
		{BooleanSchema("", ""), false, true},
		{BooleanSchema("", ""), "true", false},
		{ArraySchema("", "", nil), []any{}, true},
		{ArraySchema("", "", nil), map[string]any{}, false},
		{ObjectSchema("", "", nil), map[string]any{}, true},
		{ObjectSchema("", "", nil), []any{}, false},
		{StringSchema("", ""), nil, false},
		{StringSchema("", "").AsNullable(), nil, true},
		{RawSchema("", map[string]any{}), nil, true},
		{EnumSchema("", "", "a"), 3.0, true},
	} {
		if got := fits(tc.schema, tc.value); got != tc.want {
			t.Errorf("fits(%s, %#v) = %v, want %v", tc.schema.Type, tc.value, got, tc.want)
		}
	}
}
