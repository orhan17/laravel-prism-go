package prism_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	"go.laravel.com/httpclienttest"

	prism "github.com/orhan17/laravel-prism-go"
)

func TestGroqGeneratesTextThroughChatCompletions(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.groq.com/openai/v1/chat/completions", httpclienttest.Text(`{
		"id":"chatcmpl-1","object":"chat.completion","model":"llama-3.3-70b-versatile",
		"choices":[{"index":0,"message":{"role":"assistant","content":"Hi!","reasoning":"Simple."},"finish_reason":"stop"}],
		"usage":{"prompt_tokens":20,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":8}}}`).
		WithHeader("x-ratelimit-limit-tokens", "6000").
		WithHeader("x-ratelimit-remaining-tokens", "5977").
		WithHeader("x-ratelimit-reset-tokens", "7.66s"))

	res, err := prism.Text().Using(prism.Groq, "llama-3.3-70b-versatile").WithSystemPrompt("Hi.").WithPrompt("Hello").
		WithMaxTokens(50).AsText(client.Context())
	noError(t, err)

	equal(t, "text", res.Text, "Hi!")
	equal(t, "thinking", res.AdditionalContent["thinking"], any("Simple."))
	equal(t, "prompt", res.Usage.PromptTokens, 12)
	equal(t, "cached", deref(res.Usage.CacheReadInputTokens), 8)
	equal(t, "limit", res.Meta.RateLimits[0].Name, "tokens")
	equal(t, "remaining", deref(res.Meta.RateLimits[0].Remaining), 5977)

	req := http.Sent()[0]
	equal(t, "auth", req.Header.Get("Authorization"), "Bearer "+groqKey)
	body := jsonBody(t, req)
	equal(t, "system", path(body, "messages", 0, "role"), any("system"))
	equal(t, "user", path(body, "messages", 1, "content"), any("Hello"))
	equal(t, "max tokens", body["max_tokens"], any(50.0))
}

func TestChatProvidersStreamToolCallsByIndex(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.x.ai/v1/chat/completions", httpclienttest.NewSequence(
		sse(
			`{"id":"c1","model":"grok-4","choices":[{"delta":{"role":"assistant","content":"Let me add."}}]}`,
			`{"id":"c1","choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_b","function":{"name":"add","arguments":"{\"a\":"}}]}}]}`,
			`{"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","function":{"name":"add","arguments":"{\"a\":1}"}}]}}]}`,
			`{"id":"c1","choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"2}"}}]},"finish_reason":"tool_calls"}]}`,
			`{"id":"c1","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":4}}`,
			`[DONE]`,
		),
		sse(`{"choices":[{"delta":{"content":"3"},"finish_reason":"stop"}]}`, `[DONE]`),
	))
	var got []int
	add := prism.NewTool("add").WithNumberParameter("a", "").Using(func(_ context.Context, a prism.Arguments) (string, error) {
		got = append(got, a.Int("a"))
		return "ok", nil
	})

	events, err := collect(t, client.Context(), prism.Text().Using(prism.XAI, "grok-4").WithTools(add).WithMaxSteps(2).WithPrompt("Add"))
	noError(t, err)

	equal(t, "calls in index order", len(got) == 2 && got[0] == 1 && got[1] == 2, true)
	equal(t, "usage", last[prism.StreamEndEvent](t, events).Usage.PromptTokens, 10)
	body := sent(t, http, 0)
	equal(t, "usage option", path(body, "stream_options", "include_usage"), any(true))
	second := sent(t, http, 1)
	equal(t, "assistant tool call", path(second, "messages", 1, "tool_calls", 0, "id"), any("call_a"))
	equal(t, "tool message", path(second, "messages", 2, "tool_call_id"), any("call_a"))
	equal(t, "tool message 2", path(second, "messages", 3, "tool_call_id"), any("call_b"))
	equal(t, "tool def", path(body, "tools", 0, "function", "name"), any("add"))
}

func TestChatStructuredModes(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.mistral.ai/v1/chat/completions", httpclienttest.Text(
		`{"choices":[{"message":{"content":"`+"```json\\n{\\\"ok\\\":true}\\n```"+`"},"finish_reason":"stop"}]}`))
	schema := prism.ObjectSchema("result", "", []*prism.Schema{prism.BooleanSchema("ok", "")}, "ok")

	res, err := prism.Structured().Using(prism.Mistral, "mistral-large").WithSchema(schema).WithPrompt("?").AsStructured(client.Context())
	noError(t, err)
	equal(t, "fenced JSON decoded", res.Structured["ok"], any(true))
	body := sent(t, http, 0)
	equal(t, "json mode", path(body, "response_format", "type"), any("json_object"))
	if _, ok := body["stream_options"]; ok {
		t.Error("stream options sent without streaming")
	}

	_, err = prism.Structured().Using(prism.Mistral, "mistral-large").WithSchema(schema).
		UsingStructuredMode(prism.StructuredNative).WithPrompt("?").AsStructured(client.Context())
	noError(t, err)
	body = sent(t, http, 1)
	equal(t, "native", path(body, "response_format", "type"), any("json_schema"))
	equal(t, "schema", path(body, "response_format", "json_schema", "schema", "type"), any("object"))
}

func TestChatStreamErrorsAndReasoning(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.deepseek.com/*", httpclienttest.NewSequence(
		sse(`{"choices":[{"delta":{"reasoning_content":"Think"}}]}`, `{"choices":[{"delta":{"content":"Answer"}}]}`, `[DONE]`),
		sse(`{"choices":[{"delta":{"content":"Par"}}]}`, `{"error":{"message":"Internal","type":"server_error"}}`),
		sse(`{"error":{"message":"Slow down","code":"rate_limit_exceeded"}}`),
		httpclienttest.Text(`{"choices":[{"message":{"content":"x","refusal":"I can't."},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":9,"completion_tokens":1,"prompt_cache_hit_tokens":4}}`),
	))
	req := prism.Text().Using(prism.DeepSeek, "deepseek-reasoner").WithPrompt("?")

	events, err := collect(t, client.Context(), req)
	noError(t, err)
	equal(t, "thinking", last[prism.ThinkingEvent](t, events).Delta, "Think")
	equal(t, "text", text(events), "Answer")
	equal(t, "[DONE] without a finish reason is stop", last[prism.StreamEndEvent](t, events).FinishReason, prism.FinishStop)

	events, err = collect(t, client.Context(), req)
	noError(t, err)
	equal(t, "error", last[prism.ErrorEvent](t, events).ErrorType, "server_error")
	equal(t, "finish", last[prism.StreamEndEvent](t, events).FinishReason, prism.FinishError)

	_, err = collect(t, client.Context(), req)
	if !errors.Is(err, prism.ErrRateLimited) {
		t.Errorf("got %v, want rate limited", err)
	}

	res, err := req.AsText(client.Context())
	noError(t, err)
	equal(t, "refusal", res.FinishReason, prism.FinishRefusal)
	equal(t, "cache hits", deref(res.Usage.CacheReadInputTokens), 4)
	equal(t, "prompt", res.Usage.PromptTokens, 5)
	equal(t, "stream options", path(sent(t, http, 0), "stream_options", "include_usage"), any(true))
}

func TestChatFinishReasons(t *testing.T) {
	for reason, want := range map[string]prism.FinishReason{
		"length":         prism.FinishLength,
		"content_filter": prism.FinishContentFilter,
		"tool_calls":     prism.FinishToolCalls,
		"error":          prism.FinishError,
		"weird":          prism.FinishOther,
		"":               prism.FinishUnknown,
	} {
		client := newApp(t)
		fakeHTTP(client).Respond("api.mistral.ai/*", httpclienttest.Text(`{"choices":[{"message":{"content":"x"},"finish_reason":"`+reason+`"}]}`))
		res, err := prism.Text().Using(prism.Mistral, "m").WithPrompt("x").AsText(client.Context())
		noError(t, err)
		equal(t, reason, res.FinishReason, want)
	}
}

func TestOpenRouterHeadersAndEmbeddingProviders(t *testing.T) {
	client := newAppWith(t, map[string]string{
		"OPENROUTER_SITE_HTTP_REFERER": "https://acme.test",
		"OPENROUTER_SITE_X_TITLE":      "Acme",
	}, nil)
	http := fakeHTTP(client).
		Respond("openrouter.ai/api/v1/chat/completions", httpclienttest.Text(`{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`)).
		Respond("api.voyageai.com/v1/embeddings", httpclienttest.Text(`{"data":[{"embedding":[1,2],"index":0}],"usage":{"total_tokens":2}}`))

	_, err := prism.Text().Using(prism.OpenRouter, "openai/gpt-4o").WithPrompt("Hi").AsText(client.Context())
	noError(t, err)
	req := http.Sent()[0]
	equal(t, "referer", req.Header.Get("HTTP-Referer"), "https://acme.test")
	equal(t, "title", req.Header.Get("X-Title"), "Acme")

	res, err := prism.Embeddings().Using(prism.VoyageAI, "voyage-3").FromInput("x").AsEmbeddings(client.Context())
	noError(t, err)
	equal(t, "voyage", res.Usage.Tokens, 2)
	equal(t, "voyage auth", http.Sent()[1].Header.Get("Authorization"), "Bearer voyage-key")

	for _, p := range []prism.Provider{prism.DeepSeek, prism.Groq} {
		_, err = prism.Embeddings().Using(p, "x").FromInput("x").AsEmbeddings(client.Context())
		if !errors.Is(err, prism.ErrUnsupported) {
			t.Errorf("%s: got %v, want unsupported", p, err)
		}
	}
	_, err = prism.Text().Using(prism.VoyageAI, "voyage-3").WithPrompt("x").AsText(client.Context())
	if !errors.Is(err, prism.ErrUnsupported) {
		t.Errorf("voyage text: got %v", err)
	}
	_, err = collect(t, client.Context(), prism.Text().Using(prism.VoyageAI, "voyage-3").WithPrompt("x"))
	if !errors.Is(err, prism.ErrUnsupported) {
		t.Errorf("voyage stream: got %v", err)
	}
	http.AssertSentCount(2)
}

func TestChatSendsMediaAndToolChoice(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.Text(`{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`))
	noop := prism.NewTool("noop").Using(func(context.Context, prism.Arguments) (string, error) { return "", nil })

	_, err := prism.Text().Using(prism.Groq, "m").WithTools(noop).WithToolChoice("noop").
		WithPrompt("Look", prism.ImageURL("https://example.com/a.png"), prism.Document([]byte("%PDF"), "application/pdf")).
		AsText(client.Context())
	noError(t, err)
	body := sent(t, http, 0)
	equal(t, "choice", path(body, "tool_choice", "function", "name"), any("noop"))
	equal(t, "image", path(body, "messages", 0, "content", 1, "image_url", "url"), any("https://example.com/a.png"))
	equal(t, "file", path(body, "messages", 0, "content", 2, "file", "filename"), any("document.pdf"))
	if !strings.HasPrefix(path(body, "messages", 0, "content", 2, "file", "file_data").(string), "data:application/pdf;base64,") {
		t.Error("file data")
	}

	for choice, want := range map[prism.ToolChoice]string{prism.ToolChoiceAny: "required", prism.ToolChoiceNone: "none"} {
		_, err := prism.Text().Using(prism.Groq, "m").WithTools(noop).WithToolChoice(choice).WithPrompt("x").AsText(client.Context())
		noError(t, err)
		reqs := http.Sent()
		equal(t, string(choice), jsonBody(t, reqs[len(reqs)-1])["tool_choice"], any(want))
	}
}

func TestStructuredOutputCutShortIsNotAnError(t *testing.T) {
	client := newApp(t)
	fakeHTTP(client).Respond("api.mistral.ai/*", httpclienttest.NewSequence(
		httpclienttest.Text(`{"choices":[{"message":{"content":"{\"year\":"},"finish_reason":"length"}]}`),
		httpclienttest.Text(`{"choices":[{"message":{"content":"{\"year\":"},"finish_reason":"stop"}]}`),
		httpclienttest.Text(`{"choices":[{"message":{"content":"I can't help.","refusal":"I can't help."},"finish_reason":"stop"}]}`),
	))
	req := prism.Structured().Using(prism.Mistral, "m").WithPrompt("?").
		WithSchema(prism.ObjectSchema("movie", "", []*prism.Schema{prism.IntegerSchema("year", "")}, "year"))

	res, err := req.AsStructured(client.Context())
	noError(t, err)
	equal(t, "finish", res.FinishReason, prism.FinishLength)
	equal(t, "no output", res.Structured == nil, true)

	_, err = req.AsStructured(client.Context())
	var decoding *prism.StructuredDecodingError
	if !errors.As(err, &decoding) || decoding.Text != `{"year":` {
		t.Errorf("got %v, want a decoding error", err)
	}

	res, err = req.AsStructured(client.Context())
	noError(t, err)
	equal(t, "refusal", res.FinishReason, prism.FinishRefusal)
	equal(t, "refusal text", res.AdditionalContent["refusal"], any("I can't help."))
}
