package prism_test

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"go.laravel.com/httpclienttest"

	prism "github.com/orhan17/laravel-prism-go"
)

func TestAnthropicGeneratesText(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.anthropic.com/v1/messages", httpclienttest.Text(`{
		"id":"msg_01","type":"message","role":"assistant","model":"claude-sonnet-4-5-20250929",
		"content":[{"type":"text","text":"Hello there."}],
		"stop_reason":"end_turn",
		"usage":{"input_tokens":12,"output_tokens":4,"cache_creation_input_tokens":3,"cache_read_input_tokens":0}}`).
		WithHeader("anthropic-ratelimit-requests-limit", "50").
		WithHeader("anthropic-ratelimit-requests-remaining", "49").
		WithHeader("anthropic-ratelimit-requests-reset", "2026-12-04T10:00:00Z").
		WithHeader("anthropic-ratelimit-input-tokens-limit", "80000").
		WithHeader("anthropic-ratelimit-input-tokens-remaining", "79000"))

	res, err := prism.Text().Using(prism.Anthropic, "claude-sonnet-4-5").
		WithSystemPrompts("Be brief.", "Be kind.").
		WithMessages(prism.User("Hi"), prism.Assistant("Hello!"), prism.System("Use English.")).
		WithPrompt("Again?").
		UsingTopK(40).
		AsText(client.Context())
	noError(t, err)

	equal(t, "text", res.Text, "Hello there.")
	equal(t, "finish", res.FinishReason, prism.FinishStop)
	equal(t, "prompt", res.Usage.PromptTokens, 12)
	equal(t, "cache writes", deref(res.Usage.CacheWriteInputTokens), 3)
	equal(t, "cache reads", deref(res.Usage.CacheReadInputTokens), 0)
	equal(t, "limits", len(res.Meta.RateLimits), 2)
	equal(t, "sorted", res.Meta.RateLimits[0].Name, "input-tokens")
	equal(t, "requests remaining", deref(res.Meta.RateLimits[1].Remaining), 49)
	equal(t, "reset", res.Meta.RateLimits[1].ResetsAt.Equal(time.Date(2026, 12, 4, 10, 0, 0, 0, time.UTC)), true)

	req := http.Sent()[0]
	equal(t, "key", req.Header.Get("x-api-key"), anthropicKey)
	equal(t, "version", req.Header.Get("anthropic-version"), "2023-06-01")
	equal(t, "beta", req.Header.Get("anthropic-beta"), "beta-one,beta-two")
	equal(t, "no bearer", req.Header.Get("Authorization"), "")
	body := jsonBody(t, req)
	equal(t, "max tokens", body["max_tokens"], any(64000.0))
	equal(t, "top k", body["top_k"], any(40.0))
	equal(t, "system", path(body, "system", 1, "text"), any("Be kind."))
	equal(t, "system message moved", path(body, "system", 2, "text"), any("Use English."))
	equal(t, "messages", len(body["messages"].([]any)), 3)
	equal(t, "assistant", path(body, "messages", 1, "content", 0, "text"), any("Hello!"))
}

func TestAnthropicRunsToolsAndReplaysThinking(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.anthropic.com/*", httpclienttest.NewSequence(
		httpclienttest.Text(`{"id":"msg_1","model":"claude","stop_reason":"tool_use","content":[
			{"type":"thinking","thinking":"Need the weather.","signature":"sig-1"},
			{"type":"redacted_thinking","data":"opaque"},
			{"type":"text","text":"Let me check."},
			{"type":"tool_use","id":"toolu_1","name":"weather","input":{"city":"Detroit"}}],
			"usage":{"input_tokens":10,"output_tokens":5}}`),
		httpclienttest.Text(`{"id":"msg_2","model":"claude","stop_reason":"end_turn","content":[{"type":"text","text":"It's cold."}],
			"usage":{"input_tokens":20,"output_tokens":3}}`),
	))
	weather := prism.NewTool("weather").For("Weather").WithStringParameter("city", "City").
		WithProviderOptions(map[string]any{"cache_control": map[string]any{"type": "ephemeral"}}).
		Using(func(_ context.Context, args prism.Arguments) (string, error) {
			return "-5C in " + args.String("city"), nil
		})

	res, err := prism.Text().Using(prism.Anthropic, "claude").WithTools(weather).WithMaxSteps(2).
		WithToolChoice("weather").
		WithProviderOptions(map[string]any{"thinking": map[string]any{"type": "enabled", "budget_tokens": 1024}}).
		WithPrompt("Weather in Detroit?").AsText(client.Context())
	noError(t, err)

	equal(t, "text", res.Text, "It's cold.")
	equal(t, "thinking", res.Steps[0].AdditionalContent["thinking"], any("Need the weather."))

	first := sent(t, http, 0)
	equal(t, "input schema", path(first, "tools", 0, "input_schema", "type"), any("object"))
	equal(t, "tool option", path(first, "tools", 0, "cache_control", "type"), any("ephemeral"))
	equal(t, "tool choice", path(first, "tool_choice", "type"), any("tool"))
	equal(t, "tool choice name", path(first, "tool_choice", "name"), any("weather"))
	equal(t, "thinking option", path(first, "thinking", "budget_tokens"), any(1024.0))

	second := sent(t, http, 1)
	assistant := path(second, "messages", 1, "content")
	equal(t, "thinking replayed", path(assistant, 0, "signature"), any("sig-1"))
	equal(t, "redacted replayed", path(assistant, 1, "data"), any("opaque"))
	equal(t, "text", path(assistant, 2, "text"), any("Let me check."))
	equal(t, "tool use", path(assistant, 3, "input", "city"), any("Detroit"))
	equal(t, "tool result", path(second, "messages", 2, "content", 0, "type"), any("tool_result"))
	equal(t, "tool use id", path(second, "messages", 2, "content", 0, "tool_use_id"), any("toolu_1"))
	equal(t, "result", path(second, "messages", 2, "content", 0, "content"), any("-5C in Detroit"))
}

func TestAnthropicStructuredOutputUsesOutputConfig(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.anthropic.com/*", httpclienttest.Text(`{"id":"m","stop_reason":"end_turn",
		"content":[{"type":"text","text":"{\"summary\":\"Sunny\"}"}],"usage":{"input_tokens":1,"output_tokens":1}}`))

	schema := prism.ObjectSchema("weather", "Weather", []*prism.Schema{prism.StringSchema("summary", "Summary")}, "summary")
	res, err := prism.Structured().Using(prism.Anthropic, "claude-sonnet-4-5").WithSchema(schema).
		WithProviderOptions(map[string]any{"output_config": map[string]any{"effort": "low"}}).
		WithPrompt("Weather?").AsStructured(client.Context())
	noError(t, err)

	equal(t, "summary", res.Structured["summary"], any("Sunny"))
	body := sent(t, http, 0)
	equal(t, "format", path(body, "output_config", "format", "type"), any("json_schema"))
	equal(t, "schema", path(body, "output_config", "format", "schema", "required", 0), any("summary"))
	equal(t, "effort kept", path(body, "output_config", "effort"), any("low"))
}

func TestAnthropicResumesPausedTurns(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.anthropic.com/*", httpclienttest.NewSequence(
		httpclienttest.Text(`{"id":"m1","stop_reason":"pause_turn","content":[{"type":"text","text":"Searching"}],"usage":{"input_tokens":1,"output_tokens":1}}`),
		httpclienttest.Text(`{"id":"m2","stop_reason":"end_turn","content":[{"type":"text","text":"Found it."}],"usage":{"input_tokens":1,"output_tokens":1}}`),
	))

	res, err := prism.Text().Using(prism.Anthropic, "claude").WithMaxSteps(3).WithPrompt("Search").AsText(client.Context())
	noError(t, err)
	equal(t, "text", res.Text, "Found it.")
	equal(t, "steps", len(res.Steps), 2)
	http.AssertSentCount(2)

	client2 := newApp(t)
	fakeHTTP(client2).Respond("api.anthropic.com/*", httpclienttest.Text(`{"id":"m1","stop_reason":"pause_turn","content":[]}`))
	res, err = prism.Text().Using(prism.Anthropic, "claude").WithPrompt("Search").AsText(client2.Context())
	noError(t, err)
	equal(t, "paused", res.FinishReason, prism.FinishPause)
}

func TestAnthropicStreams(t *testing.T) {
	client := newApp(t)
	fakeHTTP(client).Respond("api.anthropic.com/*", httpclienttest.NewSequence(
		namedSSE(
			"message_start", `{"type":"message_start","message":{"id":"msg_1","model":"claude","usage":{"input_tokens":25,"cache_read_input_tokens":5}}}`,
			"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}`,
			"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me think."}}`,
			"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig"}}`,
			"content_block_stop", `{"type":"content_block_stop","index":0}`,
			"content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`,
			"ping", `{"type":"ping"}`,
			"content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Checking"}}`,
			"content_block_stop", `{"type":"content_block_stop","index":1}`,
			"content_block_start", `{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"search","input":{}}}`,
			"content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"q\":"}}`,
			"content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\"go\"}"}}`,
			"content_block_stop", `{"type":"content_block_stop","index":2}`,
			"message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":15}}`,
			"message_stop", `{"type":"message_stop"}`,
		),
		namedSSE(
			"message_start", `{"type":"message_start","message":{"id":"msg_2","model":"claude","usage":{"input_tokens":40}}}`,
			"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Done."}}`,
			"message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}`,
		),
	))
	var query string
	search := prism.NewTool("search").WithStringParameter("q", "").Using(func(_ context.Context, a prism.Arguments) (string, error) {
		query = a.String("q")
		return "results", nil
	})

	events, err := collect(t, client.Context(), prism.Text().Using(prism.Anthropic, "claude").WithTools(search).WithMaxSteps(2).WithPrompt("Go?"))
	noError(t, err)

	equal(t, "query", query, "go")
	equal(t, "order", strings.Join(types(events), ","), "stream_start,step_start,"+
		"thinking_start,thinking_delta,thinking_complete,text_start,text_delta,text_complete,tool_call_delta,tool_call_delta,tool_call,tool_result,step_finish,"+
		"step_start,text_start,text_delta,text_complete,step_finish,stream_end")
	end := last[prism.StreamEndEvent](t, events)
	equal(t, "prompt", end.Usage.PromptTokens, 65)
	equal(t, "completion", end.Usage.CompletionTokens, 17)
	equal(t, "cache reads", deref(end.Usage.CacheReadInputTokens), 5)
	equal(t, "finish", end.FinishReason, prism.FinishStop)
}

func TestAnthropicStreamErrors(t *testing.T) {
	client := newApp(t)
	fakeHTTP(client).Respond("api.anthropic.com/*", httpclienttest.NewSequence(
		namedSSE(
			"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}`,
			"error", `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`,
		),
		namedSSE("error", `{"type":"error","error":{"type":"rate_limit_error","message":"Too many"}}`),
		httpclienttest.Text(`{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`).WithStatus(529),
	))

	events, err := collect(t, client.Context(), prism.Text().Using(prism.Anthropic, "claude").WithPrompt("Hi"))
	noError(t, err)
	equal(t, "error type", last[prism.ErrorEvent](t, events).ErrorType, "overloaded_error")
	equal(t, "finish", last[prism.StepFinishEvent](t, events).FinishReason, prism.FinishError)
	equal(t, "end", last[prism.StreamEndEvent](t, events).FinishReason, prism.FinishError)

	_, err = collect(t, client.Context(), prism.Text().Using(prism.Anthropic, "claude").WithPrompt("Hi"))
	if !errors.Is(err, prism.ErrRateLimited) {
		t.Errorf("got %v, want a rate limit", err)
	}

	_, err = collect(t, client.Context(), prism.Text().Using(prism.Anthropic, "claude").WithPrompt("Hi"))
	var overloaded *prism.OverloadedError
	if !errors.As(err, &overloaded) || overloaded.Message != "Overloaded" {
		t.Errorf("got %v, want overloaded", err)
	}
}

func TestAnthropicSendsMediaAndHasNoEmbeddings(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.anthropic.com/*", httpclienttest.Text(`{"stop_reason":"end_turn","content":[]}`))

	_, err := prism.Text().Using(prism.Anthropic, "claude").
		WithPrompt("Read these", prism.Image([]byte("GIF89a"), "image/gif"), prism.DocumentText("Notes", "notes.txt"),
			prism.DocumentURL("https://example.com/a.pdf"), prism.Audio([]byte("x"), "audio/mpeg")).
		AsText(client.Context())
	noError(t, err)

	content := path(sent(t, http, 0), "messages", 0, "content")
	equal(t, "image", path(content, 0, "source", "media_type"), any("image/gif"))
	equal(t, "text document", path(content, 1, "source", "type"), any("text"))
	equal(t, "title", path(content, 1, "title"), any("notes.txt"))
	equal(t, "url document", path(content, 2, "source", "url"), any("https://example.com/a.pdf"))
	equal(t, "audio skipped, prompt last", path(content, 3, "text"), any("Read these"))

	_, err = prism.Embeddings().Using(prism.Anthropic, "claude").FromInput("x").AsEmbeddings(client.Context())
	if !errors.Is(err, prism.ErrUnsupported) {
		t.Errorf("got %v, want unsupported", err)
	}
}

func TestAnthropicFinishReasons(t *testing.T) {
	for reason, want := range map[string]prism.FinishReason{
		"stop_sequence":                 prism.FinishStop,
		"max_tokens":                    prism.FinishLength,
		"model_context_window_exceeded": prism.FinishLength,
		"refusal":                       prism.FinishRefusal,
		"something_new":                 prism.FinishUnknown,
	} {
		client := newApp(t)
		fakeHTTP(client).Respond("api.anthropic.com/*", httpclienttest.Text(`{"stop_reason":"`+reason+`","stop_details":{"why":"policy"},"content":[]}`))
		res, err := prism.Text().Using(prism.Anthropic, "claude").WithPrompt("x").AsText(client.Context())
		noError(t, err)
		equal(t, reason, res.FinishReason, want)
		if path(res.AdditionalContent, "stop_details", "why") != "policy" {
			t.Errorf("%s: stop details %v", reason, res.AdditionalContent)
		}
	}
}
