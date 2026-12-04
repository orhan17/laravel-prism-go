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

const openAIText = `{
  "id": "resp_123",
  "object": "response",
  "status": "completed",
  "model": "gpt-4o-2024-08-06",
  "service_tier": "default",
  "output": [
    {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Thinking about knights."}]},
    {"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
     "content": [{"type": "output_text", "text": "Once upon a time.", "annotations": []}]}
  ],
  "usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 40},
            "output_tokens": 30, "output_tokens_details": {"reasoning_tokens": 12}, "total_tokens": 130}
}`

func TestOpenAIGeneratesText(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.openai.com/v1/responses", httpclienttest.Text(openAIText).
		WithHeader("x-ratelimit-limit-requests", "500").
		WithHeader("x-ratelimit-remaining-requests", "499").
		WithHeader("x-ratelimit-reset-requests", "120ms"))

	client.Freeze()
	res, err := prism.Text().
		Using(prism.OpenAI, "gpt-4o").
		WithSystemPrompt("You are a storyteller.").
		WithPrompt("Tell me a story.").
		WithMaxTokens(200).
		UsingTemperature(0.5).
		UsingTopP(0.9).
		AsText(client.Context())
	noError(t, err)

	equal(t, "text", res.Text, "Once upon a time.")
	equal(t, "finish", res.FinishReason, prism.FinishStop)
	equal(t, "prompt tokens", res.Usage.PromptTokens, 60)
	equal(t, "cache reads", deref(res.Usage.CacheReadInputTokens), 40)
	equal(t, "completion", res.Usage.CompletionTokens, 30)
	equal(t, "thoughts", deref(res.Usage.ThoughtTokens), 12)
	equal(t, "cache writes", deref(res.Usage.CacheWriteInputTokens), -1)
	equal(t, "id", res.Meta.ID, "resp_123")
	equal(t, "model", res.Meta.Model, "gpt-4o-2024-08-06")
	equal(t, "tier", res.Meta.ServiceTier, "default")
	equal(t, "thinking", res.AdditionalContent["thinking"], any("Thinking about knights."))
	if len(res.Meta.RateLimits) != 1 {
		t.Fatalf("rate limits: %+v", res.Meta.RateLimits)
	}
	rl := res.Meta.RateLimits[0]
	equal(t, "limit name", rl.Name, "requests")
	equal(t, "limit", deref(rl.Limit), 500)
	equal(t, "remaining", deref(rl.Remaining), 499)
	equal(t, "resets at", rl.ResetsAt.Sub(client.Now()), 120*time.Millisecond)
	equal(t, "steps", len(res.Steps), 1)
	equal(t, "messages", len(res.Messages), 2)

	req := http.Sent()[0]
	equal(t, "auth", req.Header.Get("Authorization"), "Bearer "+openAIKey)
	equal(t, "organization", req.Header.Get("OpenAI-Organization"), "org-acme")
	body := jsonBody(t, req)
	equal(t, "model", body["model"], any("gpt-4o"))
	equal(t, "max tokens", body["max_output_tokens"], any(200.0))
	equal(t, "temperature", body["temperature"], any(0.5))
	equal(t, "top p", body["top_p"], any(0.9))
	equal(t, "system role", path(body, "input", 0, "role"), any("system"))
	equal(t, "system", path(body, "input", 0, "content"), any("You are a storyteller."))
	equal(t, "user", path(body, "input", 1, "content", 0, "text"), any("Tell me a story."))
	if _, ok := body["tools"]; ok {
		t.Error("a request without tools sends tools")
	}
}

func TestOpenAIRunsToolsAcrossSteps(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.openai.com/*", httpclienttest.NewSequence(
		httpclienttest.Text(`{"id":"resp_1","status":"completed","model":"gpt-4o","output":[
			{"type":"reasoning","id":"rs_9","summary":[]},
			{"type":"function_call","id":"fc_1","call_id":"call_1","name":"weather","arguments":"{\"city\":\"Paris\"}","status":"completed"}],
			"usage":{"input_tokens":10,"output_tokens":5}}`),
		httpclienttest.Text(`{"id":"resp_2","status":"completed","model":"gpt-4o","output":[
			{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Sunny in Paris."}]}],
			"usage":{"input_tokens":20,"output_tokens":7}}`),
	))

	var asked string
	weather := prism.NewTool("weather").
		For("Get the weather").
		WithStringParameter("city", "The city").
		Using(func(ctx context.Context, args prism.Arguments) (string, error) {
			asked = args.String("city")
			return "Sunny, 22C", nil
		})

	res, err := prism.Text().Using(prism.OpenAI, "gpt-4o").
		WithPrompt("Weather in Paris?").
		WithTools(weather).
		WithToolChoice(prism.ToolChoiceAuto).
		WithMaxSteps(3).
		AsText(client.Context())
	noError(t, err)

	equal(t, "asked", asked, "Paris")
	equal(t, "text", res.Text, "Sunny in Paris.")
	equal(t, "steps", len(res.Steps), 2)
	equal(t, "first finish", res.Steps[0].FinishReason, prism.FinishToolCalls)
	equal(t, "tool calls", len(res.ToolCalls), 1)
	equal(t, "result", res.ToolResults[0].Result, "Sunny, 22C")
	equal(t, "usage", res.Usage.PromptTokens, 30)
	equal(t, "completion", res.Usage.CompletionTokens, 12)

	first := sent(t, http, 0)
	equal(t, "tool type", path(first, "tools", 0, "type"), any("function"))
	equal(t, "tool name", path(first, "tools", 0, "name"), any("weather"))
	equal(t, "tool param", path(first, "tools", 0, "parameters", "properties", "city", "type"), any("string"))
	equal(t, "tool required", path(first, "tools", 0, "parameters", "required", 0), any("city"))
	equal(t, "tool choice", first["tool_choice"], any("auto"))

	second := sent(t, http, 1)
	input, _ := second["input"].([]any)
	if len(input) != 4 {
		t.Fatalf("second input: %v", input)
	}
	equal(t, "replayed reasoning", path(input, 1, "id"), any("rs_9"))
	equal(t, "function call", path(input, 2, "type"), any("function_call"))
	equal(t, "call id", path(input, 2, "call_id"), any("call_1"))
	equal(t, "output", path(input, 3, "type"), any("function_call_output"))
	equal(t, "output text", path(input, 3, "output"), any("Sunny, 22C"))

	// The conversation continues from the response's messages.
	http2 := res.Messages
	equal(t, "messages", len(http2), 4)
}

type review struct {
	Title  string   `json:"title" description:"The movie's title"`
	Rating int      `json:"rating"`
	Tags   []string `json:"tags"`
	Note   *string  `json:"note"`
}

func TestOpenAIStructuredOutputIntoAStruct(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.openai.com/*", httpclienttest.Text(`{"id":"resp_1","status":"completed","model":"gpt-4o",
		"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"{\"title\":\"Inception\",\"rating\":5,\"tags\":[\"dreams\"],\"note\":null}"}]}],
		"usage":{"input_tokens":1,"output_tokens":1}}`))

	got, res, err := prism.Generate[review](client.Context(), prism.Structured().
		Using(prism.OpenAI, "gpt-4o").
		WithPrompt("Review Inception"))
	noError(t, err)

	equal(t, "title", got.Title, "Inception")
	equal(t, "rating", got.Rating, 5)
	equal(t, "tags", len(got.Tags), 1)
	equal(t, "structured", res.Structured["title"], any("Inception"))

	body := sent(t, http, 0)
	equal(t, "format", path(body, "text", "format", "type"), any("json_schema"))
	equal(t, "name", path(body, "text", "format", "name"), any("review"))
	equal(t, "strict", path(body, "text", "format", "strict"), any(true))
	equal(t, "schema type", path(body, "text", "format", "schema", "type"), any("object"))
	equal(t, "description", path(body, "text", "format", "schema", "properties", "title", "description"), any("The movie's title"))
	equal(t, "nullable", path(body, "text", "format", "schema", "properties", "note", "type", 1), any("null"))
	equal(t, "additional", path(body, "text", "format", "schema", "additionalProperties"), any(false))
}

func TestOpenAIStrictCanBeTurnedOffAndLegacyModelsUseJSONMode(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.openai.com/*", httpclienttest.Text(`{"id":"r","status":"completed","output":[
		{"type":"message","content":[{"type":"output_text","text":"{\"ok\":true}"}]}]}`))
	schema := prism.ObjectSchema("result", "", []*prism.Schema{prism.BooleanSchema("ok", "")}, "ok")

	_, err := prism.Structured().Using(prism.OpenAI, "gpt-4o").WithSchema(schema).
		WithProviderOptions(map[string]any{"schema": map[string]any{"strict": false}}).
		AsStructured(client.Context())
	noError(t, err)
	body := sent(t, http, 0)
	equal(t, "strict", path(body, "text", "format", "strict"), any(false))
	if _, ok := body["schema"]; ok {
		t.Error("the schema option leaked into the body")
	}

	res, err := prism.Structured().Using(prism.OpenAI, "gpt-4").WithSchema(schema).WithPrompt("Go").AsStructured(client.Context())
	noError(t, err)
	equal(t, "ok", res.Structured["ok"], any(true))
	body = sent(t, http, 1)
	equal(t, "json mode", path(body, "text", "format", "type"), any("json_object"))
	system, _ := path(body, "input", 0, "content").(string)
	if !strings.Contains(system, "Respond with JSON") || !strings.Contains(system, `"ok"`) {
		t.Errorf("the system prompt doesn't describe the schema: %q", system)
	}
}

func TestOpenAIStreams(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.openai.com/*", namedSSE(
		"response.created", `{"type":"response.created","response":{"id":"resp_1","model":"gpt-4o"}}`,
		"response.reasoning_summary_text.delta", `{"type":"response.reasoning_summary_text.delta","delta":"Hmm."}`,
		"response.output_text.delta", `{"type":"response.output_text.delta","item_id":"msg_1","delta":"Hel"}`,
		"response.output_text.delta", `{"type":"response.output_text.delta","item_id":"msg_1","delta":"lo!"}`,
		"response.completed", `{"type":"response.completed","response":{"id":"resp_1","model":"gpt-4o","status":"completed",
			"output":[{"type":"message","content":[{"type":"output_text","text":"Hello!"}]}],
			"usage":{"input_tokens":5,"output_tokens":2}}}`,
	))

	events, err := collect(t, client.Context(), prism.Text().Using(prism.OpenAI, "gpt-4o").WithPrompt("Hi"))
	noError(t, err)

	equal(t, "text", text(events), "Hello!")
	equal(t, "order", strings.Join(types(events), ","),
		"stream_start,step_start,thinking_start,thinking_delta,thinking_complete,text_start,text_delta,text_delta,text_complete,step_finish,stream_end")
	end := last[prism.StreamEndEvent](t, events)
	equal(t, "finish", end.FinishReason, prism.FinishStop)
	equal(t, "usage", end.Usage.PromptTokens, 5)
	equal(t, "stream flag", sent(t, http, 0)["stream"], any(true))
}

func TestOpenAIStreamsToolCallsAndRunsThem(t *testing.T) {
	client := newApp(t)
	fakeHTTP(client).Respond("api.openai.com/*", httpclienttest.NewSequence(
		namedSSE(
			"response.output_item.added", `{"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"add"}}`,
			"response.function_call_arguments.delta", `{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"a\":1,"}`,
			"response.function_call_arguments.delta", `{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"\"b\":2}"}`,
			"response.completed", `{"type":"response.completed","response":{"id":"r1","status":"completed","output":[
				{"type":"function_call","id":"fc_1","call_id":"call_1","name":"add","arguments":"{\"a\":1,\"b\":2}"}],"usage":{"input_tokens":3,"output_tokens":1}}}`,
		),
		namedSSE(
			"response.output_text.delta", `{"type":"response.output_text.delta","delta":"3"}`,
			"response.completed", `{"type":"response.completed","response":{"id":"r2","status":"completed","output":[],"usage":{"input_tokens":4,"output_tokens":1}}}`,
		),
	))
	add := prism.NewTool("add").WithNumberParameter("a", "").WithNumberParameter("b", "").
		Using(func(_ context.Context, args prism.Arguments) (string, error) {
			return "3", nil
		})

	events, err := collect(t, client.Context(), prism.Text().Using(prism.OpenAI, "gpt-4o").WithTools(add).WithMaxSteps(2).WithPrompt("1+2"))
	noError(t, err)

	equal(t, "order", strings.Join(types(events), ","),
		"stream_start,step_start,tool_call_delta,tool_call_delta,tool_call,tool_result,step_finish,step_start,text_start,text_delta,text_complete,step_finish,stream_end")
	call := last[prism.ToolCallEvent](t, events)
	equal(t, "args", call.ToolCall.Arguments, `{"a":1,"b":2}`)
	delta := last[prism.ToolCallDeltaEvent](t, events)
	equal(t, "delta name", delta.ToolName, "add")
	equal(t, "result", last[prism.ToolResultEvent](t, events).ToolResult.Result, "3")
	end := last[prism.StreamEndEvent](t, events)
	equal(t, "usage", end.Usage.PromptTokens, 7)
	equal(t, "first step", events[6].(prism.StepFinishEvent).FinishReason, prism.FinishToolCalls)
}

func TestOpenAIStreamErrors(t *testing.T) {
	client := newApp(t)
	fakeHTTP(client).Respond("api.openai.com/*", httpclienttest.NewSequence(
		namedSSE("error", `{"type":"error","code":"rate_limit_exceeded","message":"Slow down"}`),
		namedSSE(
			"response.output_text.delta", `{"type":"response.output_text.delta","delta":"Par"}`,
			"response.failed", `{"type":"response.failed","response":{"id":"r","status":"failed","error":{"code":"server_error","message":"Boom"}}}`,
		),
		httpclienttest.Text("data: {not json\n\n"),
	))

	_, err := collect(t, client.Context(), prism.Text().Using(prism.OpenAI, "gpt-4o").WithPrompt("Hi"))
	if !errors.Is(err, prism.ErrRateLimited) {
		t.Fatalf("got %v, want a rate limit", err)
	}

	events, err := collect(t, client.Context(), prism.Text().Using(prism.OpenAI, "gpt-4o").WithPrompt("Hi"))
	noError(t, err)
	failure := last[prism.ErrorEvent](t, events)
	equal(t, "error", failure.Message, "Boom")
	equal(t, "type", failure.ErrorType, "server_error")
	equal(t, "finish", last[prism.StreamEndEvent](t, events).FinishReason, prism.FinishError)
	equal(t, "text closed first", strings.Join(types(events)[2:6], ","), "text_start,text_delta,text_complete,error")

	_, err = collect(t, client.Context(), prism.Text().Using(prism.OpenAI, "gpt-4o").WithPrompt("Hi"))
	var decode *prism.StreamDecodeError
	if !errors.As(err, &decode) {
		t.Fatalf("got %v, want a decode error", err)
	}
}

func TestOpenAIFinishReasons(t *testing.T) {
	cases := map[string]prism.FinishReason{
		`{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[]}`: prism.FinishLength,
		`{"status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[]}`:    prism.FinishContentFilter,
		`{"status":"failed","output":[]}`: prism.FinishError,
		`{"status":"completed","output":[{"type":"message","content":[{"type":"refusal","refusal":"No."}]}]}`: prism.FinishRefusal,
		`{"status":"queued","output":[]}`: prism.FinishUnknown,
	}
	for body, want := range cases {
		client := newApp(t)
		fakeHTTP(client).Respond("api.openai.com/*", httpclienttest.Text(body))
		res, err := prism.Text().Using(prism.OpenAI, "gpt-4o").WithPrompt("x").AsText(client.Context())
		noError(t, err)
		equal(t, body, res.FinishReason, want)
		if want == prism.FinishRefusal {
			equal(t, "refusal", res.AdditionalContent["refusal"], any("No."))
		}
	}
}

func TestOpenAIEmbeddings(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.openai.com/v1/embeddings", httpclienttest.Text(`{"object":"list","model":"text-embedding-3-small",
		"data":[{"object":"embedding","index":1,"embedding":[0.3,0.4]},{"object":"embedding","index":0,"embedding":[0.1,0.2]}],
		"usage":{"prompt_tokens":8,"total_tokens":8}}`))

	res, err := prism.Embeddings().Using(prism.OpenAI, "text-embedding-3-small").
		FromInput("first").FromInputs("second").
		WithProviderOptions(map[string]any{"dimensions": 2}).
		AsEmbeddings(client.Context())
	noError(t, err)

	equal(t, "count", len(res.Embeddings), 2)
	equal(t, "ordered by index", res.Embeddings[0].Embedding[0], 0.1)
	equal(t, "second", res.Embeddings[1].Embedding[1], 0.4)
	equal(t, "tokens", res.Usage.Tokens, 8)
	body := sent(t, http, 0)
	equal(t, "inputs", path(body, "input", 1), any("second"))
	equal(t, "dimensions", body["dimensions"], any(2.0))
}

func TestOpenAISendsMedia(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.openai.com/*", httpclienttest.Text(`{"status":"completed","output":[]}`))

	_, err := prism.Text().Using(prism.OpenAI, "gpt-4o").
		WithPrompt("What is this?",
			prism.Image([]byte("\x89PNG\r\n\x1a\nrest"), ""),
			prism.ImageURL("https://example.com/cat.jpg"),
			prism.Document([]byte("%PDF-1.4"), "application/pdf"),
			prism.DocumentURL("https://example.com/report.pdf"),
		).AsText(client.Context())
	noError(t, err)

	content := path(sent(t, http, 0), "input", 0, "content")
	equal(t, "image", path(content, 1, "image_url"), any("data:image/png;base64,iVBORw0KGgpyZXN0"))
	equal(t, "image url", path(content, 2, "image_url"), any("https://example.com/cat.jpg"))
	equal(t, "file", path(content, 3, "type"), any("input_file"))
	equal(t, "filename", path(content, 3, "filename"), any("document.pdf"))
	equal(t, "file url", path(content, 4, "file_url"), any("https://example.com/report.pdf"))
}
