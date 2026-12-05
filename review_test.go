package prism_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"testing"

	laravel "go.laravel.com"
	"go.laravel.com/broadcast"
	"go.laravel.com/broadcasttest"
	"go.laravel.com/config"
	"go.laravel.com/httpclienttest"
	"go.laravel.com/routing"
	"go.laravel.com/web"

	prism "github.com/orhan17/laravel-prism-go"
)

type optionalOut struct {
	Title string            `json:"title"`
	Note  string            `json:"note,omitempty"`
	Tags  map[string]string `json:"tags"`
}

func TestStrictSchemasAreTheCallersChoice(t *testing.T) {
	client := newApp(t)
	openAI := fakeHTTP(client).Respond("api.openai.com/*", httpclienttest.Text(`{"id":"r","status":"completed","output":[
		{"type":"message","content":[{"type":"output_text","text":"{\"title\":\"x\",\"tags\":{}}"}]}]}`))
	groq := openAI.Respond("api.groq.com/*", httpclienttest.Text(`{"choices":[{"message":{"content":"{\"title\":\"x\",\"tags\":{}}"},"finish_reason":"stop"}]}`))

	_, _, err := prism.Generate[optionalOut](client.Context(), prism.Structured().Using(prism.OpenAI, "gpt-4o").WithPrompt("Go"))
	noError(t, err)
	if format, _ := path(sent(t, openAI, 0), "text", "format").(map[string]any); format == nil || format["strict"] != nil {
		t.Errorf("OpenAI got strict %v unasked: %v", format["strict"], format)
	}
	_, err = prism.Structured().Using(prism.OpenAI, "gpt-4o").WithSchema(mustSchema[optionalOut](t)).
		WithProviderOptions(map[string]any{"schema": map[string]any{"strict": true}}).AsStructured(client.Context())
	noError(t, err)
	equal(t, "strict on request", path(sent(t, openAI, 1), "text", "format", "strict"), any(true))

	native := map[string]any{"schema": map[string]any{"strict": true}}
	_, err = prism.Structured().Using(prism.Groq, "m").WithSchema(mustSchema[optionalOut](t)).UsingStructuredMode(prism.StructuredNative).AsStructured(client.Context())
	noError(t, err)
	if format, _ := path(sent(t, groq, 2), "response_format", "json_schema").(map[string]any); format == nil || format["strict"] != nil {
		t.Errorf("Groq got strict %v unasked: %v", format["strict"], format)
	}
	_, err = prism.Structured().Using(prism.Groq, "m").WithSchema(mustSchema[optionalOut](t)).UsingStructuredMode(prism.StructuredNative).
		WithProviderOptions(native).AsStructured(client.Context())
	noError(t, err)
	body := sent(t, groq, 3)
	equal(t, "Groq strict on request", path(body, "response_format", "json_schema", "strict"), any(true))
	if _, ok := body["schema"]; ok {
		t.Error("the schema option leaked into Groq's body")
	}
}

func mustSchema[T any](t *testing.T) *prism.Schema {
	t.Helper()
	schema, err := prism.SchemaFor[T]()
	noError(t, err)

	return schema
}

func TestCallbacksRunWhenTheBrowserLeaves(t *testing.T) {
	var cancel context.CancelFunc
	var mu sync.Mutex
	var calls int
	var callbackErr error
	save := func(ctx context.Context, events []prism.StreamEvent) error {
		mu.Lock()
		defer mu.Unlock()
		calls++
		callbackErr = ctx.Err()

		return nil
	}
	leave := prism.NewTool("leave").Using(func(context.Context, prism.Arguments) (string, error) {
		cancel()
		return "gone", nil
	})
	req := prism.Text().Using(prism.Groq, "m").WithTools(leave).WithMaxSteps(2).WithPrompt("Hi")
	client := newAppWith(t, nil, func(o *laravel.Options) {
		o.Routes = laravel.Routes{API: func(route *routing.Router, _ *config.Config) {
			route.Get("/events", func(r *web.Request) *web.Response { return req.AsEventStreamResponse(r, save) })
			route.Get("/data", func(r *web.Request) *web.Response { return req.AsDataStreamResponse(r, save) })
		}}
	})
	toolStep := sse(`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"leave","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`, `[DONE]`)
	fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(toolStep, groqStream(), toolStep, groqStream()))

	for i, url := range []string{"/api/events", "/api/data"} {
		leaving := client.WithContext(func(ctx context.Context) context.Context {
			ctx, cancel = context.WithCancel(ctx)
			return ctx
		})
		leaving.Get(url)
		mu.Lock()
		if calls != i+1 || callbackErr != nil {
			t.Errorf("%s: the callback ran %d times with ctx error %v, want once with a live ctx", url, calls-i, callbackErr)
		}
		mu.Unlock()
	}
}

const secret = "internal: org org-SECRET-42 is over its quota"

func TestProviderMessagesInsideAStreamStayOnTheServer(t *testing.T) {
	failing := sse(`{"id":"c1","choices":[{"delta":{"content":"Hel"}}]}`, `{"error":{"message":"`+secret+`","type":"server_error"}}`)
	for _, url := range []string{"/api/events", "/api/data"} {
		rec := &recorder{}
		client := streamingApp(t, rec)
		fakeHTTP(client).Respond("api.groq.com/*", failing)

		res := client.Get(url)
		if strings.Contains(res.Body, "SECRET") {
			t.Errorf("%s: the provider's message reached the browser:\n%s", url, res.Body)
		}
		if !strings.Contains(res.Body, "The AI provider couldn't answer.") {
			t.Errorf("%s: no generic error in\n%s", url, res.Body)
		}
		if !strings.Contains(fmt.Sprint(rec.events), "SECRET") {
			t.Errorf("%s: the callbacks lost the provider's message", url)
		}
		client.AssertReported(prism.ErrProviderStream)
	}

	client := newApp(t)
	fakeHTTP(client).Respond("api.groq.com/*", failing)

	broadcasts := broadcasttest.New(client)
	err := prism.Text().Using(prism.Groq, "m").WithPrompt("Hi").AsBroadcast(client.Context(), []broadcast.Channel{broadcast.Public("lobby")})
	if err == nil || !strings.Contains(err.Error(), "SECRET") {
		t.Errorf("AsBroadcast = %v, want the provider's message in its error", err)
	}
	payload, _ := json.Marshal(broadcasts.Named("error"))
	if strings.Contains(string(payload), "SECRET") {
		t.Errorf("the provider's message was broadcast: %s", payload)
	}
}

func TestACutOffStreamIsAnError(t *testing.T) {
	cases := []struct {
		provider prism.Provider
		host     string
		body     httpclienttest.Response
	}{
		{prism.OpenAI, "api.openai.com/*", namedSSE("response.output_text.delta", `{"type":"response.output_text.delta","delta":"The answer is"}`)},
		{prism.Anthropic, "api.anthropic.com/*", namedSSE(
			"message_start", `{"type":"message_start","message":{"id":"m1","model":"c"}}`,
			"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
			"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"The answer is"}}`)},
		{prism.Gemini, "generativelanguage.googleapis.com/*", sse(`{"candidates":[{"content":{"parts":[{"text":"The answer is"}]}}]}`)},
		{prism.Groq, "api.groq.com/*", sse(`{"id":"c1","choices":[{"delta":{"content":"The answer is"}}]}`)},
		{prism.Ollama, "localhost:11434/*", httpclienttest.Text(`{"model":"m","message":{"content":"The answer is"},"done":false}` + "\n")},
	}
	for _, c := range cases {
		client := newApp(t)
		fakeHTTP(client).Respond(c.host, c.body)

		_, err := collect(t, client.Context(), prism.Text().Using(c.provider, "m").WithPrompt("Hi"))
		if !errors.Is(err, prism.ErrIncompleteStream) {
			t.Errorf("%s: got %v, want ErrIncompleteStream", c.provider, err)
		}
	}

	// The end marker alone ends a stream.
	client := newApp(t)
	fakeHTTP(client).Respond("api.anthropic.com/*", namedSSE(
		"message_start", `{"type":"message_start","message":{"id":"m1","model":"c"}}`,
		"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Done"}}`,
		"message_stop", `{"type":"message_stop"}`))
	events, err := collect(t, client.Context(), prism.Text().Using(prism.Anthropic, "c").WithPrompt("Hi"))
	noError(t, err)
	equal(t, "anthropic finish", last[prism.StreamEndEvent](t, events).FinishReason, prism.FinishStop)

	// A Gemini error object in the stream is an error event.
	client = newApp(t)
	fakeHTTP(client).Respond("generativelanguage.googleapis.com/*", sse(
		`{"candidates":[{"content":{"parts":[{"text":"The answer is"}]}}]}`,
		`{"error":{"code":500,"message":"`+secret+`","status":"INTERNAL"}}`))
	events, err = collect(t, client.Context(), prism.Text().Using(prism.Gemini, "m").WithPrompt("Hi"))
	noError(t, err)
	failure := last[prism.ErrorEvent](t, events)
	equal(t, "gemini error type", failure.ErrorType, "INTERNAL")
	equal(t, "gemini finish", last[prism.StreamEndEvent](t, events).FinishReason, prism.FinishError)
}

func TestImageURLsTheProviderCantReadAreRefused(t *testing.T) {
	client := newApp(t)
	gemini := fakeHTTP(client).Respond("generativelanguage.googleapis.com/*", httpclienttest.Text(`{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`))

	for _, provider := range []prism.Provider{prism.Ollama, prism.Gemini} {
		_, err := prism.Text().Using(provider, "m").WithPrompt("What is this?", prism.ImageURL("https://example.com/cat.png")).AsText(client.Context())
		if !errors.Is(err, prism.ErrUnsupported) {
			t.Errorf("%s: got %v, want ErrUnsupported", provider, err)
		}
	}
	_, err := prism.Text().Using(prism.Gemini, "m").WithPrompt("?", prism.ImageURL("https://generativelanguage.googleapis.com/v1beta/models/x")).AsText(client.Context())
	if !errors.Is(err, prism.ErrUnsupported) {
		t.Errorf("Gemini fetched a URL outside its Files API: %v", err)
	}

	for _, url := range []string{"https://www.youtube.com/watch?v=abc", "https://generativelanguage.googleapis.com/v1beta/files/abc-123"} {
		_, err = prism.Text().Using(prism.Gemini, "m").WithPrompt("What is this?", prism.ImageURL(url)).AsText(client.Context())
		noError(t, err)
	}
	equal(t, "file uri", path(sent(t, gemini, 1), "contents", 0, "parts", 1, "fileData", "fileUri"), any("https://generativelanguage.googleapis.com/v1beta/files/abc-123"))
}

func TestTheServerReportsFinishReasonsAndStreamErrors(t *testing.T) {
	client := serverApp(t)
	fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		httpclienttest.Text(`{"id":"c","model":"llama","choices":[{"message":{"content":"Hel"},"finish_reason":"length"}]}`),
		groqStream(),
		sse(`{"id":"c1","choices":[{"delta":{"content":"Hel"}}]}`, `{"error":{"message":"`+secret+`","type":"server_error"}}`),
	))

	res := client.PostJSON(chatPath, map[string]any{"model": "writer", "messages": []any{map[string]any{"role": "user", "content": "Hi"}}})
	var body map[string]any
	noError(t, json.Unmarshal([]byte(res.Body), &body))
	equal(t, "finish", path(body, "choices", 0, "finish_reason"), any("length"))

	res = client.PostJSON(chatPath, map[string]any{"model": "writer", "stream": true, "messages": []any{map[string]any{"role": "user", "content": "Hi"}}})
	if !strings.Contains(res.Body, `"finish_reason":"stop"`) {
		t.Errorf("no final chunk with the finish reason:\n%s", res.Body)
	}

	res = client.PostJSON(chatPath, map[string]any{"model": "writer", "stream": true, "messages": []any{map[string]any{"role": "user", "content": "Hi"}}})
	if !strings.Contains(res.Body, `"error"`) || strings.Contains(res.Body, "SECRET") {
		t.Errorf("want a generic error payload:\n%s", res.Body)
	}
	equal(t, "status", res.Status, http.StatusOK)
}

func TestStreamedMessagesKeepTheProvidersReplayState(t *testing.T) {
	client := newApp(t)
	fakeHTTP(client).Respond("api.anthropic.com/*", namedSSE(
		"message_start", `{"type":"message_start","message":{"id":"m1","model":"c"}}`,
		"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}`,
		"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}}`,
		"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig-1"}}`,
		"content_block_stop", `{"type":"content_block_stop","index":0}`,
		"content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`,
		"content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hi"}}`,
		"content_block_stop", `{"type":"content_block_stop","index":1}`,
		"message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}`,
		"message_stop", `{"type":"message_stop"}`,
	))

	events, err := collect(t, client.Context(), prism.Text().Using(prism.Anthropic, "c").WithPrompt("Hello there"))
	noError(t, err)
	messages := prism.StreamedMessages(events)
	equal(t, "messages", len(messages), 1)
	encoded, err := prism.MarshalMessages(messages)
	noError(t, err)
	if !strings.Contains(string(encoded), "sig-1") {
		t.Errorf("the signed thinking block is gone: %s", encoded)
	}
}

type searchArgs struct {
	Query string `json:"query"`
	Limit *int   `json:"limit,omitempty"`
}

func TestATypedToolNeedsItsRequiredArguments(t *testing.T) {
	ran := 0
	search, err := prism.ToolFor("search", "Search", func(_ context.Context, args searchArgs) (string, error) {
		ran++
		return "ran", nil
	})
	noError(t, err)
	client := newApp(t)
	fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		httpclienttest.Text(`{"choices":[{"message":{"tool_calls":[{"id":"c1","type":"function","function":{"name":"search","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`),
		httpclienttest.Text(`{"choices":[{"message":{"content":"Done."},"finish_reason":"stop"}]}`),
	))

	res, err := prism.Text().Using(prism.Groq, "m").WithTools(search).WithMaxSteps(2).WithPrompt("?").AsText(client.Context())
	noError(t, err)
	equal(t, "handler runs", ran, 0)
	result := res.ToolResults[0]
	if !result.Failed || !strings.Contains(result.Result, "query") {
		t.Errorf("tool result = %+v, want a failure naming query", result)
	}
}

func TestArgumentsKeepLargeIntegers(t *testing.T) {
	args := prism.ToolCall{Arguments: `{"id": 9007199254740993, "ratio": 0.5}`}.Args()
	equal(t, "Int", args.Int("id"), 9007199254740993)
	equal(t, "Float", args.Float("ratio"), 0.5)
	var decoded struct {
		ID int64 `json:"id"`
	}
	noError(t, args.Decode(&decoded))
	equal(t, "Decode", decoded.ID, int64(9007199254740993))
	equal(t, "built by hand", prism.Arguments{"n": 2.0}.Int("n"), 2)

	// An integer parameter takes a large integer, and refuses a fraction.
	var got []int
	lookup := prism.NewTool("lookup").WithParameter(prism.IntegerSchema("id", "The ID"), true).
		Using(func(_ context.Context, args prism.Arguments) (string, error) {
			got = append(got, args.Int("id"))
			return "found", nil
		})
	client := newApp(t)
	fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		callTools("lookup", `{"id":9007199254740993}`, "lookup", `{"id":1.5}`, "lookup", `{"id":2.0}`),
		answer("ok"),
	))
	res, err := prism.Text().Using(prism.Groq, "m").WithTools(lookup).WithMaxSteps(2).WithPrompt("?").AsText(client.Context())
	noError(t, err)
	equal(t, "handler args", fmt.Sprint(got), "[9007199254740993 2]")
	equal(t, "fraction refused", res.ToolResults[1].Failed, true)
}

func TestOpenAIToolCallDeltasUseTheCallID(t *testing.T) {
	client := newApp(t)
	fakeHTTP(client).Respond("api.openai.com/*", namedSSE(
		"response.output_item.added", `{"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"add"}}`,
		"response.function_call_arguments.delta", `{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{}"}`,
		"response.completed", `{"type":"response.completed","response":{"id":"r1","status":"completed","output":[
			{"type":"function_call","id":"fc_1","call_id":"call_1","name":"add","arguments":"{}"}]}}`,
	))

	events, _ := collect(t, client.Context(), prism.Text().Using(prism.OpenAI, "gpt-4o").WithPrompt("?"))
	delta := last[prism.ToolCallDeltaEvent](t, events)
	call := last[prism.ToolCallEvent](t, events)
	equal(t, "ids", delta.ToolID, call.ToolCall.ID)
}

func TestAnOverriddenURLDoesntGetTheConfiguredKey(t *testing.T) {
	client := newApp(t)
	fake := fakeHTTP(client).
		Respond("tenant.example/*", httpclienttest.Text(`{"id":"r","status":"completed","output":[]}`)).
		Respond("api.openai.com/*", httpclienttest.Text(`{"id":"r","status":"completed","output":[]}`))

	_, err := prism.Text().Using(prism.OpenAI, "m", prism.ProviderConfig{URL: "https://tenant.example/v1"}).WithPrompt("Hi").AsText(client.Context())
	if !errors.Is(err, prism.ErrMissingAPIKey) || len(fake.Sent()) != 0 {
		t.Fatalf("got %v after %d requests, want ErrMissingAPIKey before any request", err, len(fake.Sent()))
	}

	_, err = prism.Text().Using(prism.OpenAI, "m", prism.ProviderConfig{URL: "https://tenant.example/v1", APIKey: "tenant-key"}).WithPrompt("Hi").AsText(client.Context())
	noError(t, err)
	header := fake.Sent()[0].Header
	equal(t, "tenant key", header.Get("Authorization"), "Bearer tenant-key")
	equal(t, "tenant organization", header.Get("OpenAI-Organization"), "")

	// The configured URL, or no URL, keeps the configured settings.
	for _, override := range []prism.ProviderConfig{{APIKey: "other-key"}, {URL: "https://api.openai.com/v1/", APIKey: "other-key"}} {
		_, err = prism.Text().Using(prism.OpenAI, "m", override).WithPrompt("Hi").AsText(client.Context())
		noError(t, err)
		sent := fake.Sent()
		equal(t, "kept organization", sent[len(sent)-1].Header.Get("OpenAI-Organization"), "org-acme")
	}
}
