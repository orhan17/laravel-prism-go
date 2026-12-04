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
	"go.laravel.com/laraveltest"
	"go.laravel.com/routing"
	"go.laravel.com/web"

	prism "github.com/orhan17/laravel-prism-go"
)

// groqStream is a streamed Chat Completions answer that thinks, then says
// "Hello".
func groqStream() httpclienttest.Response {
	return sse(
		`{"id":"c1","model":"m","choices":[{"delta":{"reasoning":"Hmm"}}]}`,
		`{"id":"c1","choices":[{"delta":{"content":"Hel"}}]}`,
		`{"id":"c1","choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}],"x_groq":{"usage":{"prompt_tokens":3,"completion_tokens":2}}}`,
		`[DONE]`,
	)
}

// recorder keeps what the stream callbacks received.
type recorder struct {
	mu     sync.Mutex
	events []prism.StreamEvent
	calls  int
}

func (rec *recorder) callback(_ context.Context, events []prism.StreamEvent) error {
	rec.mu.Lock()
	defer rec.mu.Unlock()
	rec.events = events
	rec.calls++

	return nil
}

var errCallback = errors.New("the callback failed")

func streamingApp(t *testing.T, rec *recorder) *laraveltest.Client {
	t.Helper()
	failing := func(context.Context, []prism.StreamEvent) error { return errCallback }
	panicking := func(context.Context, []prism.StreamEvent) error { panic("callback panic") }
	req := prism.Text().Using(prism.Groq, "m").WithPrompt("Hi")

	return newAppWith(t, nil, func(o *laravel.Options) {
		o.Routes = laravel.Routes{API: func(route *routing.Router, _ *config.Config) {
			route.Get("/events", func(r *web.Request) *web.Response {
				return req.AsEventStreamResponse(r, failing, nil, panicking, rec.callback)
			})
			route.Get("/data", func(r *web.Request) *web.Response {
				return req.AsDataStreamResponse(r, failing, rec.callback)
			})
		}}
	})
}

func TestEventStreamResponses(t *testing.T) {
	rec := &recorder{}
	client := streamingApp(t, rec)
	fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		groqStream(),
		httpclienttest.Text(`{"error":{"message":"Key `+groqKey+` is rate limited"}}`).WithStatus(429),
	))

	res := client.Get("/api/events")
	equal(t, "status", res.Status, http.StatusOK)
	equal(t, "type", strings.HasPrefix(res.Header.Get("Content-Type"), "text/event-stream"), true)
	for _, want := range []string{"event: stream_start\n", "event: thinking_delta\n", "event: text_delta\n", `"delta":"Hel"`, "event: stream_end\n"} {
		if !strings.Contains(res.Body, want) {
			t.Errorf("missing %q in\n%s", want, res.Body)
		}
	}
	equal(t, "every callback ran", rec.calls, 1)
	equal(t, "events", len(rec.events) > 5, true)
	messages := prism.StreamedMessages(rec.events)
	equal(t, "messages", len(messages), 1)
	assistant := messages[0].(prism.AssistantMessage)
	equal(t, "message", assistant.Content, "Hello")
	equal(t, "thinking", assistant.AdditionalContent["thinking"], any("Hmm"))
	client.AssertReported(errCallback)

	res = client.Get("/api/events")
	equal(t, "status", res.Status, http.StatusOK)
	if !strings.Contains(res.Body, "event: error\n") || !strings.Contains(res.Body, `"error_type":"rate_limited"`) {
		t.Errorf("no error event in\n%s", res.Body)
	}
	if strings.Contains(res.Body, groqKey) || strings.Contains(res.Body, "is rate limited") {
		t.Errorf("the provider's message reached the browser:\n%s", res.Body)
	}
	client.AssertReported(prism.ErrRateLimited)
	equal(t, "callbacks ran after the failure", rec.calls, 2)
	equal(t, "no text", text(rec.events), "")
}

func TestDataStreamResponses(t *testing.T) {
	rec := &recorder{}
	client := streamingApp(t, rec)
	fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		groqStream(),
		httpclienttest.Text(`overloaded`).WithStatus(529),
	))

	res := client.Get("/api/data")
	equal(t, "protocol", res.Header.Get("x-vercel-ai-ui-message-stream"), "v1")
	var parts []map[string]any
	for _, line := range strings.Split(res.Body, "\n") {
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		var part map[string]any
		if err := json.Unmarshal([]byte(data), &part); err != nil {
			t.Fatalf("bad part %q: %v", data, err)
		}
		parts = append(parts, part)
	}
	var kinds []string
	for _, p := range parts {
		kinds = append(kinds, p["type"].(string))
	}
	equal(t, "parts", strings.Join(kinds, ","),
		"start,start-step,reasoning-start,reasoning-delta,reasoning-end,text-start,text-delta,text-delta,text-end,finish-step,finish")
	equal(t, "done", strings.HasSuffix(res.Body, "data: [DONE]\n\n"), true)
	equal(t, "finish", path(parts[len(parts)-1], "messageMetadata", "finishReason"), any("stop"))
	equal(t, "callback", rec.calls, 1)
	client.AssertReported(errCallback)

	res = client.Get("/api/data")
	if !strings.Contains(res.Body, `{"errorText":"The AI provider is overloaded. Try again later.","type":"error"}`) {
		t.Errorf("no error part in\n%s", res.Body)
	}
	equal(t, "done after error", strings.HasSuffix(res.Body, "data: [DONE]\n\n"), true)
	client.AssertReported(prism.ErrOverloaded)
}

func TestBroadcastingAStream(t *testing.T) {
	client := newApp(t)
	broadcasts := broadcasttest.New(client)
	fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		groqStream(),
		httpclienttest.Text(`{}`).WithStatus(413),
	))
	rec := &recorder{}
	channels := []broadcast.Channel{broadcast.Private("chat.1"), broadcast.Public("lobby")}
	req := prism.Text().Using(prism.Groq, "m").WithPrompt("Hi")

	err := req.AsBroadcast(client.Context(), channels, func(context.Context, []prism.StreamEvent) error { return errCallback }, rec.callback)
	if !errors.Is(err, errCallback) {
		t.Errorf("got %v, want the callback's error", err)
	}
	equal(t, "deltas", len(broadcasts.Named("text_delta")), 4)
	equal(t, "end", len(broadcasts.Named("stream_end")), 2)
	equal(t, "callback", rec.calls, 1)

	err = req.AsBroadcast(client.Context(), channels)
	if !errors.Is(err, prism.ErrRequestTooLarge) {
		t.Errorf("got %v, want too large", err)
	}
	equal(t, "error events", len(broadcasts.Named("error")), 2)

	if err := req.AsBroadcast(client.Context(), nil); err == nil {
		t.Error("no channels didn't fail")
	}
}

func TestStreamedMessagesKeepsOnlyRunToolCalls(t *testing.T) {
	call := prism.ToolCall{ID: "c1", Name: "add", Arguments: `{}`}
	events := []prism.StreamEvent{
		prism.TextDeltaEvent{Delta: "Let me add."},
		prism.ToolCallEvent{ToolCall: call},
		prism.ToolResultEvent{ToolResult: prism.ToolResult{ToolCallID: "c1", Result: "2"}, Success: true},
		prism.StepFinishEvent{FinishReason: prism.FinishToolCalls},
		prism.TextDeltaEvent{Delta: "It's 2."},
		prism.ToolCallEvent{ToolCall: prism.ToolCall{ID: "c2", Name: "never"}},
		prism.StepFinishEvent{FinishReason: prism.FinishLength},
		prism.TextDeltaEvent{Delta: "Trailing"},
	}
	messages := prism.StreamedMessages(events)
	equal(t, "count", len(messages), 4)
	first := messages[0].(prism.AssistantMessage)
	equal(t, "first", first.Content, "Let me add.")
	equal(t, "call", first.ToolCalls[0].ID, "c1")
	equal(t, "result", messages[1].(prism.ToolResultMessage).ToolResults[0].Result, "2")
	second := messages[2].(prism.AssistantMessage)
	equal(t, "unrun call dropped", len(second.ToolCalls), 0)
	equal(t, "trailing", messages[3].(prism.AssistantMessage).Content, "Trailing")
	equal(t, "empty", len(prism.StreamedMessages(nil)), 0)
}

func TestStreamedToolsReachTheBrowser(t *testing.T) {
	add := prism.NewTool("add").WithNumberParameter("a", "").Using(func(_ context.Context, a prism.Arguments) (string, error) {
		if a.Int("a") < 0 {
			return "", errors.New("negative")
		}
		return "2", nil
	})
	req := prism.Text().Using(prism.Groq, "m").WithTools(add).WithMaxSteps(2).WithPrompt("Add")
	client := newAppWith(t, nil, func(o *laravel.Options) {
		o.Routes = laravel.Routes{API: func(route *routing.Router, _ *config.Config) {
			route.Get("/events", func(r *web.Request) *web.Response { return req.AsEventStreamResponse(r) })
			route.Get("/data", func(r *web.Request) *web.Response { return req.AsDataStreamResponse(r) })
		}}
	})
	toolStep := func(a int) httpclienttest.Response {
		return sse(fmt.Sprintf(`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"add","arguments":"{\"a\":%d}"}}]},"finish_reason":"tool_calls"}]}`, a), `[DONE]`)
	}
	fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		toolStep(1), sse(`{"choices":[{"delta":{"content":"2"},"finish_reason":"stop"}]}`, `[DONE]`),
		toolStep(-1), sse(`{"choices":[{"delta":{"content":"No."},"finish_reason":"stop"}]}`, `[DONE]`),
	))

	body := client.Get("/api/events").Body
	for _, want := range []string{
		"event: tool_call_delta\n",
		`"tool_id":"call_1"`, `"tool_name":"add"`, `"arguments":{"a":1}`,
		"event: tool_result\n", `"result":"2"`, `"success":true`, `"tool_call_id":"call_1"`, `"args":{"a":1}`,
	} {
		if !strings.Contains(body, want) {
			t.Errorf("missing %s in\n%s", want, body)
		}
	}

	body = client.Get("/api/data").Body
	for _, want := range []string{
		`{"input":{"a":-1},"toolCallId":"call_1","toolName":"add","type":"tool-input-available"}`,
		`{"errorText":"Tool execution error: negative. This error occurred during tool execution, not due to invalid parameters.","toolCallId":"call_1","type":"tool-output-error"}`,
	} {
		if !strings.Contains(body, want) {
			t.Errorf("missing %s in\n%s", want, body)
		}
	}
}
