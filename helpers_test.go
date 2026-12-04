package prism_test

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	laravel "go.laravel.com"
	"go.laravel.com/httpclienttest"
	"go.laravel.com/laraveltest"

	prism "github.com/orhan17/laravel-prism-go"
)

// The keys of the test application. Tests check that they never show up in
// errors.
const (
	openAIKey    = "sk-test-openai-0123456789"
	anthropicKey = "sk-ant-test-0123456789"
	geminiKey    = "AIza-test-gemini-0123456789"
	groqKey      = "gsk_test_groq_0123456789"
)

var testEnv = map[string]string{
	"OPENAI_API_KEY":      openAIKey,
	"OPENAI_ORGANIZATION": "org-acme",
	"ANTHROPIC_API_KEY":   anthropicKey,
	"ANTHROPIC_BETA":      "beta-one,beta-two",
	"GEMINI_API_KEY":      geminiKey,
	"GROQ_API_KEY":        groqKey,
	"MISTRAL_API_KEY":     "mistral-key",
	"DEEPSEEK_API_KEY":    "deepseek-key",
	"VOYAGEAI_API_KEY":    "voyage-key",
	"OPENROUTER_API_KEY":  "openrouter-key",
	"XAI_API_KEY":         "xai-key",
}

// newApp builds an application with the package installed and every
// provider's key set.
func newApp(t testing.TB, configure ...func(cfg *prism.Config)) *laraveltest.Client {
	t.Helper()

	return newAppWith(t, nil, nil, configure...)
}

func newAppWith(t testing.TB, env map[string]string, change func(o *laravel.Options), configure ...func(cfg *prism.Config)) *laraveltest.Client {
	t.Helper()
	vars := map[string]string{}
	for k, v := range testEnv {
		vars[k] = v
	}
	for k, v := range env {
		vars[k] = v
	}
	options := laravel.Options{Packages: []laravel.Package{prism.New(configure...)}}
	if change != nil {
		change(&options)
	}

	return laraveltest.New(t, options, laraveltest.Env(vars))
}

// fakeHTTP fakes the providers and refuses any request the test didn't
// expect.
func fakeHTTP(client *laraveltest.Client) *httpclienttest.Fake {
	return httpclienttest.New(client).PreventStrayRequests()
}

// sse builds a server-sent events body from data lines.
func sse(data ...string) httpclienttest.Response {
	var b strings.Builder
	for _, d := range data {
		fmt.Fprintf(&b, "data: %s\n\n", oneLine(d))
	}

	return httpclienttest.Text(b.String()).WithHeader("Content-Type", "text/event-stream")
}

// namedSSE builds a body of named events, as Anthropic and OpenAI send.
func namedSSE(pairs ...string) httpclienttest.Response {
	var b strings.Builder
	for i := 0; i+1 < len(pairs); i += 2 {
		fmt.Fprintf(&b, "event: %s\ndata: %s\n\n", pairs[i], oneLine(pairs[i+1]))
	}

	return httpclienttest.Text(b.String()).WithHeader("Content-Type", "text/event-stream")
}

// oneLine keeps a JSON payload on a single data line.
func oneLine(s string) string {
	return strings.Join(strings.Fields(strings.ReplaceAll(s, "\n", " ")), " ")
}

// jsonBody returns a recorded request's JSON body.
func jsonBody(t testing.TB, req *httpclienttest.Request) map[string]any {
	t.Helper()
	var body map[string]any
	if err := json.Unmarshal(req.Body, &body); err != nil {
		t.Fatalf("the request body isn't JSON: %v\n%s", err, req.Body)
	}

	return body
}

// sent returns the body of the nth recorded request.
func sent(t testing.TB, fake *httpclienttest.Fake, n int) map[string]any {
	t.Helper()
	reqs := fake.Sent()
	if len(reqs) <= n {
		t.Fatalf("expected at least %d requests, got %d", n+1, len(reqs))
	}

	return jsonBody(t, reqs[n])
}

// path digs into a decoded JSON value, such as path(body, "input", 0, "role").
func path(v any, keys ...any) any {
	for _, k := range keys {
		switch key := k.(type) {
		case string:
			m, ok := v.(map[string]any)
			if !ok {
				return nil
			}
			v = m[key]
		case int:
			list, ok := v.([]any)
			if !ok || key >= len(list) {
				return nil
			}
			v = list[key]
		}
	}

	return v
}

func equal[T comparable](t testing.TB, what string, got, want T) {
	t.Helper()
	if got != want {
		t.Errorf("%s: got %v, want %v", what, got, want)
	}
}

func noError(t testing.TB, err error) {
	t.Helper()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
}

// collect ranges over a stream.
func collect(t testing.TB, ctx context.Context, p *prism.PendingRequest) ([]prism.StreamEvent, error) {
	t.Helper()
	var events []prism.StreamEvent
	for e, err := range p.AsStream(ctx) {
		if err != nil {
			return events, err
		}
		events = append(events, e)
	}

	return events, nil
}

// types lists the events' types.
func types(events []prism.StreamEvent) []string {
	out := make([]string, len(events))
	for i, e := range events {
		out[i] = string(e.Type())
	}

	return out
}

// text joins the streamed text deltas.
func text(events []prism.StreamEvent) string {
	var b strings.Builder
	for _, e := range events {
		if d, ok := e.(prism.TextDeltaEvent); ok {
			b.WriteString(d.Delta)
		}
	}

	return b.String()
}

func last[T any](t testing.TB, events []prism.StreamEvent) T {
	t.Helper()
	for i := len(events) - 1; i >= 0; i-- {
		if e, ok := events[i].(T); ok {
			return e
		}
	}
	var zero T
	t.Fatalf("no %T event", zero)

	return zero
}

func deref(n *int) int {
	if n == nil {
		return -1
	}

	return *n
}

// noKey fails the test when err's message contains any of the keys.
func noKey(t testing.TB, err error) {
	t.Helper()
	if err == nil {
		return
	}
	for _, key := range []string{openAIKey, anthropicKey, geminiKey, groqKey} {
		if strings.Contains(err.Error(), key) {
			t.Errorf("the error leaks a key: %v", err)
		}
	}
}
