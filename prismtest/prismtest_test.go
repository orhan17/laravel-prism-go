package prismtest_test

import (
	"context"
	"fmt"
	"strings"
	"testing"

	laravel "go.laravel.com"
	"go.laravel.com/config"
	"go.laravel.com/laraveltest"
	"go.laravel.com/routing"
	"go.laravel.com/web"

	prism "github.com/orhan17/laravel-prism-go"
	"github.com/orhan17/laravel-prism-go/prismtest"
)

// failures records an assertion's failures instead of failing the test.
type failures struct {
	*testing.T
	errors []string
}

func (f *failures) Helper() {}

func (f *failures) Errorf(format string, args ...any) {
	f.errors = append(f.errors, fmt.Sprintf(format, args...))
}

func app(t *testing.T) *laraveltest.Client {
	t.Helper()
	req := prism.Text().Using(prism.Anthropic, "claude-sonnet-4-5")

	return laraveltest.New(t, laravel.Options{
		Packages: []laravel.Package{prism.New()},
		Routes: laravel.Routes{Web: func(route *routing.Router, _ *config.Config) {
			route.Get("/chat", func(r *web.Request) *web.Response {
				res, err := req.WithPrompt(r.URL.Query().Get("q")).AsText(r)
				if err != nil {
					return web.Fail(err)
				}
				return web.Text(res.Text)
			})
		}},
	}, laraveltest.Env(map[string]string{"ANTHROPIC_API_KEY": "sk-ant-test"}))
}

func TestTheFakeAnswersInOrderAndRecords(t *testing.T) {
	client := app(t)
	fake := prismtest.New(t, client,
		prismtest.Text("Hello!"),
		prismtest.Structured(`{"a":1}`, map[string]any{"a": 1.0}),
		prismtest.Embeddings([]float64{1, 2}),
	)

	res := client.Get("/chat?q=Say+hello")
	equal(t, "page", res.Body, "Hello!")

	ctx := client.Context()
	structured, err := prism.Structured().Using(prism.OpenAI, "gpt").WithSchema(prism.ObjectSchema("x", "", nil)).
		WithPrompt("Give JSON").AsStructured(ctx)
	noError(t, err)
	equal(t, "structured", structured.Structured["a"], any(1.0))
	var out struct{ A int }
	noError(t, structured.Decode(&out))
	equal(t, "decoded", out.A, 1)

	emb, err := prism.Embeddings().Using(prism.OpenAI, "e").FromInput("x").AsEmbeddings(ctx)
	noError(t, err)
	equal(t, "embedding", emb.Embeddings[0].Embedding[1], 2.0)

	empty, err := prism.Text().Using(prism.OpenAI, "gpt").AsText(ctx)
	noError(t, err)
	equal(t, "ran out", empty.Text, "")

	fake.AssertPrompt("Say hello").AssertCallCount(4).
		AssertProviderConfig(prism.ProviderConfig{URL: "https://api.openai.com/v1"}).
		AssertRequest(func(requests []prism.Request) {
			equal(t, "provider", requests[0].Provider, prism.Anthropic)
			equal(t, "model", requests[1].Model, "gpt")
		})
	equal(t, "embeddings requests", fake.EmbeddingsRequests()[0].Inputs[0], "x")
}

func TestTheFakeStreamsTheNextResponse(t *testing.T) {
	client := app(t)
	steps := &prism.TextResponse{
		Text:         "Done",
		FinishReason: prism.FinishStop,
		Steps: []prism.Step{
			{
				FinishReason: prism.FinishToolCalls,
				ToolCalls:    []prism.ToolCall{{ID: "c1", Name: "add", Arguments: `{}`}},
				ToolResults: []prism.ToolResult{{ToolCallID: "c1", ToolName: "add", Result: "2",
					Artifacts: []prism.Artifact{{ID: "a1", MimeType: "image/png"}}}},
			},
			{Text: "Done"},
		},
	}
	fake := prismtest.New(t, client, prismtest.Text("Hello world"), steps, prismtest.Embeddings()).WithFakeChunkSize(4)
	ctx := client.Context()

	var deltas []string
	for e, err := range prism.Text().Using(prism.OpenAI, "gpt").WithPrompt("Hi").AsStream(ctx) {
		noError(t, err)
		if d, ok := e.(prism.TextDeltaEvent); ok {
			deltas = append(deltas, d.Delta)
		}
	}
	equal(t, "chunks", strings.Join(deltas, "|"), "Hell|o wo|rld")

	var kinds []string
	for e, err := range prism.Text().Using(prism.OpenAI, "gpt").AsStream(ctx) {
		noError(t, err)
		kinds = append(kinds, string(e.Type()))
	}
	equal(t, "events", strings.Join(kinds, ","),
		"stream_start,step_start,tool_call,tool_result,artifact,step_finish,step_start,text_start,text_delta,text_complete,step_finish,stream_end")

	for _, err := range prism.Text().Using(prism.OpenAI, "gpt").AsStream(ctx) {
		if err == nil || !strings.Contains(err.Error(), "*prism.EmbeddingsResponse") {
			t.Errorf("got %v, want a mismatch", err)
		}
	}
	var last prism.StreamEvent
	for e, err := range prism.Text().Using(prism.OpenAI, "gpt").AsStream(ctx) {
		noError(t, err)
		last = e
	}
	equal(t, "empty finish", last.(prism.StreamEndEvent).FinishReason, prism.FinishStop)
	fake.AssertCallCount(4)
}

func TestTheFakeRefusesTheWrongResponseKind(t *testing.T) {
	client := app(t)
	prismtest.New(t, client, prismtest.Embeddings(), prismtest.Text("x"), prismtest.Text("y"))
	ctx := client.Context()

	if _, err := prism.Text().Using(prism.OpenAI, "gpt").AsText(ctx); err == nil {
		t.Error("text got embeddings")
	}
	if _, err := prism.Structured().Using(prism.OpenAI, "gpt").WithSchema(prism.ObjectSchema("x", "", nil)).AsStructured(ctx); err == nil {
		t.Error("structured got text")
	}
	if _, err := prism.Embeddings().Using(prism.OpenAI, "e").FromInput("x").AsEmbeddings(ctx); err == nil {
		t.Error("embeddings got text")
	}
}

func TestFailedAssertions(t *testing.T) {
	client := app(t)
	rec := &failures{T: t}
	fake := prismtest.New(rec, client)
	fake.AssertProviderConfig(prism.ProviderConfig{URL: "x"})

	_, err := prism.Text().Using(prism.OpenAI, "gpt", prism.ProviderConfig{APIKey: "sk-secret-123"}).WithPrompt("Hi").AsText(client.Context())
	noError(t, err)
	fake.AssertPrompt("Bye").AssertCallCount(3).AssertNothingSent().
		AssertProviderConfig(prism.ProviderConfig{APIKey: "sk-other", URL: "https://api.openai.com/v1", Organization: "org"})

	equal(t, "failures", len(rec.errors), 6)
	equal(t, "no request", rec.errors[0], "prismtest: no request was sent")
	equal(t, "prompt", rec.errors[1], `prismtest: no request had the prompt "Bye"`)
	equal(t, "count", rec.errors[2], "prismtest: expected 3 requests, got 1")
	equal(t, "nothing sent", rec.errors[3], "prismtest: expected 0 requests, got 1")
	equal(t, "key", strings.Contains(rec.errors[4], "APIKey"), true)
	equal(t, "organization", strings.Contains(rec.errors[5], "Organization"), true)
	for _, e := range rec.errors {
		if strings.Contains(e, "sk-secret-123") || strings.Contains(e, "sk-other") {
			t.Errorf("a key printed: %s", e)
		}
	}
}

func TestTheFakeNeedsKnownResponsesAndTheApplication(t *testing.T) {
	rec := &fatals{T: t}
	func() {
		defer func() { _ = recover() }()
		prismtest.New(rec, app(t), "nope")
	}()
	equal(t, "bad response", strings.Contains(rec.msg, "response 0 is a string"), true)

	rec = &fatals{T: t}
	func() {
		defer func() { _ = recover() }()
		prismtest.New(rec, contextOnly{})
	}()
	equal(t, "no app", strings.Contains(rec.msg, "didn't install"), true)

	client := app(t)
	prismtest.New(t, client, prismtest.Text("faked"))
	res, err := prism.Text().Using(prism.Anthropic, "c").AsText(client.Context())
	noError(t, err)
	equal(t, "faked", res.Text, "faked")
}

type contextOnly struct{}

func (contextOnly) Context() context.Context { return context.Background() }

// fatals records a Fatalf and stops the caller as Fatalf does.
type fatals struct {
	*testing.T
	msg string
}

func (f *fatals) Helper() {}

func (f *fatals) Fatalf(format string, args ...any) {
	f.msg = fmt.Sprintf(format, args...)
	panic("fatal")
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
