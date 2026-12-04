// Package prismtest fakes Prism in tests, as Prism::fake() does: requests
// get the responses you queue, in order, and the fake records them for
// assertions. No provider is called.
//
//	fake := prismtest.New(t, client, prismtest.Text("Hello!"))
//	client.Get("/chat").AssertOK().AssertSee("Hello!")
//	fake.AssertPrompt("Say hello")
package prismtest

import (
	"context"
	"fmt"
	"reflect"
	"slices"
	"sync"
	"testing"

	"go.laravel.com/date"

	prism "github.com/orhan17/laravel-prism-go"
)

// Fake answers an application's Prism requests in a test.
type Fake struct {
	t testing.TB

	mu         sync.Mutex
	responses  []any
	next       int
	requests   []prism.Request
	embeddings []prism.EmbeddingsRequest
	config     *prism.ProviderConfig
	chunkSize  int
	ids        int
}

// New installs a fake in the application that client tests and returns it.
// Each response is a *prism.TextResponse, *prism.StructuredResponse or
// *prism.EmbeddingsResponse, and requests get them in order. Once they run
// out, requests get empty responses. The fake is removed when the test
// ends.
func New(t testing.TB, client interface{ Context() context.Context }, responses ...any) *Fake {
	t.Helper()
	for i, r := range responses {
		switch r.(type) {
		case *prism.TextResponse, *prism.StructuredResponse, *prism.EmbeddingsResponse:
		default:
			t.Fatalf("prismtest: response %d is a %T; use *prism.TextResponse, *prism.StructuredResponse or *prism.EmbeddingsResponse", i, r)
		}
	}

	p, err := lookup(client.Context())
	if err != nil {
		t.Fatalf("prismtest: %v", err)
	}
	f := &Fake{t: t, responses: slices.Clone(responses), chunkSize: 5}
	p.SetFake(f)
	t.Cleanup(func() { p.SetFake(nil) })

	return f
}

func lookup(ctx context.Context) (p *prism.Prism, err error) {
	defer func() {
		if recover() != nil {
			err = prism.ErrNotInstalled
		}
	}()

	return prism.From(ctx), nil
}

// Text returns a text response with text, which finished normally.
func Text(text string) *prism.TextResponse {
	return &prism.TextResponse{Text: text, FinishReason: prism.FinishStop, Meta: prism.Meta{ID: "fake", Model: "fake"}}
}

// Structured returns a structured response with the model's text and its
// decoded value.
func Structured(text string, structured map[string]any) *prism.StructuredResponse {
	return &prism.StructuredResponse{Text: text, Structured: structured, FinishReason: prism.FinishStop, Meta: prism.Meta{ID: "fake", Model: "fake"}}
}

// Embeddings returns an embeddings response with one embedding per vector.
func Embeddings(vectors ...[]float64) *prism.EmbeddingsResponse {
	res := &prism.EmbeddingsResponse{Meta: prism.Meta{ID: "fake", Model: "fake"}}
	for _, v := range vectors {
		res.Embeddings = append(res.Embeddings, prism.Embedding{Embedding: v})
	}

	return res
}

// WithFakeChunkSize sets how many characters each streamed text delta has.
// It defaults to 5.
func (f *Fake) WithFakeChunkSize(n int) *Fake {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.chunkSize = max(n, 1)

	return f
}

// nextResponse takes the next queued response, or nil.
func (f *Fake) nextResponse() any {
	if f.next >= len(f.responses) {
		return nil
	}
	r := f.responses[f.next]
	f.next++

	return r
}

func mismatch(got any, want string) error {
	return fmt.Errorf("prismtest: the next fake response is a %T, but the request wants %s", got, want)
}

// Text answers a text request.
func (f *Fake) Text(_ context.Context, req prism.Request) (*prism.TextResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.requests = append(f.requests, req)
	switch r := f.nextResponse().(type) {
	case nil:
		return Text(""), nil
	case *prism.TextResponse:
		c := *r
		return &c, nil
	default:
		return nil, mismatch(r, "a *prism.TextResponse")
	}
}

// Structured answers a structured request.
func (f *Fake) Structured(_ context.Context, req prism.Request) (*prism.StructuredResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.requests = append(f.requests, req)
	switch r := f.nextResponse().(type) {
	case nil:
		return Structured("", map[string]any{}), nil
	case *prism.StructuredResponse:
		c := *r
		return &c, nil
	default:
		return nil, mismatch(r, "a *prism.StructuredResponse")
	}
}

// Embeddings answers an embeddings request.
func (f *Fake) Embeddings(_ context.Context, req prism.EmbeddingsRequest) (*prism.EmbeddingsResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.embeddings = append(f.embeddings, req)
	switch r := f.nextResponse().(type) {
	case nil:
		return Embeddings(), nil
	case *prism.EmbeddingsResponse:
		c := *r
		return &c, nil
	default:
		return nil, mismatch(r, "a *prism.EmbeddingsResponse")
	}
}

// ProviderConfig records the provider settings of a request.
func (f *Fake) ProviderConfig(cfg prism.ProviderConfig) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.config = &cfg
}

// Stream answers a streamed request with the events a provider would send
// for the next text response: each step's text in chunks, its tool calls
// and results, and the finish events.
func (f *Fake) Stream(ctx context.Context, req prism.Request) func(yield func(prism.StreamEvent, error) bool) {
	return func(yield func(prism.StreamEvent, error) bool) {
		f.mu.Lock()
		f.requests = append(f.requests, req)
		next := f.nextResponse()
		chunk := f.chunkSize
		f.mu.Unlock()

		var res *prism.TextResponse
		switch r := next.(type) {
		case nil:
			res = Text("")
		case *prism.TextResponse:
			res = r
		default:
			yield(nil, mismatch(r, "a *prism.TextResponse"))
			return
		}
		for _, e := range f.events(ctx, req, res, chunk) {
			if !yield(e, nil) {
				return
			}
		}
	}
}

func (f *Fake) base(ctx context.Context) prism.EventBase {
	f.mu.Lock()
	f.ids++
	id := fmt.Sprintf("fake-%d", f.ids)
	f.mu.Unlock()

	return prism.EventBase{ID: id, Timestamp: date.Now(ctx).Unix()}
}

func (f *Fake) events(ctx context.Context, req prism.Request, res *prism.TextResponse, chunk int) []prism.StreamEvent {
	events := []prism.StreamEvent{
		prism.StreamStartEvent{EventBase: f.base(ctx), Model: req.Model, Provider: "fake"},
	}
	steps := res.Steps
	if len(steps) == 0 {
		steps = []prism.Step{{Text: res.Text, FinishReason: res.FinishReason, Usage: res.Usage}}
	}
	for i, step := range steps {
		messageID := fmt.Sprintf("fake-message-%d", i+1)
		events = append(events, prism.StepStartEvent{EventBase: f.base(ctx)})
		if step.Text != "" {
			events = append(events, prism.TextStartEvent{EventBase: f.base(ctx), MessageID: messageID})
			runes := []rune(step.Text)
			for start := 0; start < len(runes); start += chunk {
				end := min(start+chunk, len(runes))
				events = append(events, prism.TextDeltaEvent{EventBase: f.base(ctx), Delta: string(runes[start:end]), MessageID: messageID})
			}
			events = append(events, prism.TextCompleteEvent{EventBase: f.base(ctx), MessageID: messageID})
		}
		for _, call := range step.ToolCalls {
			events = append(events, prism.ToolCallEvent{EventBase: f.base(ctx), ToolCall: call, MessageID: messageID})
		}
		for _, result := range step.ToolResults {
			events = append(events, prism.ToolResultEvent{EventBase: f.base(ctx), ToolResult: result, MessageID: messageID, Success: !result.Failed})
			for _, a := range result.Artifacts {
				events = append(events, prism.ArtifactEvent{EventBase: f.base(ctx), Artifact: a, ToolCallID: result.ToolCallID, ToolName: result.ToolName, MessageID: messageID})
			}
		}
		usage := step.Usage
		finish := step.FinishReason
		if finish == "" {
			finish = prism.FinishStop
		}
		events = append(events, prism.StepFinishEvent{EventBase: f.base(ctx), FinishReason: finish, Usage: &usage})
	}
	finish := res.FinishReason
	if finish == "" {
		finish = prism.FinishStop
	}

	return append(events, prism.StreamEndEvent{EventBase: f.base(ctx), FinishReason: finish, Usage: res.Usage})
}

// Requests returns the text, structured and streamed requests, in order.
func (f *Fake) Requests() []prism.Request {
	f.mu.Lock()
	defer f.mu.Unlock()

	return slices.Clone(f.requests)
}

// EmbeddingsRequests returns the embeddings requests, in order.
func (f *Fake) EmbeddingsRequests() []prism.EmbeddingsRequest {
	f.mu.Lock()
	defer f.mu.Unlock()

	return slices.Clone(f.embeddings)
}

// AssertPrompt fails the test unless a request had the prompt.
func (f *Fake) AssertPrompt(prompt string) *Fake {
	f.t.Helper()
	for _, r := range f.Requests() {
		if r.Prompt == prompt {
			return f
		}
	}
	f.t.Errorf("prismtest: no request had the prompt %q", prompt)

	return f
}

// AssertCallCount fails the test unless the application sent n requests of
// any kind.
func (f *Fake) AssertCallCount(n int) *Fake {
	f.t.Helper()
	if got := len(f.Requests()) + len(f.EmbeddingsRequests()); got != n {
		f.t.Errorf("prismtest: expected %d requests, got %d", n, got)
	}

	return f
}

// AssertRequest passes the recorded text, structured and streamed requests
// to check, which makes its own assertions.
func (f *Fake) AssertRequest(check func(requests []prism.Request)) *Fake {
	f.t.Helper()
	check(f.Requests())

	return f
}

// AssertProviderConfig fails the test unless the last request's provider
// settings have every non-empty field of want.
func (f *Fake) AssertProviderConfig(want prism.ProviderConfig) *Fake {
	f.t.Helper()
	f.mu.Lock()
	got := f.config
	f.mu.Unlock()
	if got == nil {
		f.t.Errorf("prismtest: no request was sent")
		return f
	}
	gv, wv := reflect.ValueOf(*got), reflect.ValueOf(want)
	for i := range wv.NumField() {
		field := wv.Field(i)
		if field.IsZero() {
			continue
		}
		if !reflect.DeepEqual(field.Interface(), gv.Field(i).Interface()) {
			f.t.Errorf("prismtest: the provider's %s is %v, want %v", wv.Type().Field(i).Name, gv.Field(i).Interface(), field.Interface())
		}
	}

	return f
}

// AssertNothingSent fails the test if the application sent any request.
func (f *Fake) AssertNothingSent() *Fake {
	f.t.Helper()

	return f.AssertCallCount(0)
}
