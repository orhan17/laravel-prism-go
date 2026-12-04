package prism

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"
)

// ToolChoice says whether the model must call a tool: [ToolChoiceAuto],
// [ToolChoiceAny], [ToolChoiceNone], or the name of the tool it must call.
// Empty leaves it to the provider.
type ToolChoice string

const (
	ToolChoiceAuto ToolChoice = "auto"
	ToolChoiceAny  ToolChoice = "any"
	ToolChoiceNone ToolChoice = "none"
)

// StructuredMode is how a structured request asks for JSON.
type StructuredMode string

const (
	// StructuredAuto uses the provider's schema support where Prism knows
	// it works, and JSON mode elsewhere.
	StructuredAuto StructuredMode = ""
	// StructuredNative sends the schema in the provider's own format,
	// which the provider enforces.
	StructuredNative StructuredMode = "structured"
	// StructuredJSON asks for any JSON and describes the schema in a
	// system prompt.
	StructuredJSON StructuredMode = "json"
)

// Retry is how a request retries failures it may repeat: connection errors,
// 408, 409, 429 and 5xx.
type Retry struct {
	Times int
	Waits []time.Duration
}

// Request is what a request asks for. [PendingRequest.Request] returns it,
// and fakes record it.
type Request struct {
	Provider Provider
	Model    string
	// ProviderConfig overrides the provider's settings for this request.
	ProviderConfig ProviderConfig
	SystemPrompts  []string
	// Prompt and PromptMedia are the last user message, after Messages.
	Prompt      string
	PromptMedia []Media
	Messages    []Message
	// MaxTokens is 0 for the provider's default.
	MaxTokens   int
	Temperature *float64
	TopP        *float64
	TopK        *int
	// MaxSteps is how many round trips the request may take. It is at
	// least 1, and a request with tools needs at least 2.
	MaxSteps   int
	Tools      []*Tool
	ToolChoice ToolChoice
	// ProviderOptions are merged into the body of the provider's request.
	ProviderOptions map[string]any
	Schema          *Schema
	StructuredMode  StructuredMode
	// Timeout replaces Config.RequestTimeout when set.
	Timeout time.Duration
	Retry   Retry
	// WithoutToolErrorHandling makes a failing tool fail the request.
	WithoutToolErrorHandling bool
}

// conversation is the messages the first step sends.
func (r Request) conversation() []Message {
	messages := make([]Message, 0, len(r.Messages)+1)
	for _, m := range r.Messages {
		if m != nil {
			messages = append(messages, m)
		}
	}
	if r.Prompt != "" || len(r.PromptMedia) > 0 {
		messages = append(messages, UserMessage{Content: r.Prompt, Media: r.PromptMedia})
	}

	return messages
}

// clone copies the request's lists, so changes to a copy don't reach the
// original.
func (r Request) clone() Request {
	r.SystemPrompts = slices.Clone(r.SystemPrompts)
	r.PromptMedia = slices.Clone(r.PromptMedia)
	r.Messages = slices.Clone(r.Messages)
	r.Tools = slices.Clone(r.Tools)
	r.ProviderOptions = maps.Clone(r.ProviderOptions)
	r.Retry.Waits = slices.Clone(r.Retry.Waits)
	r.ProviderConfig.Beta = slices.Clone(r.ProviderConfig.Beta)
	r.ProviderConfig.Headers = maps.Clone(r.ProviderConfig.Headers)

	return r
}

// PendingRequest builds a text or structured request. Each method returns a
// new PendingRequest, so one can be a template that many requests start
// from. The terminals, such as AsText, take the context that carries the
// application.
type PendingRequest struct {
	req Request
}

// Text starts a text request.
func Text() *PendingRequest { return &PendingRequest{req: Request{MaxSteps: 1}} }

// Structured starts a structured request. It is the same builder as Text:
// add a schema with WithSchema and finish with AsStructured.
func Structured() *PendingRequest { return Text() }

func (p *PendingRequest) with(change func(r *Request)) *PendingRequest {
	var req Request
	if p != nil {
		req = p.req.clone()
	} else {
		req = Request{MaxSteps: 1}
	}
	change(&req)

	return &PendingRequest{req: req}
}

// Request returns a copy of what the request asks for.
func (p *PendingRequest) Request() Request {
	if p == nil {
		return Request{MaxSteps: 1}
	}

	return p.req.clone()
}

// Using sets the provider and model, and optionally overrides the
// provider's settings, such as a tenant's own API key.
func (p *PendingRequest) Using(provider Provider, model string, config ...ProviderConfig) *PendingRequest {
	return p.with(func(r *Request) {
		r.Provider, r.Model = provider, model
		for _, c := range config {
			r.ProviderConfig = r.ProviderConfig.merge(c)
		}
	})
}

// UsingProviderConfig overrides the provider's settings with the non-empty
// fields of config.
func (p *PendingRequest) UsingProviderConfig(config ProviderConfig) *PendingRequest {
	return p.with(func(r *Request) { r.ProviderConfig = r.ProviderConfig.merge(config) })
}

// WithSystemPrompt adds a system prompt.
func (p *PendingRequest) WithSystemPrompt(prompt string) *PendingRequest {
	return p.with(func(r *Request) { r.SystemPrompts = append(r.SystemPrompts, prompt) })
}

// WithSystemPrompts replaces the system prompts.
func (p *PendingRequest) WithSystemPrompts(prompts ...string) *PendingRequest {
	return p.with(func(r *Request) { r.SystemPrompts = slices.Clone(prompts) })
}

// WithPrompt sets the user's prompt, with optional media such as images.
func (p *PendingRequest) WithPrompt(prompt string, media ...Media) *PendingRequest {
	return p.with(func(r *Request) { r.Prompt, r.PromptMedia = prompt, slices.Clone(media) })
}

// WithMessages replaces the conversation, such as an earlier response's
// Messages. A prompt set with WithPrompt comes after it.
func (p *PendingRequest) WithMessages(messages ...Message) *PendingRequest {
	return p.with(func(r *Request) { r.Messages = slices.Clone(messages) })
}

// WithMaxTokens limits how many tokens the model writes.
func (p *PendingRequest) WithMaxTokens(n int) *PendingRequest {
	return p.with(func(r *Request) { r.MaxTokens = n })
}

// UsingTemperature sets the sampling temperature. Set it or TopP, not both.
func (p *PendingRequest) UsingTemperature(t float64) *PendingRequest {
	return p.with(func(r *Request) { r.Temperature = &t })
}

// UsingTopP sets nucleus sampling.
func (p *PendingRequest) UsingTopP(topP float64) *PendingRequest {
	return p.with(func(r *Request) { r.TopP = &topP })
}

// UsingTopK sets top-K sampling, for providers that have it.
func (p *PendingRequest) UsingTopK(topK int) *PendingRequest {
	return p.with(func(r *Request) { r.TopK = &topK })
}

// WithMaxSteps sets how many round trips the request may take. Tools need
// at least 2: one to call them, one to answer. Less than 1 means 1.
func (p *PendingRequest) WithMaxSteps(n int) *PendingRequest {
	return p.with(func(r *Request) { r.MaxSteps = max(n, 1) })
}

// WithTools sets the tools the model may call.
func (p *PendingRequest) WithTools(tools ...*Tool) *PendingRequest {
	return p.with(func(r *Request) {
		r.Tools = r.Tools[:0]
		for _, t := range tools {
			if t != nil {
				r.Tools = append(r.Tools, t)
			}
		}
	})
}

// WithToolChoice says whether, or which, tool the model must call.
func (p *PendingRequest) WithToolChoice(choice ToolChoice) *PendingRequest {
	return p.with(func(r *Request) { r.ToolChoice = choice })
}

// WithoutToolErrorHandling makes a failing tool fail the request, rather
// than send the error to the model.
func (p *PendingRequest) WithoutToolErrorHandling() *PendingRequest {
	return p.with(func(r *Request) { r.WithoutToolErrorHandling = true })
}

// WithProviderOptions adds fields to the body of the provider's request,
// such as {"reasoning": {"effort": "low"}} for OpenAI or {"thinking": ...}
// for Anthropic. A structured request to OpenAI also reads
// {"schema": {"strict": false}}.
func (p *PendingRequest) WithProviderOptions(options map[string]any) *PendingRequest {
	return p.with(func(r *Request) {
		if r.ProviderOptions == nil {
			r.ProviderOptions = map[string]any{}
		}
		maps.Copy(r.ProviderOptions, options)
	})
}

// WithSchema sets the shape of structured output. OpenAI needs an object
// at the root.
func (p *PendingRequest) WithSchema(schema *Schema) *PendingRequest {
	return p.with(func(r *Request) { r.Schema = schema })
}

// UsingStructuredMode sets how a structured request asks for JSON.
func (p *PendingRequest) UsingStructuredMode(mode StructuredMode) *PendingRequest {
	return p.with(func(r *Request) { r.StructuredMode = mode })
}

// WithClientTimeout replaces Config.RequestTimeout for this request.
func (p *PendingRequest) WithClientTimeout(timeout time.Duration) *PendingRequest {
	return p.with(func(r *Request) { r.Timeout = timeout })
}

// WithClientRetry retries a failure that may succeed when repeated, up to
// times attempts in all, waiting waits between them as httpclient.Retry
// does.
func (p *PendingRequest) WithClientRetry(times int, waits ...time.Duration) *PendingRequest {
	return p.with(func(r *Request) { r.Retry = Retry{Times: times, Waits: slices.Clone(waits)} })
}

// WhenProvider applies change when the request uses provider, such as to
// add options only one provider understands.
func (p *PendingRequest) WhenProvider(provider Provider, change func(p *PendingRequest) *PendingRequest) *PendingRequest {
	c := p.with(func(*Request) {})
	if c.req.Provider != provider || change == nil {
		return c
	}
	if changed := change(c); changed != nil {
		return changed
	}

	return c
}

// AsText sends the request and returns the model's answer, running tools
// for up to MaxSteps round trips.
func (p *PendingRequest) AsText(ctx context.Context) (*TextResponse, error) {
	req := p.Request()
	prism, cfg, err := resolve(ctx, req.Provider, req.ProviderConfig)
	if err != nil {
		return nil, err
	}
	if fake := prism.currentFake(); fake != nil {
		fake.ProviderConfig(cfg)
		return fake.Text(ctx, req)
	}
	d, err := newDriver(prism, req, cfg)
	if err != nil {
		return nil, err
	}
	steps, err := generate(ctx, d, req, false)
	if err != nil {
		return nil, err
	}

	return BuildResponse(steps...), nil
}

// AsStructured sends the request and returns the model's JSON, decoded. On
// a refusal or a response cut short, Structured is empty and the error is
// nil: check FinishReason.
func (p *PendingRequest) AsStructured(ctx context.Context) (*StructuredResponse, error) {
	req := p.Request()
	if req.Schema == nil {
		return nil, ErrNoSchema
	}
	prism, cfg, err := resolve(ctx, req.Provider, req.ProviderConfig)
	if err != nil {
		return nil, err
	}
	if fake := prism.currentFake(); fake != nil {
		fake.ProviderConfig(cfg)
		return fake.Structured(ctx, req)
	}
	d, err := newDriver(prism, req, cfg)
	if err != nil {
		return nil, err
	}
	steps, err := generate(ctx, d, req, true)
	if err != nil {
		return nil, err
	}
	text := BuildResponse(steps...)
	res := &StructuredResponse{
		Steps:             text.Steps,
		Text:              text.Text,
		FinishReason:      text.FinishReason,
		ToolCalls:         text.ToolCalls,
		ToolResults:       text.ToolResults,
		Usage:             text.Usage,
		Meta:              text.Meta,
		Messages:          text.Messages,
		AdditionalContent: text.AdditionalContent,
	}
	if n := len(steps); n > 0 {
		res.Structured = steps[n-1].Structured
	}

	return res, nil
}

// Generate sends a structured request and decodes the answer into a T. When
// the request has no schema, the schema is [SchemaFor] T.
func Generate[T any](ctx context.Context, p *PendingRequest) (T, *StructuredResponse, error) {
	var out T
	if p.Request().Schema == nil {
		schema, err := SchemaFor[T]()
		if err != nil {
			return out, nil, err
		}
		p = p.WithSchema(schema)
	}
	res, err := p.AsStructured(ctx)
	if err != nil {
		return out, res, err
	}
	if res.Structured == nil && strings.TrimSpace(res.Text) == "" {
		return out, res, &StructuredDecodingError{Err: fmt.Errorf("the model returned no output (finish reason %q)", res.FinishReason)}
	}
	err = res.Decode(&out)

	return out, res, err
}

// turn is one round trip for a driver.
type turn struct {
	req        Request
	system     []string
	messages   []Message
	structured bool
	// jsonMode describes the schema in a system prompt rather than
	// sending it natively.
	jsonMode bool
}

// stepResult is a driver's answer to a turn.
type stepResult struct {
	text       string
	toolCalls  []ToolCall
	finish     FinishReason
	usage      Usage
	meta       Meta
	additional map[string]any
	raw        json.RawMessage
}

// generate runs the multi-step loop for AsText and AsStructured.
func generate(ctx context.Context, d driver, req Request, structured bool) ([]Step, error) {
	t := newTurn(d, req, structured)
	var steps []Step
	for range max(req.MaxSteps, 1) {
		res, err := d.generate(ctx, t)
		if err != nil {
			return nil, err
		}
		step, err := finishStep(t, res)
		if err != nil {
			return nil, err
		}

		next, err := advance(ctx, t, &step)
		steps = append(steps, step)
		if err != nil || !next {
			return steps, err
		}
	}

	return steps, nil
}

func newTurn(d driver, req Request, structured bool) *turn {
	t := &turn{req: req, system: slices.Clone(req.SystemPrompts), messages: req.conversation(), structured: structured}
	if structured {
		mode := req.StructuredMode
		if mode == StructuredAuto {
			mode = d.structuredMode(req.Model)
		}
		t.jsonMode = mode == StructuredJSON
		if t.jsonMode {
			schema, _ := json.Marshal(req.Schema)
			t.system = append(t.system, "Respond with JSON that matches the following schema:\n"+string(schema))
		}
	}

	return t
}

// finishStep turns a driver's result into a step.
func finishStep(t *turn, res *stepResult) (Step, error) {
	step := Step{
		Text:              res.text,
		FinishReason:      res.finish,
		ToolCalls:         res.toolCalls,
		Usage:             res.usage,
		Meta:              res.meta,
		Messages:          slices.Clone(t.messages),
		SystemPrompts:     slices.Clone(t.system),
		AdditionalContent: res.additional,
		Raw:               res.raw,
	}
	if step.FinishReason == "" {
		step.FinishReason = FinishUnknown
	}
	if t.structured && step.FinishReason != FinishToolCalls && strings.TrimSpace(step.Text) != "" &&
		step.FinishReason != FinishRefusal && step.FinishReason != FinishLength {
		var structured map[string]any
		if err := json.Unmarshal([]byte(stripFence(step.Text)), &structured); err != nil {
			return step, &StructuredDecodingError{Text: step.Text, Err: err}
		}
		step.Structured = structured
	}

	return step, nil
}

// advance adds the step to the conversation and runs its tools. It reports
// whether the loop takes another step.
func advance(ctx context.Context, t *turn, step *Step) (bool, error) {
	t.messages = append(t.messages, assistantFor(*step))
	switch {
	case step.FinishReason == FinishToolCalls && len(step.ToolCalls) > 0:
		results, err := runTools(ctx, t.req.Tools, step.ToolCalls, !t.req.WithoutToolErrorHandling)
		step.ToolResults = results
		if err != nil {
			return false, err
		}
		t.messages = append(t.messages, ToolResultMessage{ToolResults: results})

		return true, nil
	case step.FinishReason == FinishPause:
		return true, nil
	}

	return false, nil
}

var errStopped = errors.New("prism: the stream's consumer stopped")
