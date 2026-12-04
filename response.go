package prism

import (
	"encoding/json"
	"strings"
)

// FinishReason is why the model ended its turn.
type FinishReason string

const (
	// FinishStop is a normal end.
	FinishStop FinishReason = "stop"
	// FinishLength is output cut off by MaxTokens or the context window.
	FinishLength FinishReason = "length"
	// FinishContentFilter is output the provider filtered.
	FinishContentFilter FinishReason = "content-filter"
	// FinishToolCalls is a step that called tools, and the response's
	// reason when MaxSteps ran out before the model finished.
	FinishToolCalls FinishReason = "tool-calls"
	// FinishPause is a long turn the provider paused, which Prism resumes
	// while steps remain.
	FinishPause FinishReason = "pause"
	// FinishRefusal is a request the model declined.
	FinishRefusal FinishReason = "refusal"
	// FinishError is a failure the provider reported.
	FinishError FinishReason = "error"
	// FinishOther and FinishUnknown are anything else.
	FinishOther   FinishReason = "other"
	FinishUnknown FinishReason = "unknown"
)

// Usage counts the tokens of a request. The three input counts never
// overlap, so their sum is the whole input. ThoughtTokens are part of
// CompletionTokens. The optional counts are nil when the provider didn't
// report them.
type Usage struct {
	// PromptTokens are the input tokens neither read from nor written to a
	// cache.
	PromptTokens int `json:"prompt_tokens"`
	// CompletionTokens are every output token, reasoning included.
	CompletionTokens      int  `json:"completion_tokens"`
	CacheWriteInputTokens *int `json:"cache_write_input_tokens"`
	CacheReadInputTokens  *int `json:"cache_read_input_tokens"`
	ThoughtTokens         *int `json:"thought_tokens"`
}

// Add returns the sum of u and o.
func (u Usage) Add(o Usage) Usage {
	return Usage{
		PromptTokens:          u.PromptTokens + o.PromptTokens,
		CompletionTokens:      u.CompletionTokens + o.CompletionTokens,
		CacheWriteInputTokens: addOptional(u.CacheWriteInputTokens, o.CacheWriteInputTokens),
		CacheReadInputTokens:  addOptional(u.CacheReadInputTokens, o.CacheReadInputTokens),
		ThoughtTokens:         addOptional(u.ThoughtTokens, o.ThoughtTokens),
	}
}

func addOptional(a, b *int) *int {
	if a == nil && b == nil {
		return nil
	}
	sum := 0
	if a != nil {
		sum += *a
	}
	if b != nil {
		sum += *b
	}

	return &sum
}

// Meta describes the provider's response.
type Meta struct {
	// ID is the provider's ID of the response.
	ID string `json:"id"`
	// Model is the model that answered.
	Model string `json:"model"`
	// RateLimits are the limits the response's headers report.
	RateLimits  []RateLimit `json:"rate_limits"`
	ServiceTier string      `json:"service_tier,omitempty"`
}

// Step is one round trip to the provider. A request with tools has a step
// for each time the model called tools, and one for its answer.
type Step struct {
	Text         string       `json:"text"`
	FinishReason FinishReason `json:"finish_reason"`
	ToolCalls    []ToolCall   `json:"tool_calls"`
	ToolResults  []ToolResult `json:"tool_results"`
	Usage        Usage        `json:"usage"`
	Meta         Meta         `json:"meta"`
	// Messages are the conversation the step sent.
	Messages      []Message `json:"-"`
	SystemPrompts []string  `json:"system_prompts"`
	// Structured is the step's decoded output, in structured requests.
	Structured map[string]any `json:"structured,omitempty"`
	// AdditionalContent is provider-specific output, such as "thinking".
	AdditionalContent map[string]any `json:"additional_content,omitempty"`
	// Raw is the provider's response body, or nil for a stream.
	Raw json.RawMessage `json:"-"`
}

// TextResponse is the answer to a text request.
type TextResponse struct {
	// Steps are the round trips, in order.
	Steps []Step
	// Text is the last step's text.
	Text         string
	FinishReason FinishReason
	// ToolCalls and ToolResults are every step's, in order.
	ToolCalls   []ToolCall
	ToolResults []ToolResult
	// Usage adds up the steps.
	Usage Usage
	// Meta is the last step's.
	Meta Meta
	// Messages is the whole conversation, the answer included. Pass it to
	// WithMessages to continue the conversation.
	Messages          []Message
	AdditionalContent map[string]any
}

// StructuredResponse is the answer to a structured request.
type StructuredResponse struct {
	Steps []Step
	// Text is the JSON the model wrote.
	Text string
	// Structured is Text decoded.
	Structured        map[string]any
	FinishReason      FinishReason
	ToolCalls         []ToolCall
	ToolResults       []ToolResult
	Usage             Usage
	Meta              Meta
	Messages          []Message
	AdditionalContent map[string]any
}

// Decode decodes the structured output into v, such as a struct.
func (r *StructuredResponse) Decode(v any) error {
	text := strings.TrimSpace(r.Text)
	if text == "" {
		body, err := json.Marshal(r.Structured)
		if err != nil {
			return err
		}
		text = string(body)
	}
	if err := json.Unmarshal([]byte(stripFence(text)), v); err != nil {
		return &StructuredDecodingError{Text: r.Text, Err: err}
	}

	return nil
}

// BuildResponse returns the text response that steps make up, as the
// generation loop does. It is handy for fakes in tests.
func BuildResponse(steps ...Step) *TextResponse {
	res := &TextResponse{Steps: steps, FinishReason: FinishStop}
	for _, step := range steps {
		res.ToolCalls = append(res.ToolCalls, step.ToolCalls...)
		res.ToolResults = append(res.ToolResults, step.ToolResults...)
		res.Usage = res.Usage.Add(step.Usage)
	}
	if n := len(steps); n > 0 {
		last := steps[n-1]
		res.Text = last.Text
		res.FinishReason = last.FinishReason
		res.Meta = last.Meta
		res.AdditionalContent = last.AdditionalContent
		res.Messages = append(append([]Message{}, last.Messages...), assistantFor(last))
		if len(last.ToolResults) > 0 {
			res.Messages = append(res.Messages, ToolResultMessage{ToolResults: last.ToolResults})
		}
	}

	return res
}

// assistantFor is the assistant message a step adds to the conversation.
func assistantFor(step Step) AssistantMessage {
	return AssistantMessage{Content: step.Text, ToolCalls: step.ToolCalls, AdditionalContent: step.AdditionalContent}
}

// Embedding is one vector.
type Embedding struct {
	Embedding []float64 `json:"embedding"`
}

// EmbeddingsUsage counts the tokens of an embeddings request.
type EmbeddingsUsage struct {
	Tokens int `json:"tokens"`
}

// EmbeddingsResponse is the answer to an embeddings request, one embedding
// per input, in order.
type EmbeddingsResponse struct {
	Embeddings []Embedding
	Usage      EmbeddingsUsage
	Meta       Meta
}

// stripFence removes a markdown code fence around JSON, which models in JSON
// mode sometimes add.
func stripFence(text string) string {
	t := strings.TrimSpace(text)
	if !strings.HasPrefix(t, "```") {
		return t
	}
	t = strings.TrimPrefix(t, "```")
	if i := strings.IndexByte(t, '\n'); i >= 0 {
		t = t[i+1:]
	}

	return strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(t), "```"))
}
