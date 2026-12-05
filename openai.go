package prism

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"

	"go.laravel.com/httpclient"
)

// openAI talks to OpenAI's Responses API, as Prism does.
type openAI struct{ h *transport }

func (o *openAI) setup() *transport {
	h := o.h
	h.rateLimits = openAIRateLimits
	h.auth = func(c *httpclient.Client) *httpclient.Client {
		c = c.Token(string(h.cfg.APIKey))
		if h.cfg.Organization != "" {
			c = c.Header("OpenAI-Organization", h.cfg.Organization)
		}
		if h.cfg.Project != "" {
			c = c.Header("OpenAI-Project", h.cfg.Project)
		}
		return c
	}

	return h
}

// legacyJSONModels can't take a json_schema format.
var legacyJSONModels = regexp.MustCompile(`^(gpt-3\.5-turbo.*|gpt-4|gpt-4-.*|gpt-4o-2024-05-13)$`)

func (o *openAI) structuredMode(model string) StructuredMode {
	if legacyJSONModels.MatchString(model) {
		return StructuredJSON
	}

	return StructuredNative
}

// openAIOutput is the replayed state an assistant message keeps.
const openAIReasoningKey = "openai_reasoning"

func (o *openAI) body(t *turn) map[string]any {
	req := t.req
	input := make([]any, 0, len(t.messages)+len(t.system))
	for _, s := range t.system {
		input = append(input, map[string]any{"role": "system", "content": s})
	}
	for _, m := range t.messages {
		input = append(input, o.mapMessage(m)...)
	}

	body := map[string]any{"model": req.Model, "input": input}
	if req.MaxTokens > 0 {
		body["max_output_tokens"] = req.MaxTokens
	}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		body["top_p"] = *req.TopP
	}
	if len(req.Tools) > 0 {
		tools := make([]any, 0, len(req.Tools))
		for _, tool := range req.Tools {
			def := map[string]any{
				"type":        "function",
				"name":        tool.name,
				"description": tool.description,
				"parameters":  tool.Parameters(),
				"strict":      false,
			}
			for k, v := range tool.options {
				def[k] = v
			}
			tools = append(tools, def)
		}
		body["tools"] = tools
	}
	if choice := openAIToolChoice(req.ToolChoice, true); choice != nil {
		body["tool_choice"] = choice
	}
	mergeOptions(body, req.ProviderOptions, "schema")
	if t.structured {
		format := map[string]any{"type": "json_object"}
		if !t.jsonMode {
			format = map[string]any{
				"type":   "json_schema",
				"name":   schemaName(req.Schema),
				"schema": req.Schema.JSONSchema(),
			}
			if strict, ok := strictSchema(req.ProviderOptions); ok {
				format["strict"] = strict
			}
		}
		text, _ := body["text"].(map[string]any)
		if text == nil {
			text = map[string]any{}
		}
		text["format"] = format
		body["text"] = text
	}

	return body
}

var unsafeName = regexp.MustCompile(`[^a-zA-Z0-9_-]+`)

func schemaName(s *Schema) string {
	name := unsafeName.ReplaceAllString(s.Name, "_")
	if name == "" {
		return "output"
	}

	return name
}

// openAIToolChoice maps a tool choice. responses says whether the
// Responses API's shape is wanted, rather than chat completions'.
func openAIToolChoice(choice ToolChoice, responses bool) any {
	switch choice {
	case "":
		return nil
	case ToolChoiceAuto:
		return "auto"
	case ToolChoiceAny:
		return "required"
	case ToolChoiceNone:
		return "none"
	}
	if responses {
		return map[string]any{"type": "function", "name": string(choice)}
	}

	return map[string]any{"type": "function", "function": map[string]any{"name": string(choice)}}
}

func (o *openAI) mapMessage(m Message) []any {
	switch m := m.(type) {
	case SystemMessage:
		return []any{map[string]any{"role": "system", "content": m.Content}}
	case UserMessage:
		content := []any{}
		if m.Content != "" {
			content = append(content, map[string]any{"type": "input_text", "text": m.Content})
		}
		for _, media := range m.Media {
			switch media.Kind {
			case ImageMedia:
				content = append(content, map[string]any{"type": "input_image", "image_url": media.dataURL()})
			default:
				part := map[string]any{"type": "input_file"}
				if media.URL != "" {
					part["file_url"] = media.URL
				} else {
					part["filename"] = mediaFilename(media)
					part["file_data"] = media.dataURL()
				}
				content = append(content, part)
			}
		}
		return []any{map[string]any{"role": "user", "content": content}}
	case AssistantMessage:
		var items []any
		if raw, ok := m.AdditionalContent[openAIReasoningKey]; ok {
			items = append(items, rawItems(raw)...)
		}
		if m.Content != "" {
			items = append(items, map[string]any{
				"role":    "assistant",
				"content": []any{map[string]any{"type": "output_text", "text": m.Content}},
			})
		}
		for _, call := range m.ToolCalls {
			items = append(items, map[string]any{
				"type":      "function_call",
				"call_id":   call.ID,
				"name":      call.Name,
				"arguments": argumentsOrEmpty(call.Arguments),
			})
		}
		return items
	case ToolResultMessage:
		items := make([]any, 0, len(m.ToolResults))
		for _, r := range m.ToolResults {
			items = append(items, map[string]any{"type": "function_call_output", "call_id": r.ToolCallID, "output": r.Result})
		}
		return items
	}

	return nil
}

// rawItems returns replayed provider state, which may have been stored and
// decoded as plain JSON values.
func rawItems(v any) []any {
	body, err := json.Marshal(v)
	if err != nil {
		return nil
	}
	var items []any
	if json.Unmarshal(body, &items) != nil {
		return nil
	}

	return items
}

func argumentsOrEmpty(args string) string {
	if strings.TrimSpace(args) == "" {
		return "{}"
	}

	return args
}

func mediaFilename(m Media) string {
	if m.Title != "" {
		return m.Title
	}
	switch m.MimeType {
	case "application/pdf":
		return "document.pdf"
	case "text/plain":
		return "document.txt"
	}

	return "file"
}

// openAIResponse is a Responses API response.
type openAIResponse struct {
	ID                string            `json:"id"`
	Model             string            `json:"model"`
	Status            string            `json:"status"`
	ServiceTier       string            `json:"service_tier"`
	Output            []json.RawMessage `json:"output"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Error *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
	Usage *struct {
		InputTokens        int `json:"input_tokens"`
		InputTokensDetails struct {
			CachedTokens *int `json:"cached_tokens"`
		} `json:"input_tokens_details"`
		OutputTokens        int `json:"output_tokens"`
		OutputTokensDetails struct {
			ReasoningTokens *int `json:"reasoning_tokens"`
		} `json:"output_tokens_details"`
	} `json:"usage"`
}

type openAIItem struct {
	Type      string `json:"type"`
	ID        string `json:"id"`
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
	Content   []struct {
		Type    string `json:"type"`
		Text    string `json:"text"`
		Refusal string `json:"refusal"`
	} `json:"content"`
	Summary []struct {
		Text string `json:"text"`
	} `json:"summary"`
}

func (r *openAIResponse) usage() Usage {
	if r.Usage == nil {
		return Usage{}
	}
	u := r.Usage
	read := u.InputTokensDetails.CachedTokens
	prompt := u.InputTokens
	if read != nil {
		prompt -= *read
	}

	return Usage{
		PromptTokens:         max(prompt, 0),
		CompletionTokens:     u.OutputTokens,
		CacheReadInputTokens: optionalInt(read),
		ThoughtTokens:        optionalInt(u.OutputTokensDetails.ReasoningTokens),
	}
}

// parse reads the text, tool calls, finish reason and replay state.
func (r *openAIResponse) parse() *stepResult {
	res := &stepResult{usage: r.usage(), additional: map[string]any{}}
	var text, thinking strings.Builder
	var reasoning []json.RawMessage
	var refusal string
	for _, raw := range r.Output {
		var item openAIItem
		if json.Unmarshal(raw, &item) != nil {
			continue
		}
		switch item.Type {
		case "message":
			for _, c := range item.Content {
				switch c.Type {
				case "output_text":
					text.WriteString(c.Text)
				case "refusal":
					refusal += c.Refusal
				}
			}
		case "function_call":
			res.toolCalls = append(res.toolCalls, ToolCall{ID: item.CallID, Name: item.Name, Arguments: item.Arguments})
		case "reasoning":
			reasoning = append(reasoning, raw)
			for _, s := range item.Summary {
				thinking.WriteString(s.Text)
			}
		}
	}
	res.text = text.String()
	if len(reasoning) > 0 {
		res.additional[openAIReasoningKey] = reasoning
	}
	if thinking.Len() > 0 {
		res.additional["thinking"] = thinking.String()
	}
	if refusal != "" {
		res.additional["refusal"] = refusal
	}

	switch {
	case r.Status == "incomplete":
		res.finish = FinishLength
		if r.IncompleteDetails != nil && r.IncompleteDetails.Reason == "content_filter" {
			res.finish = FinishContentFilter
		}
	case r.Status == "failed":
		res.finish = FinishError
	case refusal != "":
		res.finish = FinishRefusal
	case len(res.toolCalls) > 0:
		res.finish = FinishToolCalls
	case r.Status == "completed":
		res.finish = FinishStop
	default:
		res.finish = FinishUnknown
	}
	if len(res.additional) == 0 {
		res.additional = nil
	}

	return res
}

func (o *openAI) generate(ctx context.Context, t *turn) (*stepResult, error) {
	h := o.setup()
	res, err := h.post(ctx, "responses", o.body(t))
	if err != nil {
		return nil, err
	}
	var data openAIResponse
	if err := json.Unmarshal(res.Body, &data); err != nil {
		return nil, &ProviderError{Provider: h.provider, Status: res.Status, Message: "the response isn't JSON: " + err.Error()}
	}
	out := data.parse()
	out.meta = h.meta(ctx, res.Header, data.ID, data.Model)
	out.meta.ServiceTier = data.ServiceTier
	out.raw = res.Body

	return out, nil
}

func (o *openAI) stream(ctx context.Context, t *turn, s *streamer) (*stepResult, error) {
	h := o.setup()
	body := o.body(t)
	body["stream"] = true
	res, err := h.stream(ctx, "responses", body)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()

	var final *openAIResponse
	type call struct{ id, name string }
	calls := map[string]call{}
	for event, err := range httpclient.Events(res.Body) {
		if err != nil {
			return nil, err
		}
		if event.Data == "" || event.Data == "[DONE]" {
			continue
		}
		var chunk struct {
			Type     string          `json:"type"`
			Delta    string          `json:"delta"`
			ItemID   string          `json:"item_id"`
			Item     openAIItem      `json:"item"`
			Response *openAIResponse `json:"response"`
			Code     string          `json:"code"`
			Message  string          `json:"message"`
		}
		if err := json.Unmarshal([]byte(event.Data), &chunk); err != nil {
			return nil, &StreamDecodeError{Provider: h.provider, Err: err}
		}
		switch chunk.Type {
		case "response.output_text.delta":
			err = s.text(chunk.Delta)
		case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
			err = s.thinking(chunk.Delta)
		case "response.output_item.added":
			if chunk.Item.Type == "function_call" {
				calls[chunk.Item.ID] = call{id: cmp.Or(chunk.Item.CallID, chunk.Item.ID), name: chunk.Item.Name}
			}
		case "response.function_call_arguments.delta":
			c := calls[chunk.ItemID]
			err = s.toolCallDelta(cmp.Or(c.id, chunk.ItemID), c.name, chunk.Delta)
		case "response.completed", "response.incomplete", "response.failed":
			final = chunk.Response
			if chunk.Type == "response.failed" && final != nil && final.Error != nil {
				err = s.failure(final.Error.Code, redact(final.Error.Message, h.cfg.APIKey))
			}
		case "error":
			return nil, h.streamError(ctx, chunk.Code, chunk.Message)
		}
		if err != nil {
			return nil, err
		}
	}

	if final == nil {
		return nil, fmt.Errorf("%w: %s sent no response.completed event", ErrIncompleteStream, h.provider)
	}
	out := final.parse()
	out.meta = h.meta(ctx, res.Header, final.ID, final.Model)
	out.text = s.fullText.String()
	if err := s.emitToolCalls(out.toolCalls, out.finish); err != nil {
		return nil, err
	}

	return out, nil
}

// streamError maps an error event in a stream.
func (h *transport) streamError(ctx context.Context, code, message string) error {
	message = redact(message, h.cfg.APIKey)
	if strings.Contains(code, "rate_limit") {
		return &RateLimitedError{Provider: h.provider, Message: message}
	}
	if strings.Contains(code, "overloaded") {
		return &OverloadedError{Provider: h.provider, Message: message}
	}

	return &ProviderError{Provider: h.provider, Type: code, Message: message}
}

func (o *openAI) embed(ctx context.Context, req EmbeddingsRequest) (*EmbeddingsResponse, error) {
	return embedOpenAIStyle(ctx, o.setup(), req)
}

// embedOpenAIStyle calls an OpenAI-shaped /embeddings endpoint.
func embedOpenAIStyle(ctx context.Context, h *transport, req EmbeddingsRequest) (*EmbeddingsResponse, error) {
	body := map[string]any{"model": req.Model, "input": req.Inputs}
	mergeOptions(body, req.ProviderOptions)
	res, err := h.post(ctx, "embeddings", body)
	if err != nil {
		return nil, err
	}
	var data struct {
		Model string `json:"model"`
		Data  []struct {
			Index     int       `json:"index"`
			Embedding []float64 `json:"embedding"`
		} `json:"data"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
			TotalTokens  int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(res.Body, &data); err != nil {
		return nil, &ProviderError{Provider: h.provider, Status: res.Status, Message: "the response isn't JSON: " + err.Error()}
	}
	out := &EmbeddingsResponse{
		Embeddings: make([]Embedding, len(data.Data)),
		Usage:      EmbeddingsUsage{Tokens: max(data.Usage.TotalTokens, data.Usage.PromptTokens)},
		Meta:       h.meta(ctx, res.Header, "", data.Model),
	}
	for i, d := range data.Data {
		if d.Index >= 0 && d.Index < len(out.Embeddings) {
			i = d.Index
		}
		out.Embeddings[i] = Embedding{Embedding: d.Embedding}
	}

	return out, nil
}
