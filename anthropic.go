package prism

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"go.laravel.com/httpclient"
)

// anthropic talks to Anthropic's Messages API.
type anthropic struct{ h *transport }

// anthropicThinkingKey holds the signed thinking blocks an assistant message
// replays.
const anthropicThinkingKey = "anthropic_thinking"

func (a *anthropic) setup() *transport {
	h := a.h
	h.rateLimits = anthropicRateLimits
	h.auth = func(c *httpclient.Client) *httpclient.Client {
		c = c.Header("x-api-key", string(h.cfg.APIKey)).Header("anthropic-version", h.cfg.Version)
		if len(h.cfg.Beta) > 0 {
			c = c.Header("anthropic-beta", strings.Join(h.cfg.Beta, ","))
		}
		return c
	}
	if h.cfg.Version == "" {
		h.cfg.Version = "2023-06-01"
	}

	return h
}

func (a *anthropic) structuredMode(string) StructuredMode { return StructuredNative }

func (a *anthropic) body(t *turn) map[string]any {
	req := t.req
	system := make([]any, 0, len(t.system))
	for _, s := range t.system {
		system = append(system, map[string]any{"type": "text", "text": s})
	}
	messages := make([]any, 0, len(t.messages))
	for _, m := range t.messages {
		if sm, ok := m.(SystemMessage); ok {
			system = append(system, map[string]any{"type": "text", "text": sm.Content})
			continue
		}
		if msg := anthropicMessage(m); msg != nil {
			messages = append(messages, msg)
		}
	}

	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 64000
	}
	body := map[string]any{"model": req.Model, "messages": messages, "max_tokens": maxTokens}
	if len(system) > 0 {
		body["system"] = system
	}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		body["top_p"] = *req.TopP
	}
	if req.TopK != nil {
		body["top_k"] = *req.TopK
	}
	if len(req.Tools) > 0 {
		tools := make([]any, 0, len(req.Tools))
		for _, tool := range req.Tools {
			def := map[string]any{"name": tool.name, "description": tool.description, "input_schema": tool.Parameters()}
			for k, v := range tool.options {
				def[k] = v
			}
			tools = append(tools, def)
		}
		body["tools"] = tools
	}
	switch req.ToolChoice {
	case "":
	case ToolChoiceAuto, ToolChoiceAny, ToolChoiceNone:
		body["tool_choice"] = map[string]any{"type": string(req.ToolChoice)}
	default:
		body["tool_choice"] = map[string]any{"type": "tool", "name": string(req.ToolChoice)}
	}
	mergeOptions(body, req.ProviderOptions)
	if t.structured && !t.jsonMode {
		output, _ := body["output_config"].(map[string]any)
		merged := map[string]any{}
		for k, v := range output {
			merged[k] = v
		}
		merged["format"] = map[string]any{"type": "json_schema", "schema": req.Schema.JSONSchema()}
		body["output_config"] = merged
	}

	return body
}

func anthropicMessage(m Message) map[string]any {
	switch m := m.(type) {
	case UserMessage:
		content := []any{}
		for _, media := range m.Media {
			if part := anthropicMedia(media); part != nil {
				content = append(content, part)
			}
		}
		if m.Content != "" {
			content = append(content, map[string]any{"type": "text", "text": m.Content})
		}
		return map[string]any{"role": "user", "content": content}
	case AssistantMessage:
		content := []any{}
		if raw, ok := m.AdditionalContent[anthropicThinkingKey]; ok {
			content = append(content, rawItems(raw)...)
		}
		if m.Content != "" {
			content = append(content, map[string]any{"type": "text", "text": m.Content})
		}
		for _, call := range m.ToolCalls {
			input := map[string]any(call.Args())
			content = append(content, map[string]any{"type": "tool_use", "id": call.ID, "name": call.Name, "input": input})
		}
		return map[string]any{"role": "assistant", "content": content}
	case ToolResultMessage:
		content := make([]any, 0, len(m.ToolResults))
		for _, r := range m.ToolResults {
			block := map[string]any{"type": "tool_result", "tool_use_id": r.ToolCallID, "content": r.Result}
			if r.Failed {
				block["is_error"] = true
			}
			content = append(content, block)
		}
		return map[string]any{"role": "user", "content": content}
	}

	return nil
}

func anthropicMedia(m Media) map[string]any {
	kind := "document"
	if m.Kind == ImageMedia {
		kind = "image"
	} else if m.Kind != DocumentMedia {
		return nil
	}
	var source map[string]any
	switch {
	case m.URL != "":
		source = map[string]any{"type": "url", "url": m.URL}
	case kind == "document" && strings.HasPrefix(m.MimeType, "text/"):
		source = map[string]any{"type": "text", "media_type": "text/plain", "data": string(m.Data)}
	default:
		source = map[string]any{"type": "base64", "media_type": m.MimeType, "data": m.base64Data()}
	}
	part := map[string]any{"type": kind, "source": source}
	if kind == "document" && m.Title != "" {
		part["title"] = m.Title
	}

	return part
}

type anthropicUsage struct {
	InputTokens              int  `json:"input_tokens"`
	OutputTokens             int  `json:"output_tokens"`
	CacheCreationInputTokens *int `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     *int `json:"cache_read_input_tokens"`
}

func (u anthropicUsage) usage() Usage {
	return Usage{
		PromptTokens:          u.InputTokens,
		CompletionTokens:      u.OutputTokens,
		CacheWriteInputTokens: optionalInt(u.CacheCreationInputTokens),
		CacheReadInputTokens:  optionalInt(u.CacheReadInputTokens),
	}
}

func anthropicFinish(reason string) FinishReason {
	switch reason {
	case "end_turn", "stop_sequence":
		return FinishStop
	case "tool_use":
		return FinishToolCalls
	case "max_tokens", "model_context_window_exceeded":
		return FinishLength
	case "pause_turn":
		return FinishPause
	case "refusal":
		return FinishRefusal
	}

	return FinishUnknown
}

type anthropicBlock struct {
	Type      string          `json:"type"`
	Text      string          `json:"text"`
	Thinking  string          `json:"thinking"`
	Signature string          `json:"signature"`
	Data      string          `json:"data"`
	ID        string          `json:"id"`
	Name      string          `json:"name"`
	Input     json.RawMessage `json:"input"`
}

func (a *anthropic) generate(ctx context.Context, t *turn) (*stepResult, error) {
	h := a.setup()
	res, err := h.post(ctx, "messages", a.body(t))
	if err != nil {
		return nil, err
	}
	var data struct {
		ID          string            `json:"id"`
		Model       string            `json:"model"`
		Content     []json.RawMessage `json:"content"`
		StopReason  string            `json:"stop_reason"`
		StopDetails any               `json:"stop_details"`
		Usage       anthropicUsage    `json:"usage"`
	}
	if err := json.Unmarshal(res.Body, &data); err != nil {
		return nil, &ProviderError{Provider: h.provider, Status: res.Status, Message: "the response isn't JSON: " + err.Error()}
	}

	out := &stepResult{
		finish: anthropicFinish(data.StopReason),
		usage:  data.Usage.usage(),
		meta:   h.meta(ctx, res.Header, data.ID, data.Model),
		raw:    res.Body,
	}
	var text, thinking strings.Builder
	var signed []json.RawMessage
	for _, raw := range data.Content {
		var b anthropicBlock
		if json.Unmarshal(raw, &b) != nil {
			continue
		}
		switch b.Type {
		case "text":
			text.WriteString(b.Text)
		case "thinking":
			thinking.WriteString(b.Thinking)
			signed = append(signed, raw)
		case "redacted_thinking":
			signed = append(signed, raw)
		case "tool_use":
			out.toolCalls = append(out.toolCalls, ToolCall{ID: b.ID, Name: b.Name, Arguments: inputArguments(b.Input)})
		}
	}
	out.text = text.String()
	out.additional = anthropicAdditional(thinking.String(), signed, data.StopDetails)

	return out, nil
}

func inputArguments(input json.RawMessage) string {
	if len(input) == 0 || string(input) == "null" {
		return "{}"
	}

	return string(input)
}

func anthropicAdditional(thinking string, signed []json.RawMessage, stopDetails any) map[string]any {
	out := map[string]any{}
	if thinking != "" {
		out["thinking"] = thinking
	}
	if len(signed) > 0 {
		out[anthropicThinkingKey] = signed
	}
	if stopDetails != nil {
		out["stop_details"] = stopDetails
	}
	if len(out) == 0 {
		return nil
	}

	return out
}

func (a *anthropic) stream(ctx context.Context, t *turn, s *streamer) (*stepResult, error) {
	h := a.setup()
	body := a.body(t)
	body["stream"] = true
	res, err := h.stream(ctx, "messages", body)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()

	out := &stepResult{}
	var id, model, stopReason string
	var stopDetails any
	var usage anthropicUsage
	stopped := false
	type block struct {
		kind      string
		id        string
		name      string
		input     strings.Builder
		thinking  strings.Builder
		signature string
		data      string
	}
	blocks := map[int]*block{}
	var signed []json.RawMessage
	var thinking strings.Builder

	for event, err := range httpclient.Events(res.Body) {
		if err != nil {
			return nil, err
		}
		if event.Data == "" {
			continue
		}
		var chunk struct {
			Type    string `json:"type"`
			Index   int    `json:"index"`
			Message struct {
				ID    string         `json:"id"`
				Model string         `json:"model"`
				Usage anthropicUsage `json:"usage"`
			} `json:"message"`
			ContentBlock anthropicBlock `json:"content_block"`
			Delta        struct {
				Type        string `json:"type"`
				Text        string `json:"text"`
				Thinking    string `json:"thinking"`
				Signature   string `json:"signature"`
				PartialJSON string `json:"partial_json"`
				StopReason  string `json:"stop_reason"`
				StopDetails any    `json:"stop_details"`
			} `json:"delta"`
			Usage *struct {
				OutputTokens             int  `json:"output_tokens"`
				InputTokens              *int `json:"input_tokens"`
				CacheCreationInputTokens *int `json:"cache_creation_input_tokens"`
				CacheReadInputTokens     *int `json:"cache_read_input_tokens"`
			} `json:"usage"`
			Error *struct {
				Type    string `json:"type"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(event.Data), &chunk); err != nil {
			return nil, &StreamDecodeError{Provider: h.provider, Err: err}
		}

		switch chunk.Type {
		case "message_start":
			id, model, usage = chunk.Message.ID, chunk.Message.Model, chunk.Message.Usage
		case "content_block_start":
			b := &block{kind: chunk.ContentBlock.Type, id: chunk.ContentBlock.ID, name: chunk.ContentBlock.Name, data: chunk.ContentBlock.Data}
			blocks[chunk.Index] = b
			if err := s.text(chunk.ContentBlock.Text); err != nil {
				return nil, err
			}
		case "content_block_delta":
			b := blocks[chunk.Index]
			if b == nil {
				b = &block{kind: "text"}
				blocks[chunk.Index] = b
			}
			switch chunk.Delta.Type {
			case "text_delta":
				err = s.text(chunk.Delta.Text)
			case "thinking_delta":
				b.thinking.WriteString(chunk.Delta.Thinking)
				thinking.WriteString(chunk.Delta.Thinking)
				err = s.thinking(chunk.Delta.Thinking)
			case "signature_delta":
				b.signature += chunk.Delta.Signature
			case "input_json_delta":
				b.input.WriteString(chunk.Delta.PartialJSON)
				err = s.toolCallDelta(b.id, b.name, chunk.Delta.PartialJSON)
			}
			if err != nil {
				return nil, err
			}
		case "content_block_stop":
			b := blocks[chunk.Index]
			if b == nil {
				continue
			}
			switch b.kind {
			case "thinking":
				raw, _ := json.Marshal(map[string]any{"type": "thinking", "thinking": b.thinking.String(), "signature": b.signature})
				signed = append(signed, raw)
			case "redacted_thinking":
				raw, _ := json.Marshal(map[string]any{"type": "redacted_thinking", "data": b.data})
				signed = append(signed, raw)
			case "tool_use":
				out.toolCalls = append(out.toolCalls, ToolCall{ID: b.id, Name: b.name, Arguments: inputArguments(json.RawMessage(b.input.String()))})
			}
		case "message_delta":
			if chunk.Delta.StopReason != "" {
				stopReason = chunk.Delta.StopReason
			}
			if chunk.Delta.StopDetails != nil {
				stopDetails = chunk.Delta.StopDetails
			}
			if u := chunk.Usage; u != nil {
				usage.OutputTokens = u.OutputTokens
				if u.InputTokens != nil {
					usage.InputTokens = *u.InputTokens
				}
				if u.CacheCreationInputTokens != nil {
					usage.CacheCreationInputTokens = u.CacheCreationInputTokens
				}
				if u.CacheReadInputTokens != nil {
					usage.CacheReadInputTokens = u.CacheReadInputTokens
				}
			}
		case "message_stop":
			stopped = true
		case "error":
			if chunk.Error == nil {
				continue
			}
			if chunk.Error.Type == "rate_limit_error" {
				return nil, h.streamError(ctx, "rate_limit", chunk.Error.Message)
			}
			if err := s.failure(chunk.Error.Type, redact(chunk.Error.Message, h.cfg.APIKey)); err != nil {
				return nil, err
			}
			stopReason = "error"
		}
	}

	if stopReason == "" && !stopped {
		return nil, fmt.Errorf("%w: %s sent no message_stop event", ErrIncompleteStream, h.provider)
	}
	out.finish = anthropicFinish(stopReason)
	switch stopReason {
	case "":
		out.finish = FinishStop
	case "error":
		out.finish = FinishError
	}
	out.usage = usage.usage()
	out.meta = h.meta(ctx, res.Header, id, model)
	out.additional = anthropicAdditional(thinking.String(), signed, stopDetails)
	if err := s.emitToolCalls(out.toolCalls, out.finish); err != nil {
		return nil, err
	}

	return out, nil
}

func (a *anthropic) embed(context.Context, EmbeddingsRequest) (*EmbeddingsResponse, error) {
	return nil, fmt.Errorf("%w: anthropic has no embeddings", ErrUnsupported)
}
