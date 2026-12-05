package prism

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"go.laravel.com/httpclient"
)

// chat talks to the OpenAI-compatible chat completions APIs: Mistral, Groq,
// xAI, DeepSeek, OpenRouter, Perplexity and Z.
type chat struct{ h *transport }

func (c *chat) setup() *transport {
	c.h.rateLimits = openAIRateLimits

	return c.h
}

// structuredMode is JSON mode, which every compatible provider takes;
// UsingStructuredMode(StructuredNative) sends a json_schema format.
func (c *chat) structuredMode(string) StructuredMode { return StructuredJSON }

func (c *chat) body(t *turn) map[string]any {
	req := t.req
	messages := make([]any, 0, len(t.messages)+len(t.system))
	for _, s := range t.system {
		messages = append(messages, map[string]any{"role": "system", "content": s})
	}
	for _, m := range t.messages {
		messages = append(messages, chatMessages(m)...)
	}

	body := map[string]any{"model": req.Model, "messages": messages}
	if req.MaxTokens > 0 {
		body["max_tokens"] = req.MaxTokens
	}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		body["top_p"] = *req.TopP
	}
	if len(req.Tools) > 0 {
		body["tools"] = chatTools(req.Tools)
	}
	if choice := openAIToolChoice(req.ToolChoice, false); choice != nil {
		body["tool_choice"] = choice
	}
	if t.structured {
		if t.jsonMode {
			body["response_format"] = map[string]any{"type": "json_object"}
		} else {
			schema := map[string]any{
				"name":   schemaName(req.Schema),
				"schema": req.Schema.JSONSchema(),
			}
			if strict, ok := strictSchema(req.ProviderOptions); ok {
				schema["strict"] = strict
			}
			body["response_format"] = map[string]any{"type": "json_schema", "json_schema": schema}
		}
	}
	mergeOptions(body, req.ProviderOptions, "schema")

	return body
}

func chatTools(tools []*Tool) []any {
	out := make([]any, 0, len(tools))
	for _, tool := range tools {
		fn := map[string]any{"name": tool.name, "description": tool.description, "parameters": tool.Parameters()}
		for k, v := range tool.options {
			fn[k] = v
		}
		out = append(out, map[string]any{"type": "function", "function": fn})
	}

	return out
}

func chatMessages(m Message) []any {
	switch m := m.(type) {
	case SystemMessage:
		return []any{map[string]any{"role": "system", "content": m.Content}}
	case UserMessage:
		if len(m.Media) == 0 {
			return []any{map[string]any{"role": "user", "content": m.Content}}
		}
		parts := []any{}
		if m.Content != "" {
			parts = append(parts, map[string]any{"type": "text", "text": m.Content})
		}
		for _, media := range m.Media {
			if media.Kind == ImageMedia {
				parts = append(parts, map[string]any{"type": "image_url", "image_url": map[string]any{"url": media.dataURL()}})
				continue
			}
			parts = append(parts, map[string]any{"type": "file", "file": map[string]any{
				"filename":  mediaFilename(media),
				"file_data": media.dataURL(),
			}})
		}
		return []any{map[string]any{"role": "user", "content": parts}}
	case AssistantMessage:
		msg := map[string]any{"role": "assistant", "content": m.Content}
		if len(m.ToolCalls) > 0 {
			calls := make([]any, 0, len(m.ToolCalls))
			for _, call := range m.ToolCalls {
				calls = append(calls, map[string]any{
					"id":       call.ID,
					"type":     "function",
					"function": map[string]any{"name": call.Name, "arguments": argumentsOrEmpty(call.Arguments)},
				})
			}
			msg["tool_calls"] = calls
		}
		return []any{msg}
	case ToolResultMessage:
		out := make([]any, 0, len(m.ToolResults))
		for _, r := range m.ToolResults {
			out = append(out, map[string]any{"role": "tool", "tool_call_id": r.ToolCallID, "name": r.ToolName, "content": r.Result})
		}
		return out
	}

	return nil
}

// chatUsage is the usage of a chat completion.
type chatUsage struct {
	PromptTokens        int `json:"prompt_tokens"`
	CompletionTokens    int `json:"completion_tokens"`
	PromptTokensDetails *struct {
		CachedTokens *int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	PromptCacheHitTokens    *int `json:"prompt_cache_hit_tokens"`
	CompletionTokensDetails *struct {
		ReasoningTokens *int `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
}

func (u *chatUsage) usage() Usage {
	if u == nil {
		return Usage{}
	}
	var cached *int
	switch {
	case u.PromptTokensDetails != nil && u.PromptTokensDetails.CachedTokens != nil:
		cached = u.PromptTokensDetails.CachedTokens
	case u.PromptCacheHitTokens != nil:
		cached = u.PromptCacheHitTokens
	}
	prompt := u.PromptTokens
	if cached != nil {
		prompt -= *cached
	}
	out := Usage{PromptTokens: max(prompt, 0), CompletionTokens: u.CompletionTokens, CacheReadInputTokens: optionalInt(cached)}
	if u.CompletionTokensDetails != nil {
		out.ThoughtTokens = optionalInt(u.CompletionTokensDetails.ReasoningTokens)
	}

	return out
}

type chatToolCall struct {
	Index    int    `json:"index"`
	ID       string `json:"id"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type chatMessage struct {
	Content          *string        `json:"content"`
	Refusal          string         `json:"refusal"`
	ReasoningContent string         `json:"reasoning_content"`
	Reasoning        string         `json:"reasoning"`
	ToolCalls        []chatToolCall `json:"tool_calls"`
}

func chatFinish(reason string, toolCalls bool) FinishReason {
	switch reason {
	case "stop", "eos", "end_turn":
		if toolCalls {
			return FinishToolCalls
		}
		return FinishStop
	case "length", "model_length":
		return FinishLength
	case "tool_calls", "function_call":
		return FinishToolCalls
	case "content_filter":
		return FinishContentFilter
	case "error":
		return FinishError
	case "":
		return FinishUnknown
	}

	return FinishOther
}

func (c *chat) generate(ctx context.Context, t *turn) (*stepResult, error) {
	if c.h.provider == VoyageAI {
		return nil, fmt.Errorf("%w: %s only makes embeddings", ErrUnsupported, c.h.provider)
	}
	h := c.setup()
	res, err := h.post(ctx, "chat/completions", c.body(t))
	if err != nil {
		return nil, err
	}
	var data struct {
		ID      string `json:"id"`
		Model   string `json:"model"`
		Choices []struct {
			Message      chatMessage `json:"message"`
			FinishReason string      `json:"finish_reason"`
		} `json:"choices"`
		Usage *chatUsage `json:"usage"`
		Error *struct {
			Message string `json:"message"`
			Code    any    `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(res.Body, &data); err != nil {
		return nil, &ProviderError{Provider: h.provider, Status: res.Status, Message: "the response isn't JSON: " + err.Error()}
	}
	if data.Error != nil {
		return nil, &ProviderError{Provider: h.provider, Status: res.Status, Type: fmt.Sprint(data.Error.Code), Message: redact(data.Error.Message, h.cfg.APIKey)}
	}

	out := &stepResult{usage: data.Usage.usage(), meta: h.meta(ctx, res.Header, data.ID, data.Model), raw: res.Body, finish: FinishUnknown}
	if len(data.Choices) > 0 {
		choice := data.Choices[0]
		msg := choice.Message
		if msg.Content != nil {
			out.text = *msg.Content
		}
		for _, call := range msg.ToolCalls {
			out.toolCalls = append(out.toolCalls, ToolCall{ID: call.ID, Name: call.Function.Name, Arguments: call.Function.Arguments})
		}
		out.finish = chatFinish(choice.FinishReason, len(out.toolCalls) > 0)
		out.additional = map[string]any{}
		if thinking := msg.ReasoningContent + msg.Reasoning; thinking != "" {
			out.additional["thinking"] = thinking
		}
		if msg.Refusal != "" {
			out.additional["refusal"] = msg.Refusal
			out.finish = FinishRefusal
		}
		if len(out.additional) == 0 {
			out.additional = nil
		}
	}

	return out, nil
}

func (c *chat) stream(ctx context.Context, t *turn, s *streamer) (*stepResult, error) {
	if c.h.provider == VoyageAI {
		return nil, fmt.Errorf("%w: %s only makes embeddings", ErrUnsupported, c.h.provider)
	}
	h := c.setup()
	body := c.body(t)
	body["stream"] = true
	if h.provider != Mistral && h.provider != Perplexity {
		body["stream_options"] = map[string]any{"include_usage": true}
	}
	res, err := h.stream(ctx, "chat/completions", body)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()

	out := &stepResult{}
	calls := map[int]*ToolCall{}
	var id, model, reason string
	done := false
	for event, err := range httpclient.Events(res.Body) {
		if err != nil {
			return nil, err
		}
		if event.Data == "[DONE]" {
			done = true
			continue
		}
		if event.Data == "" {
			continue
		}
		var chunk struct {
			ID      string `json:"id"`
			Model   string `json:"model"`
			Choices []struct {
				Delta        chatMessage `json:"delta"`
				FinishReason *string     `json:"finish_reason"`
			} `json:"choices"`
			Usage *chatUsage `json:"usage"`
			XGroq *struct {
				Usage *chatUsage `json:"usage"`
			} `json:"x_groq"`
			Error *struct {
				Message string `json:"message"`
				Type    string `json:"type"`
				Code    any    `json:"code"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(event.Data), &chunk); err != nil {
			return nil, &StreamDecodeError{Provider: h.provider, Err: err}
		}
		if chunk.Error != nil {
			code := chunk.Error.Type
			if chunk.Error.Code != nil {
				code = fmt.Sprint(chunk.Error.Code)
			}
			if strings.Contains(code, "rate_limit") {
				return nil, h.streamError(ctx, code, chunk.Error.Message)
			}
			if err := s.failure(code, redact(chunk.Error.Message, h.cfg.APIKey)); err != nil {
				return nil, err
			}
			reason = "error"
			break
		}
		if chunk.ID != "" {
			id = chunk.ID
		}
		if chunk.Model != "" {
			model = chunk.Model
		}
		if chunk.Usage != nil {
			out.usage = chunk.Usage.usage()
		} else if chunk.XGroq != nil && chunk.XGroq.Usage != nil {
			out.usage = chunk.XGroq.Usage.usage()
		}
		for _, choice := range chunk.Choices {
			d := choice.Delta
			if err := s.thinking(d.ReasoningContent + d.Reasoning); err != nil {
				return nil, err
			}
			if d.Content != nil {
				if err := s.text(*d.Content); err != nil {
					return nil, err
				}
			}
			for _, tc := range d.ToolCalls {
				call, ok := calls[tc.Index]
				if !ok {
					call = &ToolCall{}
					calls[tc.Index] = call
				}
				if tc.ID != "" {
					call.ID = tc.ID
				}
				if tc.Function.Name != "" {
					call.Name = tc.Function.Name
				}
				call.Arguments += tc.Function.Arguments
				if err := s.toolCallDelta(call.ID, call.Name, tc.Function.Arguments); err != nil {
					return nil, err
				}
			}
			if choice.FinishReason != nil && *choice.FinishReason != "" {
				reason = *choice.FinishReason
			}
		}
	}

	indexes := make([]int, 0, len(calls))
	for i := range calls {
		indexes = append(indexes, i)
	}
	sort.Ints(indexes)
	for _, i := range indexes {
		out.toolCalls = append(out.toolCalls, *calls[i])
	}
	if reason == "" && !done {
		return nil, fmt.Errorf("%w: %s sent no finish reason", ErrIncompleteStream, h.provider)
	}
	out.finish = chatFinish(reason, len(out.toolCalls) > 0)
	if reason == "" {
		out.finish = FinishStop
		if len(out.toolCalls) > 0 {
			out.finish = FinishToolCalls
		}
	}
	out.meta = h.meta(ctx, res.Header, id, model)
	if err := s.emitToolCalls(out.toolCalls, out.finish); err != nil {
		return nil, err
	}

	return out, nil
}

// embeddingProviders are the compatible providers with an embeddings API.
var embeddingProviders = map[Provider]bool{Mistral: true, OpenRouter: true, VoyageAI: true}

func (c *chat) embed(ctx context.Context, req EmbeddingsRequest) (*EmbeddingsResponse, error) {
	if !embeddingProviders[c.h.provider] {
		return nil, fmt.Errorf("%w: %s has no embeddings", ErrUnsupported, c.h.provider)
	}

	return embedOpenAIStyle(ctx, c.setup(), req)
}
