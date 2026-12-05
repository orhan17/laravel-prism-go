package prism

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"strings"
)

// ollama talks to Ollama's native API, which streams newline-delimited
// JSON rather than server-sent events.
type ollama struct{ h *transport }

func (o *ollama) structuredMode(string) StructuredMode { return StructuredNative }

func (o *ollama) body(t *turn) map[string]any {
	req := t.req
	messages := make([]any, 0, len(t.messages)+len(t.system))
	for _, s := range t.system {
		messages = append(messages, map[string]any{"role": "system", "content": s})
	}
	for _, m := range t.messages {
		messages = append(messages, ollamaMessages(m)...)
	}

	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 2048
	}
	options := map[string]any{"num_predict": maxTokens}
	if req.Temperature != nil {
		options["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		options["top_p"] = *req.TopP
	}
	if req.TopK != nil {
		options["top_k"] = *req.TopK
	}
	if extra, ok := req.ProviderOptions["options"].(map[string]any); ok {
		for k, v := range extra {
			options[k] = v
		}
	}

	body := map[string]any{"model": req.Model, "messages": messages, "stream": false, "options": options}
	if len(req.Tools) > 0 {
		body["tools"] = chatTools(req.Tools)
	}
	if t.structured {
		if t.jsonMode {
			body["format"] = "json"
		} else {
			body["format"] = req.Schema.JSONSchema()
		}
	}
	mergeOptions(body, req.ProviderOptions, "options")

	return body
}

func ollamaMessages(m Message) []any {
	switch m := m.(type) {
	case SystemMessage:
		return []any{map[string]any{"role": "system", "content": m.Content}}
	case UserMessage:
		msg := map[string]any{"role": "user", "content": m.Content}
		var images []string
		for _, media := range m.Media {
			if media.Kind == ImageMedia && len(media.Data) > 0 {
				images = append(images, media.base64Data())
			}
		}
		if len(images) > 0 {
			msg["images"] = images
		}
		return []any{msg}
	case AssistantMessage:
		msg := map[string]any{"role": "assistant", "content": m.Content}
		if thinking, ok := m.AdditionalContent["thinking"].(string); ok && thinking != "" {
			msg["thinking"] = thinking
		}
		if len(m.ToolCalls) > 0 {
			calls := make([]any, 0, len(m.ToolCalls))
			for _, call := range m.ToolCalls {
				calls = append(calls, map[string]any{"function": map[string]any{"name": call.Name, "arguments": map[string]any(call.Args())}})
			}
			msg["tool_calls"] = calls
		}
		return []any{msg}
	case ToolResultMessage:
		out := make([]any, 0, len(m.ToolResults))
		for _, r := range m.ToolResults {
			out = append(out, map[string]any{"role": "tool", "tool_name": r.ToolName, "content": r.Result})
		}
		return out
	}

	return nil
}

// ollamaChunk is a chat response, or one line of a stream.
type ollamaChunk struct {
	Model   string `json:"model"`
	Message struct {
		Content   string `json:"content"`
		Thinking  string `json:"thinking"`
		ToolCalls []struct {
			ID       string `json:"id"`
			Function struct {
				Name      string          `json:"name"`
				Arguments json.RawMessage `json:"arguments"`
			} `json:"function"`
		} `json:"tool_calls"`
	} `json:"message"`
	Done            bool   `json:"done"`
	DoneReason      string `json:"done_reason"`
	PromptEvalCount int    `json:"prompt_eval_count"`
	EvalCount       int    `json:"eval_count"`
	Error           string `json:"error"`
}

func (c *ollamaChunk) calls(offset int) []ToolCall {
	var calls []ToolCall
	for i, tc := range c.Message.ToolCalls {
		id := tc.ID
		if id == "" {
			id = fmt.Sprintf("ollama_call_%d", offset+i)
		}
		calls = append(calls, ToolCall{ID: id, Name: tc.Function.Name, Arguments: inputArguments(tc.Function.Arguments)})
	}

	return calls
}

func ollamaFinish(reason string, toolCalls bool) FinishReason {
	switch reason {
	case "stop", "":
		if toolCalls {
			return FinishToolCalls
		}
		return FinishStop
	case "length":
		return FinishLength
	}

	return FinishOther
}

func (o *ollama) generate(ctx context.Context, t *turn) (*stepResult, error) {
	h := o.h
	if err := checkMediaURLs(t, h.provider, func(string) bool { return false }); err != nil {
		return nil, err
	}
	res, err := h.post(ctx, "api/chat", o.body(t))
	if err != nil {
		return nil, err
	}
	var data ollamaChunk
	if err := json.Unmarshal(res.Body, &data); err != nil {
		return nil, &ProviderError{Provider: h.provider, Status: res.Status, Message: "the response isn't JSON: " + err.Error()}
	}
	if data.Error != "" {
		return nil, &ProviderError{Provider: h.provider, Status: res.Status, Message: redact(data.Error, h.cfg.APIKey)}
	}
	out := &stepResult{
		text:      data.Message.Content,
		toolCalls: data.calls(0),
		usage:     Usage{PromptTokens: data.PromptEvalCount, CompletionTokens: data.EvalCount},
		meta:      h.meta(ctx, res.Header, "", data.Model),
		raw:       res.Body,
	}
	out.finish = ollamaFinish(data.DoneReason, len(out.toolCalls) > 0)
	if data.Message.Thinking != "" {
		out.additional = map[string]any{"thinking": data.Message.Thinking}
	}

	return out, nil
}

func (o *ollama) stream(ctx context.Context, t *turn, s *streamer) (*stepResult, error) {
	h := o.h
	if err := checkMediaURLs(t, h.provider, func(string) bool { return false }); err != nil {
		return nil, err
	}
	body := o.body(t)
	body["stream"] = true
	res, err := h.stream(ctx, "api/chat", body)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()

	out := &stepResult{}
	var reason, model string
	done := false
	scanner := bufio.NewScanner(res.Body)
	scanner.Buffer(make([]byte, 0, 64<<10), 16<<20)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var chunk ollamaChunk
		if err := json.Unmarshal([]byte(line), &chunk); err != nil {
			return nil, &StreamDecodeError{Provider: h.provider, Err: err}
		}
		if chunk.Error != "" {
			if err := s.failure("error", redact(chunk.Error, h.cfg.APIKey)); err != nil {
				return nil, err
			}
			reason = "error"
			break
		}
		if chunk.Model != "" {
			model = chunk.Model
		}
		if err := s.thinking(chunk.Message.Thinking); err != nil {
			return nil, err
		}
		if err := s.text(chunk.Message.Content); err != nil {
			return nil, err
		}
		out.toolCalls = append(out.toolCalls, chunk.calls(len(out.toolCalls))...)
		if chunk.Done {
			done = true
			reason = chunk.DoneReason
			out.usage = Usage{PromptTokens: chunk.PromptEvalCount, CompletionTokens: chunk.EvalCount}
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}

	if !done && reason != "error" {
		return nil, fmt.Errorf("%w: %s sent no done line", ErrIncompleteStream, h.provider)
	}
	out.finish = ollamaFinish(reason, len(out.toolCalls) > 0)
	if reason == "error" {
		out.finish = FinishError
	}
	out.meta = h.meta(ctx, res.Header, "", model)
	if err := s.emitToolCalls(out.toolCalls, out.finish); err != nil {
		return nil, err
	}

	return out, nil
}

func (o *ollama) embed(ctx context.Context, req EmbeddingsRequest) (*EmbeddingsResponse, error) {
	h := o.h
	body := map[string]any{"model": req.Model, "input": req.Inputs}
	mergeOptions(body, req.ProviderOptions)
	res, err := h.post(ctx, "api/embed", body)
	if err != nil {
		return nil, err
	}
	var data struct {
		Model           string      `json:"model"`
		Embeddings      [][]float64 `json:"embeddings"`
		PromptEvalCount int         `json:"prompt_eval_count"`
	}
	if err := json.Unmarshal(res.Body, &data); err != nil {
		return nil, &ProviderError{Provider: h.provider, Status: res.Status, Message: "the response isn't JSON: " + err.Error()}
	}
	out := &EmbeddingsResponse{Usage: EmbeddingsUsage{Tokens: data.PromptEvalCount}, Meta: h.meta(ctx, res.Header, "", data.Model)}
	for _, e := range data.Embeddings {
		out.Embeddings = append(out.Embeddings, Embedding{Embedding: e})
	}

	return out, nil
}
