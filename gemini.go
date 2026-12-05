package prism

import (
	"context"
	"encoding/json"
	"fmt"
	"net/url"
	"strings"

	"go.laravel.com/httpclient"
)

// gemini talks to Google's Gemini API.
type gemini struct{ h *transport }

// geminiPartsKey holds the parts, with their thought signatures, that an
// assistant message replays.
const geminiPartsKey = "gemini_parts"

func (g *gemini) setup() *transport {
	h := g.h
	h.auth = func(c *httpclient.Client) *httpclient.Client {
		return c.Header("x-goog-api-key", string(h.cfg.APIKey))
	}

	return h
}

func (g *gemini) structuredMode(string) StructuredMode { return StructuredNative }

func (g *gemini) body(t *turn) map[string]any {
	req := t.req
	var system []any
	for _, s := range t.system {
		system = append(system, map[string]any{"text": s})
	}
	contents := make([]any, 0, len(t.messages))
	for _, m := range t.messages {
		if sm, ok := m.(SystemMessage); ok {
			system = append(system, map[string]any{"text": sm.Content})
			continue
		}
		if c := geminiContent(m); c != nil {
			contents = append(contents, c)
		}
	}

	body := map[string]any{"contents": contents}
	if len(system) > 0 {
		body["systemInstruction"] = map[string]any{"parts": system}
	}
	config := map[string]any{}
	if req.Temperature != nil {
		config["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		config["topP"] = *req.TopP
	}
	if req.TopK != nil {
		config["topK"] = *req.TopK
	}
	if req.MaxTokens > 0 {
		config["maxOutputTokens"] = req.MaxTokens
	}
	if t.structured {
		config["responseMimeType"] = "application/json"
		if !t.jsonMode {
			config["responseJsonSchema"] = req.Schema.JSONSchema()
		}
	}
	if len(req.Tools) > 0 {
		decls := make([]any, 0, len(req.Tools))
		for _, tool := range req.Tools {
			decl := map[string]any{"name": tool.name, "description": tool.description}
			if len(tool.params) > 0 {
				decl["parametersJsonSchema"] = tool.Parameters()
			}
			for k, v := range tool.options {
				decl[k] = v
			}
			decls = append(decls, decl)
		}
		body["tools"] = []any{map[string]any{"functionDeclarations": decls}}
	}
	switch req.ToolChoice {
	case "":
	case ToolChoiceAuto:
		body["toolConfig"] = map[string]any{"functionCallingConfig": map[string]any{"mode": "AUTO"}}
	case ToolChoiceAny:
		body["toolConfig"] = map[string]any{"functionCallingConfig": map[string]any{"mode": "ANY"}}
	case ToolChoiceNone:
		body["toolConfig"] = map[string]any{"functionCallingConfig": map[string]any{"mode": "NONE"}}
	default:
		body["toolConfig"] = map[string]any{"functionCallingConfig": map[string]any{
			"mode": "ANY", "allowedFunctionNames": []string{string(req.ToolChoice)},
		}}
	}

	options := req.ProviderOptions
	if extra, ok := options["generationConfig"].(map[string]any); ok {
		for k, v := range extra {
			config[k] = v
		}
	}
	if len(config) > 0 {
		body["generationConfig"] = config
	}
	mergeOptions(body, options, "generationConfig")

	return body
}

// geminiReadable reports whether Gemini fetches a fileUri itself: files
// uploaded to its Files API, Cloud Storage objects and YouTube videos. Any
// other URL is refused rather than sent, as Gemini rejects it.
func geminiReadable(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	switch u.Scheme {
	case "gs":
		return u.Host != ""
	case "https", "http":
	default:
		return false
	}
	switch strings.ToLower(u.Hostname()) {
	case "youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be":
		return true
	case "generativelanguage.googleapis.com":
		return strings.Contains(u.Path, "/files/")
	}

	return false
}

func geminiContent(m Message) map[string]any {
	switch m := m.(type) {
	case UserMessage:
		parts := []any{}
		if m.Content != "" {
			parts = append(parts, map[string]any{"text": m.Content})
		}
		for _, media := range m.Media {
			if media.URL != "" {
				part := map[string]any{"fileUri": media.URL}
				if media.MimeType != "" {
					part["mimeType"] = media.MimeType
				}
				parts = append(parts, map[string]any{"fileData": part})
				continue
			}
			parts = append(parts, map[string]any{"inlineData": map[string]any{"mimeType": media.MimeType, "data": media.base64Data()}})
		}
		return map[string]any{"role": "user", "parts": parts}
	case AssistantMessage:
		if raw, ok := m.AdditionalContent[geminiPartsKey]; ok {
			if parts := rawItems(raw); len(parts) > 0 {
				return map[string]any{"role": "model", "parts": parts}
			}
		}
		parts := []any{}
		if m.Content != "" {
			parts = append(parts, map[string]any{"text": m.Content})
		}
		for _, call := range m.ToolCalls {
			parts = append(parts, map[string]any{"functionCall": map[string]any{"name": call.Name, "args": map[string]any(call.Args())}})
		}
		return map[string]any{"role": "model", "parts": parts}
	case ToolResultMessage:
		parts := make([]any, 0, len(m.ToolResults))
		for _, r := range m.ToolResults {
			parts = append(parts, map[string]any{"functionResponse": map[string]any{
				"name":     r.ToolName,
				"response": map[string]any{"name": r.ToolName, "content": r.Result},
			}})
		}
		return map[string]any{"role": "user", "parts": parts}
	}

	return nil
}

// geminiResponse is a GenerateContentResponse, or one chunk of a stream.
type geminiResponse struct {
	ResponseID string `json:"responseId"`
	Model      string `json:"modelVersion"`
	Candidates []struct {
		Content struct {
			Parts []json.RawMessage `json:"parts"`
		} `json:"content"`
		FinishReason string `json:"finishReason"`
	} `json:"candidates"`
	PromptFeedback *struct {
		BlockReason string `json:"blockReason"`
	} `json:"promptFeedback"`
	// Error is set when a stream fails after it started.
	Error *struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
		Status  string `json:"status"`
	} `json:"error"`
	UsageMetadata *struct {
		PromptTokenCount        int  `json:"promptTokenCount"`
		CandidatesTokenCount    int  `json:"candidatesTokenCount"`
		ThoughtsTokenCount      *int `json:"thoughtsTokenCount"`
		CachedContentTokenCount *int `json:"cachedContentTokenCount"`
		ToolUsePromptTokenCount int  `json:"toolUsePromptTokenCount"`
	} `json:"usageMetadata"`
}

type geminiPart struct {
	Text         string `json:"text"`
	Thought      bool   `json:"thought"`
	FunctionCall *struct {
		ID   string          `json:"id"`
		Name string          `json:"name"`
		Args json.RawMessage `json:"args"`
	} `json:"functionCall"`
}

func (r *geminiResponse) usage() (Usage, bool) {
	u := r.UsageMetadata
	if u == nil {
		return Usage{}, false
	}
	prompt := u.PromptTokenCount + u.ToolUsePromptTokenCount
	if u.CachedContentTokenCount != nil {
		prompt -= *u.CachedContentTokenCount
	}
	completion := u.CandidatesTokenCount
	if u.ThoughtsTokenCount != nil {
		completion += *u.ThoughtsTokenCount
	}

	return Usage{
		PromptTokens:         max(prompt, 0),
		CompletionTokens:     completion,
		CacheReadInputTokens: optionalInt(u.CachedContentTokenCount),
		ThoughtTokens:        optionalInt(u.ThoughtsTokenCount),
	}, true
}

func geminiFinish(reason string, toolCalls bool) FinishReason {
	switch reason {
	case "STOP":
		if toolCalls {
			return FinishToolCalls
		}
		return FinishStop
	case "MAX_TOKENS", "CONTINUATION":
		return FinishLength
	case "SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "MALFORMED_FUNCTION_CALL", "RECITATION", "IMAGE_SAFETY":
		return FinishContentFilter
	}

	return FinishOther
}

// geminiParts reads the parts of a response's first candidate.
type geminiParts struct {
	text, thinking string
	calls          []ToolCall
	raw            []json.RawMessage
}

func readGeminiParts(parts []json.RawMessage, callIndex int) geminiParts {
	var out geminiParts
	var text, thinking strings.Builder
	for _, raw := range parts {
		var p geminiPart
		if json.Unmarshal(raw, &p) != nil {
			continue
		}
		out.raw = append(out.raw, raw)
		switch {
		case p.FunctionCall != nil:
			id := p.FunctionCall.ID
			if id == "" {
				id = fmt.Sprintf("gemini_call_%d", callIndex+len(out.calls))
			}
			out.calls = append(out.calls, ToolCall{ID: id, Name: p.FunctionCall.Name, Arguments: inputArguments(p.FunctionCall.Args)})
		case p.Thought:
			thinking.WriteString(p.Text)
		default:
			text.WriteString(p.Text)
		}
	}
	out.text, out.thinking = text.String(), thinking.String()

	return out
}

func (g *gemini) path(model, method string) string {
	return pathEscape(model) + ":" + method
}

func (g *gemini) generate(ctx context.Context, t *turn) (*stepResult, error) {
	h := g.setup()
	if err := checkMediaURLs(t, h.provider, geminiReadable); err != nil {
		return nil, err
	}
	res, err := h.post(ctx, g.path(t.req.Model, "generateContent"), g.body(t))
	if err != nil {
		return nil, err
	}
	var data geminiResponse
	if err := json.Unmarshal(res.Body, &data); err != nil {
		return nil, &ProviderError{Provider: h.provider, Status: res.Status, Message: "the response isn't JSON: " + err.Error()}
	}

	out := &stepResult{finish: FinishOther, raw: res.Body, meta: h.meta(ctx, res.Header, data.ResponseID, data.Model)}
	out.usage, _ = data.usage()
	if len(data.Candidates) == 0 {
		if data.PromptFeedback != nil && data.PromptFeedback.BlockReason != "" {
			out.finish = FinishContentFilter
			out.additional = map[string]any{"block_reason": data.PromptFeedback.BlockReason}
		}
		return out, nil
	}
	c := data.Candidates[0]
	parts := readGeminiParts(c.Content.Parts, 0)
	out.text, out.toolCalls = parts.text, parts.calls
	out.finish = geminiFinish(c.FinishReason, len(parts.calls) > 0)
	out.additional = geminiAdditional(parts)

	return out, nil
}

func geminiAdditional(parts geminiParts) map[string]any {
	out := map[string]any{}
	if parts.thinking != "" {
		out["thinking"] = parts.thinking
	}
	if len(parts.raw) > 0 {
		out[geminiPartsKey] = parts.raw
	}
	if len(out) == 0 {
		return nil
	}

	return out
}

func (g *gemini) stream(ctx context.Context, t *turn, s *streamer) (*stepResult, error) {
	h := g.setup()
	if err := checkMediaURLs(t, h.provider, geminiReadable); err != nil {
		return nil, err
	}
	res, err := h.stream(ctx, g.path(t.req.Model, "streamGenerateContent")+"?alt=sse", g.body(t))
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()

	out := &stepResult{}
	var all geminiParts
	var reason, id, model string
	for event, err := range httpclient.Events(res.Body) {
		if err != nil {
			return nil, err
		}
		if event.Data == "" {
			continue
		}
		var chunk geminiResponse
		if err := json.Unmarshal([]byte(event.Data), &chunk); err != nil {
			return nil, &StreamDecodeError{Provider: h.provider, Err: err}
		}
		if e := chunk.Error; e != nil {
			if e.Status == "RESOURCE_EXHAUSTED" {
				return nil, h.streamError(ctx, "rate_limit", e.Message)
			}
			if err := s.failure(e.Status, redact(e.Message, h.cfg.APIKey)); err != nil {
				return nil, err
			}
			reason = "error"
			break
		}
		if chunk.ResponseID != "" {
			id = chunk.ResponseID
		}
		if chunk.Model != "" {
			model = chunk.Model
		}
		if u, ok := chunk.usage(); ok {
			out.usage = u
		}
		if len(chunk.Candidates) == 0 {
			if chunk.PromptFeedback != nil && chunk.PromptFeedback.BlockReason != "" {
				reason = "SAFETY"
			}
			continue
		}
		c := chunk.Candidates[0]
		parts := readGeminiParts(c.Content.Parts, len(all.calls))
		if err := s.thinking(parts.thinking); err != nil {
			return nil, err
		}
		if err := s.text(parts.text); err != nil {
			return nil, err
		}
		all.thinking += parts.thinking
		all.calls = append(all.calls, parts.calls...)
		all.raw = append(all.raw, parts.raw...)
		if c.FinishReason != "" {
			reason = c.FinishReason
		}
	}

	if reason == "" {
		return nil, fmt.Errorf("%w: %s sent no finish reason", ErrIncompleteStream, h.provider)
	}
	all.text = s.fullText.String()
	out.toolCalls = all.calls
	out.finish = geminiFinish(reason, len(all.calls) > 0)
	if reason == "error" {
		out.finish = FinishError
	}
	out.additional = geminiAdditional(geminiParts{thinking: all.thinking, raw: mergeTextParts(all.raw)})
	out.meta = h.meta(ctx, res.Header, id, model)
	if err := s.emitToolCalls(out.toolCalls, out.finish); err != nil {
		return nil, err
	}

	return out, nil
}

// mergeTextParts joins a stream's consecutive plain text parts, so a
// replayed message has its text once rather than in pieces.
func mergeTextParts(parts []json.RawMessage) []json.RawMessage {
	var out []json.RawMessage
	var text strings.Builder
	flush := func() {
		if text.Len() > 0 {
			raw, _ := json.Marshal(map[string]any{"text": text.String()})
			out = append(out, raw)
			text.Reset()
		}
	}
	for _, raw := range parts {
		var fields map[string]json.RawMessage
		if json.Unmarshal(raw, &fields) == nil && len(fields) == 1 {
			if v, ok := fields["text"]; ok {
				var s string
				if json.Unmarshal(v, &s) == nil {
					text.WriteString(s)
					continue
				}
			}
		}
		flush()
		out = append(out, raw)
	}
	flush()

	return out
}

func (g *gemini) embed(ctx context.Context, req EmbeddingsRequest) (*EmbeddingsResponse, error) {
	h := g.setup()
	requests := make([]any, 0, len(req.Inputs))
	for _, input := range req.Inputs {
		r := map[string]any{
			"model":   "models/" + req.Model,
			"content": map[string]any{"parts": []any{map[string]any{"text": input}}},
		}
		mergeOptions(r, req.ProviderOptions)
		requests = append(requests, r)
	}
	res, err := h.post(ctx, g.path(req.Model, "batchEmbedContents"), map[string]any{"requests": requests})
	if err != nil {
		return nil, err
	}
	var data struct {
		Embeddings []struct {
			Values []float64 `json:"values"`
		} `json:"embeddings"`
	}
	if err := json.Unmarshal(res.Body, &data); err != nil {
		return nil, &ProviderError{Provider: h.provider, Status: res.Status, Message: "the response isn't JSON: " + err.Error()}
	}
	out := &EmbeddingsResponse{Meta: h.meta(ctx, res.Header, "", req.Model)}
	for _, e := range data.Embeddings {
		out.Embeddings = append(out.Embeddings, Embedding{Embedding: e.Values})
	}

	return out, nil
}
