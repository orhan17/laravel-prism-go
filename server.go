package prism

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"

	"go.laravel.com/date"
	"go.laravel.com/web"
)

// server answers OpenAI-compatible clients, such as Open WebUI, with the
// models in Config.Server.Models.
type server struct {
	prism *Prism
}

type serverMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type serverRequest struct {
	Model    string          `json:"model"`
	Messages []serverMessage `json:"messages"`
	Stream   bool            `json:"stream"`
}

func serverError(status int, message string) *web.Response {
	return web.JSON(map[string]any{"error": map[string]any{"message": message}}).WithStatus(status)
}

func (s *server) chat(r *web.Request) *web.Response {
	body, err := io.ReadAll(io.LimitReader(r.Body, 32<<20))
	if err != nil {
		return serverError(http.StatusBadRequest, "The request body couldn't be read.")
	}
	var in serverRequest
	if err := json.Unmarshal(body, &in); err != nil {
		return serverError(http.StatusBadRequest, "The request body isn't valid JSON.")
	}
	if strings.TrimSpace(in.Model) == "" {
		return serverError(http.StatusUnprocessableEntity, "The model field is required.")
	}
	base, ok := s.prism.cfg.Server.Models[in.Model]
	if !ok || base == nil {
		return serverError(http.StatusNotFound, fmt.Sprintf("The model %q doesn't exist.", in.Model))
	}
	messages, err := serverMessages(in.Messages)
	if err != nil {
		return serverError(http.StatusUnprocessableEntity, err.Error())
	}
	pending := base.WithMessages(append(base.Request().Messages, messages...)...)

	if in.Stream {
		return s.stream(r, pending, in.Model)
	}

	res, err := pending.AsText(r)
	if err != nil {
		r.Report(err)
		return serverError(http.StatusInternalServerError, clientError(err)["message"].(string))
	}
	prompt := res.Usage.PromptTokens + deref(res.Usage.CacheReadInputTokens) + deref(res.Usage.CacheWriteInputTokens)

	return web.JSON(map[string]any{
		"id":      res.Meta.ID,
		"object":  "chat.completion",
		"created": date.Now(r).Unix(),
		"model":   res.Meta.Model,
		"usage": map[string]any{
			"prompt_tokens":     prompt,
			"completion_tokens": res.Usage.CompletionTokens,
			"total_tokens":      prompt + res.Usage.CompletionTokens,
		},
		"choices": []any{map[string]any{
			"index":         0,
			"message":       map[string]any{"role": "assistant", "content": res.Text},
			"finish_reason": "stop",
		}},
	})
}

func (s *server) stream(r *web.Request, pending *PendingRequest, model string) *web.Response {
	return web.Stream(func(w io.Writer) error {
		for event, err := range pending.AsStream(r) {
			if err != nil {
				r.Report(err)
				payload, _ := json.Marshal(map[string]any{"error": map[string]any{"message": clientError(err)["message"]}})
				_, _ = fmt.Fprintf(w, "data: %s\n\n", payload)
				break
			}
			delta, ok := event.(TextDeltaEvent)
			if !ok {
				continue
			}
			payload, err := json.Marshal(map[string]any{
				"id":      delta.ID,
				"object":  "chat.completion.chunk",
				"created": delta.Timestamp,
				"model":   model,
				"choices": []any{map[string]any{
					"index": 0,
					"delta": map[string]any{"role": "assistant", "content": delta.Delta},
				}},
			})
			if err != nil {
				return err
			}
			if _, err := fmt.Fprintf(w, "data: %s\n\n", payload); err != nil {
				return err
			}
		}
		_, err := io.WriteString(w, "data: [DONE]\n\n")

		return err
	}).WithHeader("Content-Type", "text/event-stream").
		WithHeader("Cache-Control", "no-cache").
		WithHeader("X-Accel-Buffering", "no")
}

func (s *server) models(r *web.Request) *web.Response {
	names := make([]string, 0, len(s.prism.cfg.Server.Models))
	for name := range s.prism.cfg.Server.Models {
		names = append(names, name)
	}
	sort.Strings(names)
	data := make([]any, 0, len(names))
	for _, name := range names {
		data = append(data, map[string]any{"id": name, "object": "model", "owned_by": "prism"})
	}

	return web.JSON(map[string]any{"object": "list", "data": data})
}

// serverMessages maps OpenAI chat messages, whose content is a string or a
// list of text and image parts.
func serverMessages(in []serverMessage) ([]Message, error) {
	out := make([]Message, 0, len(in))
	for i, m := range in {
		text, media, err := serverContent(m.Content)
		if err != nil {
			return nil, fmt.Errorf("the content of message %d isn't text or a list of parts", i)
		}
		switch m.Role {
		case "system", "developer":
			out = append(out, SystemMessage{Content: text})
		case "user":
			out = append(out, UserMessage{Content: text, Media: media})
		case "assistant":
			out = append(out, AssistantMessage{Content: text})
		default:
			return nil, fmt.Errorf("the role %q of message %d isn't supported", m.Role, i)
		}
	}

	return out, nil
}

func serverContent(raw json.RawMessage) (string, []Media, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil, nil
	}
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return text, nil, nil
	}
	var parts []struct {
		Type     string `json:"type"`
		Text     string `json:"text"`
		ImageURL struct {
			URL string `json:"url"`
		} `json:"image_url"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", nil, err
	}
	var texts []string
	var media []Media
	for _, part := range parts {
		switch part.Type {
		case "text":
			texts = append(texts, part.Text)
		case "image_url":
			media = append(media, imageFromURL(part.ImageURL.URL))
		}
	}

	return strings.Join(texts, "\n"), media, nil
}

// imageFromURL reads a data: URL into an image, or keeps a remote URL.
func imageFromURL(url string) Media {
	if rest, ok := strings.CutPrefix(url, "data:"); ok {
		if meta, data, ok := strings.Cut(rest, ","); ok && strings.HasSuffix(meta, ";base64") {
			if m, err := MediaFromBase64(ImageMedia, data, strings.TrimSuffix(meta, ";base64")); err == nil {
				return m
			}
		}
	}

	return ImageURL(url)
}

func deref(n *int) int {
	if n == nil {
		return 0
	}

	return *n
}
