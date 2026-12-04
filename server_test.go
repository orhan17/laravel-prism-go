package prism_test

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"go.laravel.com/httpclienttest"
	"go.laravel.com/laraveltest"
	"go.laravel.com/web"

	prism "github.com/orhan17/laravel-prism-go"
)

const chatPath = "/prism/openai/v1/chat/completions"

func serverApp(t *testing.T, configure ...func(cfg *prism.Config)) *laraveltest.Client {
	t.Helper()
	models := func(cfg *prism.Config) {
		cfg.Server.Models = map[string]*prism.PendingRequest{
			"support": prism.Text().Using(prism.Groq, "llama").WithSystemPrompt("Be kind.").
				WithMessages(prism.User("Earlier question")),
			"writer": prism.Text().Using(prism.Groq, "llama"),
		}
	}

	return newAppWith(t, map[string]string{"PRISM_SERVER_ENABLED": "true"}, nil, append([]func(*prism.Config){models}, configure...)...)
}

func TestTheServerAnswersOpenAIClients(t *testing.T) {
	client := serverApp(t)
	fake := fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		httpclienttest.Text(`{"id":"chatcmpl-9","model":"llama","choices":[{"message":{"content":"Hello!"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":10,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":4}}}`),
		groqStream(),
		httpclienttest.Text(`{}`).WithStatus(429),
		httpclienttest.Text(`{}`).WithStatus(500),
	))

	res := client.PostJSON(chatPath, map[string]any{
		"model": "support",
		"messages": []any{
			map[string]any{"role": "developer", "content": "Answer in English."},
			map[string]any{"role": "assistant", "content": nil},
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "text", "text": "What is"},
				map[string]any{"type": "text", "text": "this?"},
				map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,iVBORw0KGgo="}},
				map[string]any{"type": "image_url", "image_url": map[string]any{"url": "https://example.com/a.png"}},
			}},
		},
	})
	equal(t, "status", res.Status, http.StatusOK)
	var body map[string]any
	noError(t, json.Unmarshal([]byte(res.Body), &body))
	equal(t, "object", body["object"], any("chat.completion"))
	equal(t, "id", body["id"], any("chatcmpl-9"))
	equal(t, "content", path(body, "choices", 0, "message", "content"), any("Hello!"))
	equal(t, "prompt with cache", path(body, "usage", "prompt_tokens"), any(10.0))
	equal(t, "total", path(body, "usage", "total_tokens"), any(12.0))

	sentBody := sent(t, fake, 0)
	equal(t, "system", path(sentBody, "messages", 0, "content"), any("Be kind."))
	equal(t, "template message", path(sentBody, "messages", 1, "content"), any("Earlier question"))
	equal(t, "developer", path(sentBody, "messages", 2, "role"), any("system"))
	equal(t, "text parts", path(sentBody, "messages", 4, "content", 0, "text"), any("What is\nthis?"))
	equal(t, "data image", path(sentBody, "messages", 4, "content", 1, "image_url", "url"), any("data:image/png;base64,iVBORw0KGgo="))
	equal(t, "remote image", path(sentBody, "messages", 4, "content", 2, "image_url", "url"), any("https://example.com/a.png"))

	res = client.PostJSON(chatPath, map[string]any{"model": "writer", "stream": true, "messages": []any{map[string]any{"role": "user", "content": "Hi"}}})
	equal(t, "stream type", strings.HasPrefix(res.Header.Get("Content-Type"), "text/event-stream"), true)
	if !strings.Contains(res.Body, `"object":"chat.completion.chunk"`) || !strings.Contains(res.Body, `"content":"lo"`) ||
		!strings.HasSuffix(res.Body, "data: [DONE]\n\n") || strings.Contains(res.Body, "Hmm") {
		t.Errorf("stream body:\n%s", res.Body)
	}

	res = client.PostJSON(chatPath, map[string]any{"model": "writer", "stream": true, "messages": []any{}})
	if !strings.Contains(res.Body, "rate limiting") || !strings.HasSuffix(res.Body, "data: [DONE]\n\n") {
		t.Errorf("stream error body:\n%s", res.Body)
	}
	client.AssertReported(prism.ErrRateLimited)

	res = client.PostJSON(chatPath, map[string]any{"model": "writer", "messages": []any{}})
	equal(t, "provider failure", res.Status, http.StatusInternalServerError)
	equal(t, "generic", strings.Contains(res.Body, "The AI provider couldn't answer."), true)
}

func TestTheServerRejectsBadRequests(t *testing.T) {
	client := serverApp(t)
	fake := fakeHTTP(client)

	for _, tc := range []struct {
		body   string
		status int
		want   string
	}{
		// Laravel Go rejects a broken JSON body before the handler runs.
		{`{`, http.StatusBadRequest, "Bad Request"},
		{`{"messages":[]}`, http.StatusUnprocessableEntity, "model field is required"},
		{`{"model":"gpt-5"}`, http.StatusNotFound, `The model \"gpt-5\" doesn't exist.`},
		{`{"model":"writer","messages":[{"role":"tool","content":"x"}]}`, http.StatusUnprocessableEntity, `role \"tool\"`},
		{`{"model":"writer","messages":[{"role":"user","content":42}]}`, http.StatusUnprocessableEntity, "message 0"},
	} {
		res := client.PostBody(chatPath, "application/json", []byte(tc.body))
		equal(t, tc.body, res.Status, tc.status)
		if !strings.Contains(res.Body, tc.want) {
			t.Errorf("%s: got %s, want %q", tc.body, res.Body, tc.want)
		}
	}
	fake.AssertNothingSent()

	res := client.Get("/prism/openai/v1/models")
	var models struct {
		Data []struct{ ID string } `json:"data"`
	}
	noError(t, json.Unmarshal([]byte(res.Body), &models))
	equal(t, "models", len(models.Data), 2)
	equal(t, "sorted", models.Data[0].ID, "support")
	equal(t, "named route", strings.HasSuffix(client.Route("prism.server.chat"), chatPath), true)
}

func TestTheServerIsOffByDefaultAndTakesMiddleware(t *testing.T) {
	client := newApp(t)
	equal(t, "off", client.Get("/prism/openai/v1/models").Status, http.StatusNotFound)

	guard := web.MiddlewareFunc(func(r *web.Request, next web.Next) *web.Response {
		if r.Header.Get("Authorization") != "Bearer team" {
			return web.JSON(map[string]any{"error": "unauthorized"}).WithStatus(http.StatusUnauthorized)
		}
		return next(r)
	})
	client = serverApp(t, func(cfg *prism.Config) {
		cfg.Server.Prefix = "/ai"
		cfg.Server.Middleware = []web.Middleware{guard}
	})
	equal(t, "guarded", client.Get("/ai/models").Status, http.StatusUnauthorized)
	equal(t, "allowed", client.WithToken("team").Get("/ai/models").Status, http.StatusOK)
}
