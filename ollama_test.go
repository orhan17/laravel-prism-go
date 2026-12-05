package prism_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	"go.laravel.com/httpclienttest"

	prism "github.com/orhan17/laravel-prism-go"
)

func TestOllamaGeneratesText(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("localhost:11434/api/chat", httpclienttest.Text(`{
		"model":"llama3.2","created_at":"2026-12-04T10:00:00Z",
		"message":{"role":"assistant","content":"Hi!","thinking":"Greeting."},
		"done":true,"done_reason":"stop","prompt_eval_count":11,"eval_count":3}`))

	res, err := prism.Text().Using(prism.Ollama, "llama3.2").WithSystemPrompt("Short.").
		WithPrompt("Hello", prism.Image([]byte("\xff\xd8\xff"), "image/jpeg")).
		UsingTopP(0.5).
		WithProviderOptions(map[string]any{"keep_alive": "5m", "options": map[string]any{"num_ctx": 4096}}).
		AsText(client.Context())
	noError(t, err)

	equal(t, "text", res.Text, "Hi!")
	equal(t, "thinking", res.AdditionalContent["thinking"], any("Greeting."))
	equal(t, "usage", res.Usage.PromptTokens+res.Usage.CompletionTokens, 14)
	equal(t, "model", res.Meta.Model, "llama3.2")

	req := http.Sent()[0]
	equal(t, "no auth", req.Header.Get("Authorization"), "")
	body := jsonBody(t, req)
	equal(t, "stream", body["stream"], any(false))
	equal(t, "num predict", path(body, "options", "num_predict"), any(2048.0))
	equal(t, "num ctx", path(body, "options", "num_ctx"), any(4096.0))
	equal(t, "top p", path(body, "options", "top_p"), any(0.5))
	equal(t, "keep alive", body["keep_alive"], any("5m"))
	equal(t, "image", path(body, "messages", 1, "images", 0), any("/9j/"))
	if _, ok := body["options"].(map[string]any)["options"]; ok {
		t.Error("options nested")
	}
}

func TestOllamaToolsStructuredAndEmbeddings(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).
		Respond("localhost:11434/api/chat", httpclienttest.NewSequence(
			httpclienttest.Text(`{"model":"qwen3","message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"time","arguments":{"zone":"UTC"}}}]},"done":true,"done_reason":"stop"}`),
			httpclienttest.Text(`{"model":"qwen3","message":{"role":"assistant","content":"Noon."},"done":true,"done_reason":"stop"}`),
			httpclienttest.Text(`{"model":"qwen3","message":{"content":"{\"answer\":42}"},"done":true,"done_reason":"stop"}`),
			httpclienttest.Text(`{"model":"qwen3","message":{"content":"cut"},"done":true,"done_reason":"length"}`),
		)).
		Respond("localhost:11434/api/embed", httpclienttest.Text(`{"model":"nomic","embeddings":[[0.5,0.25]],"prompt_eval_count":3}`))

	clock := prism.NewTool("time").WithStringParameter("zone", "").Using(func(_ context.Context, a prism.Arguments) (string, error) {
		return "12:00 " + a.String("zone"), nil
	})
	res, err := prism.Text().Using(prism.Ollama, "qwen3").WithTools(clock).WithMaxSteps(2).WithPrompt("Time?").AsText(client.Context())
	noError(t, err)
	equal(t, "text", res.Text, "Noon.")
	second := sent(t, http, 1)
	equal(t, "tool call", path(second, "messages", 1, "tool_calls", 0, "function", "arguments", "zone"), any("UTC"))
	equal(t, "tool result", path(second, "messages", 2, "role"), any("tool"))
	equal(t, "tool name", path(second, "messages", 2, "tool_name"), any("time"))
	equal(t, "result", path(second, "messages", 2, "content"), any("12:00 UTC"))

	schema := prism.ObjectSchema("out", "", []*prism.Schema{prism.IntegerSchema("answer", "")}, "answer")
	structured, err := prism.Structured().Using(prism.Ollama, "qwen3").WithSchema(schema).WithPrompt("?").AsStructured(client.Context())
	noError(t, err)
	equal(t, "answer", structured.Structured["answer"], any(42.0))
	equal(t, "format", path(sent(t, http, 2), "format", "properties", "answer", "type"), any("integer"))

	cut, err := prism.Text().Using(prism.Ollama, "qwen3").WithPrompt("?").AsText(client.Context())
	noError(t, err)
	equal(t, "length", cut.FinishReason, prism.FinishLength)

	emb, err := prism.Embeddings().Using(prism.Ollama, "nomic").FromInput("x").AsEmbeddings(client.Context())
	noError(t, err)
	equal(t, "embedding", emb.Embeddings[0].Embedding[1], 0.25)
	equal(t, "tokens", emb.Usage.Tokens, 3)
}

func TestOllamaStreamsNewlineDelimitedJSON(t *testing.T) {
	client := newApp(t)
	fakeHTTP(client).Respond("localhost:11434/api/chat", httpclienttest.NewSequence(
		httpclienttest.Text(strings.Join([]string{
			`{"model":"llama3.2","message":{"content":"","thinking":"Hmm"},"done":false}`,
			`{"model":"llama3.2","message":{"content":"Hel"},"done":false}`,
			``,
			`{"model":"llama3.2","message":{"content":"lo"},"done":false}`,
			`{"model":"llama3.2","message":{"content":""},"done":true,"done_reason":"stop","prompt_eval_count":5,"eval_count":2}`,
		}, "\n")+"\n").WithHeader("Content-Type", "application/x-ndjson"),
		httpclienttest.Text(`{"message":{"content":"Par"},"done":false}`+"\n"+`{"error":"model crashed"}`),
		httpclienttest.Text(`{"message":{"content":"cut"},"done":false}`),
		httpclienttest.Text(`not json`),
	))

	events, err := collect(t, client.Context(), prism.Text().Using(prism.Ollama, "llama3.2").WithPrompt("Hi"))
	noError(t, err)
	equal(t, "text", text(events), "Hello")
	equal(t, "order", strings.Join(types(events), ","),
		"stream_start,step_start,thinking_start,thinking_delta,thinking_complete,text_start,text_delta,text_delta,text_complete,step_finish,stream_end")
	equal(t, "usage", last[prism.StreamEndEvent](t, events).Usage.CompletionTokens, 2)

	events, err = collect(t, client.Context(), prism.Text().Using(prism.Ollama, "llama3.2").WithPrompt("Hi"))
	noError(t, err)
	equal(t, "error", last[prism.ErrorEvent](t, events).Message, "model crashed")
	equal(t, "finish", last[prism.StreamEndEvent](t, events).FinishReason, prism.FinishError)

	_, err = collect(t, client.Context(), prism.Text().Using(prism.Ollama, "llama3.2").WithPrompt("Hi"))
	if !errors.Is(err, prism.ErrIncompleteStream) {
		t.Errorf("a stream closed early = %v, want ErrIncompleteStream", err)
	}

	_, err = collect(t, client.Context(), prism.Text().Using(prism.Ollama, "llama3.2").WithPrompt("Hi"))
	if err == nil {
		t.Error("a broken line didn't fail the stream")
	}
}

func TestOllamaSendsAKeyWhenSet(t *testing.T) {
	client := newAppWith(t, map[string]string{"OLLAMA_API_KEY": "ollama-cloud", "OLLAMA_URL": "https://ollama.com"}, nil)
	http := fakeHTTP(client).Respond("ollama.com/api/chat", httpclienttest.Text(`{"message":{"content":"ok"},"done":true}`))

	_, err := prism.Text().Using(prism.Ollama, "gpt-oss:120b").WithPrompt("Hi").AsText(client.Context())
	noError(t, err)
	equal(t, "auth", http.Sent()[0].Header.Get("Authorization"), "Bearer ollama-cloud")
}
