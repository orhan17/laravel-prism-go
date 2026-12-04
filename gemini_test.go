package prism_test

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"go.laravel.com/httpclienttest"

	prism "github.com/orhan17/laravel-prism-go"
)

const geminiURL = "generativelanguage.googleapis.com/v1beta/models/"

func TestGeminiGeneratesText(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond(geminiURL+"gemini-2.5-flash:generateContent", httpclienttest.Text(`{
		"candidates":[{"content":{"role":"model","parts":[{"text":"Thinking...","thought":true},{"text":"Hello"},{"text":" world"}]},"finishReason":"STOP"}],
		"usageMetadata":{"promptTokenCount":50,"cachedContentTokenCount":20,"toolUsePromptTokenCount":5,"candidatesTokenCount":10,"thoughtsTokenCount":7},
		"modelVersion":"gemini-2.5-flash","responseId":"resp-1"}`))

	res, err := prism.Text().Using(prism.Gemini, "gemini-2.5-flash").
		WithSystemPrompt("Be nice.").
		WithPrompt("Hi").
		WithMaxTokens(100).
		UsingTemperature(0.2).
		WithProviderOptions(map[string]any{
			"generationConfig": map[string]any{"thinkingConfig": map[string]any{"thinkingBudget": 512}},
			"safetySettings":   []any{map[string]any{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}},
		}).
		AsText(client.Context())
	noError(t, err)

	equal(t, "text", res.Text, "Hello world")
	equal(t, "thinking", res.AdditionalContent["thinking"], any("Thinking..."))
	equal(t, "prompt", res.Usage.PromptTokens, 35)
	equal(t, "cache reads", deref(res.Usage.CacheReadInputTokens), 20)
	equal(t, "completion", res.Usage.CompletionTokens, 17)
	equal(t, "thoughts", deref(res.Usage.ThoughtTokens), 7)
	equal(t, "id", res.Meta.ID, "resp-1")

	req := http.Sent()[0]
	equal(t, "key header", req.Header.Get("x-goog-api-key"), geminiKey)
	if strings.Contains(req.URL, geminiKey) {
		t.Error("the key is in the URL")
	}
	body := jsonBody(t, req)
	equal(t, "system", path(body, "systemInstruction", "parts", 0, "text"), any("Be nice."))
	equal(t, "user", path(body, "contents", 0, "parts", 0, "text"), any("Hi"))
	equal(t, "max tokens", path(body, "generationConfig", "maxOutputTokens"), any(100.0))
	equal(t, "temperature", path(body, "generationConfig", "temperature"), any(0.2))
	equal(t, "thinking config", path(body, "generationConfig", "thinkingConfig", "thinkingBudget"), any(512.0))
	equal(t, "safety", path(body, "safetySettings", 0, "threshold"), any("BLOCK_NONE"))
}

func TestGeminiRunsToolsAndReplaysParts(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond(geminiURL+"*", httpclienttest.NewSequence(
		httpclienttest.Text(`{"candidates":[{"content":{"parts":[
			{"functionCall":{"name":"lookup","args":{"id":7}},"thoughtSignature":"c2ln"}]},"finishReason":"STOP"}],
			"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":1}}`),
		httpclienttest.Text(`{"candidates":[{"content":{"parts":[{"text":"User 7 is Ada."}]},"finishReason":"STOP"}]}`),
	))
	lookup := prism.NewTool("lookup").For("Find a user").WithNumberParameter("id", "User ID").
		Using(func(_ context.Context, a prism.Arguments) (string, error) {
			if a.Int("id") != 7 {
				t.Errorf("id: %v", a["id"])
			}
			return "Ada", nil
		})

	res, err := prism.Text().Using(prism.Gemini, "gemini-3-pro").WithTools(lookup).WithToolChoice(prism.ToolChoiceAny).
		WithMaxSteps(2).WithPrompt("Who is 7?").AsText(client.Context())
	noError(t, err)

	equal(t, "text", res.Text, "User 7 is Ada.")
	equal(t, "first finish", res.Steps[0].FinishReason, prism.FinishToolCalls)
	equal(t, "call id", res.ToolCalls[0].ID, "gemini_call_0")

	first := sent(t, http, 0)
	equal(t, "declaration", path(first, "tools", 0, "functionDeclarations", 0, "name"), any("lookup"))
	equal(t, "schema", path(first, "tools", 0, "functionDeclarations", 0, "parametersJsonSchema", "properties", "id", "type"), any("number"))
	equal(t, "mode", path(first, "toolConfig", "functionCallingConfig", "mode"), any("ANY"))

	second := sent(t, http, 1)
	equal(t, "model role", path(second, "contents", 1, "role"), any("model"))
	equal(t, "signature replayed", path(second, "contents", 1, "parts", 0, "thoughtSignature"), any("c2ln"))
	equal(t, "response", path(second, "contents", 2, "parts", 0, "functionResponse", "response", "content"), any("Ada"))
}

func TestGeminiStructuredOutput(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond(geminiURL+"*", httpclienttest.Text(`{"candidates":[{"content":{"parts":[{"text":"{\"name\":\"Ada\"}"}]},"finishReason":"STOP"}]}`))

	type person struct {
		Name string `json:"name"`
	}
	got, _, err := prism.Generate[person](client.Context(), prism.Structured().Using(prism.Gemini, "gemini-2.5-flash").WithPrompt("Name?"))
	noError(t, err)
	equal(t, "name", got.Name, "Ada")
	body := sent(t, http, 0)
	equal(t, "mime", path(body, "generationConfig", "responseMimeType"), any("application/json"))
	equal(t, "schema", path(body, "generationConfig", "responseJsonSchema", "properties", "name", "type"), any("string"))
}

func TestGeminiStreams(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond(geminiURL+"gemini-2.5-flash:streamGenerateContent*", sse(
		`{"candidates":[{"content":{"parts":[{"text":"Hmm","thought":true}]}}],"responseId":"r1","modelVersion":"gemini-2.5-flash"}`,
		`{"candidates":[{"content":{"parts":[{"text":"Hel"}]}}]}`,
		`{"candidates":[{"content":{"parts":[{"text":"lo"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":4,"candidatesTokenCount":2}}`,
	))

	events, err := collect(t, client.Context(), prism.Text().Using(prism.Gemini, "gemini-2.5-flash").WithPrompt("Hi"))
	noError(t, err)
	equal(t, "text", text(events), "Hello")
	equal(t, "thinking", last[prism.ThinkingEvent](t, events).Delta, "Hmm")
	end := last[prism.StreamEndEvent](t, events)
	equal(t, "finish", end.FinishReason, prism.FinishStop)
	equal(t, "usage", end.Usage.PromptTokens, 4)
	if !strings.HasSuffix(http.Sent()[0].URL, "?alt=sse") {
		t.Errorf("url: %s", http.Sent()[0].URL)
	}
}

func TestGeminiStreamsToolCallsWithMergedReplay(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond(geminiURL+"*", httpclienttest.NewSequence(
		sse(`{"candidates":[{"content":{"parts":[{"text":"Look"}]}}]}`,
			`{"candidates":[{"content":{"parts":[{"text":"ing"}]}}]}`,
			`{"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc-1","name":"find","args":{}}}]},"finishReason":"STOP"}]}`),
		sse(`{"candidates":[{"content":{"parts":[{"text":"Found"}]},"finishReason":"STOP"}]}`),
	))
	find := prism.NewTool("find").Using(func(context.Context, prism.Arguments) (string, error) { return "it", nil })

	events, err := collect(t, client.Context(), prism.Text().Using(prism.Gemini, "g").WithTools(find).WithMaxSteps(2).WithPrompt("Find"))
	noError(t, err)
	equal(t, "call id", last[prism.ToolCallEvent](t, events).ToolCall.ID, "fc-1")
	equal(t, "text", text(events), "LookingFound")
	parts := path(sent(t, http, 1), "contents", 1, "parts")
	equal(t, "merged text", path(parts, 0, "text"), any("Looking"))
	equal(t, "call", path(parts, 1, "functionCall", "name"), any("find"))
}

func TestGeminiEmbeddings(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond(geminiURL+"text-embedding-004:batchEmbedContents", httpclienttest.Text(`{"embeddings":[{"values":[0.1,0.2]},{"values":[0.3]}]}`))

	res, err := prism.Embeddings().Using(prism.Gemini, "text-embedding-004").FromInputs("a", "b").
		WithProviderOptions(map[string]any{"taskType": "RETRIEVAL_DOCUMENT"}).AsEmbeddings(client.Context())
	noError(t, err)
	equal(t, "count", len(res.Embeddings), 2)
	equal(t, "value", res.Embeddings[1].Embedding[0], 0.3)
	body := sent(t, http, 0)
	equal(t, "model", path(body, "requests", 0, "model"), any("models/text-embedding-004"))
	equal(t, "text", path(body, "requests", 1, "content", "parts", 0, "text"), any("b"))
	equal(t, "task", path(body, "requests", 0, "taskType"), any("RETRIEVAL_DOCUMENT"))
}

func TestGeminiErrorsAndBlocks(t *testing.T) {
	client := newApp(t)
	fakeHTTP(client).Respond(geminiURL+"*", httpclienttest.NewSequence(
		httpclienttest.Text(`{"error":{"code":429,"message":"Quota exceeded","status":"RESOURCE_EXHAUSTED",
			"details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"30s"}]}}`).WithStatus(429),
		httpclienttest.Text(`{"error":{"code":400,"message":"API key not valid. key=`+geminiKey+`","status":"INVALID_ARGUMENT"}}`).WithStatus(400),
		httpclienttest.Text(`{"promptFeedback":{"blockReason":"SAFETY"}}`),
		httpclienttest.Text(`{"candidates":[{"content":{"parts":[]},"finishReason":"SAFETY"}]}`),
		httpclienttest.Text(`{"error":{"code":503,"message":"The model is overloaded.","status":"UNAVAILABLE"}}`).WithStatus(503),
	))
	req := prism.Text().Using(prism.Gemini, "gemini-2.5-flash").WithPrompt("Hi")

	_, err := req.AsText(client.Context())
	var limited *prism.RateLimitedError
	if !errors.As(err, &limited) || limited.RetryAfter != 30*time.Second {
		t.Fatalf("got %v, want a 30s rate limit", err)
	}

	_, err = req.AsText(client.Context())
	var failed *prism.ProviderError
	if !errors.As(err, &failed) || failed.Status != 400 || failed.Type != "INVALID_ARGUMENT" {
		t.Fatalf("got %v", err)
	}
	noKey(t, err)

	res, err := req.AsText(client.Context())
	noError(t, err)
	equal(t, "blocked", res.FinishReason, prism.FinishContentFilter)
	equal(t, "block reason", res.AdditionalContent["block_reason"], any("SAFETY"))

	res, err = req.AsText(client.Context())
	noError(t, err)
	equal(t, "safety", res.FinishReason, prism.FinishContentFilter)

	_, err = req.AsText(client.Context())
	if !errors.Is(err, prism.ErrOverloaded) {
		t.Errorf("got %v, want overloaded", err)
	}
}

func TestGeminiSendsMedia(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond(geminiURL+"*", httpclienttest.Text(`{"candidates":[]}`))

	_, err := prism.Text().Using(prism.Gemini, "g").
		WithPrompt("Describe", prism.Audio([]byte("ID3"), "audio/mpeg"), prism.VideoURL("https://youtu.be/x")).
		AsText(client.Context())
	noError(t, err)
	parts := path(sent(t, http, 0), "contents", 0, "parts")
	equal(t, "inline", path(parts, 1, "inlineData", "mimeType"), any("audio/mpeg"))
	equal(t, "data", path(parts, 1, "inlineData", "data"), any("SUQz"))
	equal(t, "file", path(parts, 2, "fileData", "fileUri"), any("https://youtu.be/x"))
}
