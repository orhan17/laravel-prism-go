package prism_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"strings"
	"testing"
	"time"

	laravel "go.laravel.com"
	"go.laravel.com/config"
	"go.laravel.com/httpclient"
	"go.laravel.com/httpclienttest"
	"go.laravel.com/laraveltest"

	prism "github.com/orhan17/laravel-prism-go"
)

func TestTheSettingsComeFromTheEnvironmentThenTheConfigureFunctions(t *testing.T) {
	client := newAppWith(t, map[string]string{
		"PRISM_REQUEST_TIMEOUT": "5",
		"OPENAI_URL":            "https://proxy.test/v1",
		"ANTHROPIC_API_VERSION": "2024-01-01",
	}, nil, func(cfg *prism.Config) {
		c := cfg.Providers[prism.Mistral]
		c.URL = "https://eu.mistral.test/v1"
		cfg.Providers[prism.Mistral] = c
	}, nil)

	p := prism.From(client.Context())
	cfg := p.Config()
	equal(t, "timeout", cfg.RequestTimeout, 5*time.Second)
	equal(t, "env URL", cfg.Providers[prism.OpenAI].URL, "https://proxy.test/v1")
	equal(t, "version", cfg.Providers[prism.Anthropic].Version, "2024-01-01")
	equal(t, "beta", strings.Join(cfg.Providers[prism.Anthropic].Beta, ","), "beta-one,beta-two")
	equal(t, "configured URL", cfg.Providers[prism.Mistral].URL, "https://eu.mistral.test/v1")
	equal(t, "gemini default", cfg.Providers[prism.Gemini].URL, "https://generativelanguage.googleapis.com/v1beta/models")
	equal(t, "server off", cfg.Server.Enabled, false)
	equal(t, "providers", len(p.Providers()), 12)
	equal(t, "sorted", p.Providers()[0], prism.Anthropic)

	// Changing the copy doesn't change the package.
	cfg.Providers[prism.OpenAI] = prism.ProviderConfig{}
	equal(t, "copy", p.Config().Providers[prism.OpenAI].URL, "https://proxy.test/v1")

	defaults := prism.ReadConfig(config.NewEnv(map[string]string{}))
	equal(t, "default timeout", defaults.RequestTimeout, 30*time.Second)
	equal(t, "default version", defaults.Providers[prism.Anthropic].Version, "2023-06-01")
	equal(t, "no openrouter headers", len(defaults.Providers[prism.OpenRouter].Headers), 0)
	equal(t, "ollama", defaults.Providers[prism.Ollama].URL, "http://localhost:11434")
}

func TestTheKeysNeverPrint(t *testing.T) {
	client := newApp(t)
	cfg := prism.From(client.Context()).Config()

	var logs bytes.Buffer
	logger := slog.New(slog.NewJSONHandler(&logs, nil))
	logger.Info("config", "openai", cfg.Providers[prism.OpenAI], "key", cfg.Providers[prism.OpenAI].APIKey)
	slog.New(slog.NewTextHandler(&logs, nil)).Info("config", "key", cfg.Providers[prism.Groq].APIKey)

	for _, out := range []string{
		fmt.Sprintf("%v %+v %#v %s", cfg, cfg, cfg, cfg.Providers[prism.OpenAI].APIKey),
		logs.String(),
	} {
		for _, key := range []string{openAIKey, anthropicKey, geminiKey, groqKey} {
			if strings.Contains(out, key) {
				t.Errorf("a key printed: %s", out)
			}
		}
		if !strings.Contains(out, "[redacted]") {
			t.Errorf("no redaction marker in %s", out)
		}
	}
	equal(t, "unset key prints empty", prism.Secret("").String(), "")
}

func TestInvalidSettingsStopTheApplication(t *testing.T) {
	for name, tc := range map[string]struct {
		env       map[string]string
		configure func(cfg *prism.Config)
		want      string
	}{
		"zero timeout":     {env: map[string]string{"PRISM_REQUEST_TIMEOUT": "0"}, want: "timeout must be positive"},
		"negative timeout": {configure: func(cfg *prism.Config) { cfg.RequestTimeout = -time.Second }, want: "timeout must be positive"},
		"nil server model": {configure: func(cfg *prism.Config) {
			cfg.Server.Models = map[string]*prism.PendingRequest{"x": nil}
		}, want: `server model "x" is nil`},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := laravel.New(laravel.Options{
				Config:   laraveltest.Config(),
				Env:      config.NewEnv(tc.env),
				Packages: []laravel.Package{prism.New(tc.configure)},
			})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("got %v, want %q", err, tc.want)
			}
		})
	}
}

func TestAMissingKeyFailsBeforeAnyRequest(t *testing.T) {
	client := newAppWith(t, map[string]string{"OPENAI_API_KEY": " "}, nil)
	http := fakeHTTP(client)
	req := prism.Text().Using(prism.OpenAI, "gpt-4o").WithPrompt("Hi")

	_, err := req.AsText(client.Context())
	if !errors.Is(err, prism.ErrMissingAPIKey) || !strings.Contains(err.Error(), "OPENAI_API_KEY") {
		t.Errorf("text: got %v", err)
	}
	_, err = collect(t, client.Context(), req)
	if !errors.Is(err, prism.ErrMissingAPIKey) {
		t.Errorf("stream: got %v", err)
	}
	_, err = prism.Embeddings().Using(prism.OpenAI, "e").FromInput("x").AsEmbeddings(client.Context())
	if !errors.Is(err, prism.ErrMissingAPIKey) {
		t.Errorf("embeddings: got %v", err)
	}
	http.AssertNothingSent()

	// A per-request key is enough.
	http.Respond("api.openai.com/*", httpclienttest.Text(`{"status":"completed","output":[]}`))
	_, err = req.UsingProviderConfig(prism.ProviderConfig{APIKey: "sk-request"}).AsText(client.Context())
	noError(t, err)
	equal(t, "auth", http.Sent()[0].Header.Get("Authorization"), "Bearer sk-request")
}

func TestRequestsWithoutTheApplicationOrAProviderFail(t *testing.T) {
	var none context.Context
	schema := prism.ObjectSchema("x", "", nil)
	for _, ctx := range []context.Context{context.Background(), none} {
		_, err := prism.Text().Using(prism.OpenAI, "m").AsText(ctx)
		if !errors.Is(err, prism.ErrNotInstalled) {
			t.Errorf("text: got %v", err)
		}
		_, err = prism.Structured().Using(prism.OpenAI, "m").WithSchema(schema).AsStructured(ctx)
		if !errors.Is(err, prism.ErrNotInstalled) {
			t.Errorf("structured: got %v", err)
		}
		_, err = collect(t, ctx, prism.Text().Using(prism.OpenAI, "m"))
		if !errors.Is(err, prism.ErrNotInstalled) {
			t.Errorf("stream: got %v", err)
		}
		_, err = prism.Embeddings().Using(prism.OpenAI, "m").FromInput("x").AsEmbeddings(ctx)
		if !errors.Is(err, prism.ErrNotInstalled) {
			t.Errorf("embeddings: got %v", err)
		}
	}

	client := newApp(t)
	fakeHTTP(client)
	ctx := client.Context()
	if _, err := prism.Text().WithPrompt("x").AsText(ctx); !errors.Is(err, prism.ErrNoProvider) {
		t.Errorf("no provider: got %v", err)
	}
	if _, err := prism.Text().Using("cohere", "x").AsText(ctx); !errors.Is(err, prism.ErrUnknownProvider) {
		t.Errorf("unknown: got %v", err)
	}
	if _, err := prism.Structured().Using(prism.OpenAI, "m").AsStructured(ctx); !errors.Is(err, prism.ErrNoSchema) {
		t.Errorf("no schema: got %v", err)
	}
	if _, err := prism.Embeddings().Using(prism.OpenAI, "m").AsEmbeddings(ctx); !errors.Is(err, prism.ErrNoInput) {
		t.Errorf("no input: got %v", err)
	}
	if _, err := prism.Embeddings().Using(prism.OpenAI, "m").FromFile("missing.txt").FromInput("x").AsEmbeddings(ctx); err == nil {
		t.Error("a missing file didn't fail")
	}
	var nilRequest *prism.PendingEmbeddings
	if _, err := nilRequest.AsEmbeddings(ctx); !errors.Is(err, prism.ErrNoInput) {
		t.Errorf("nil request: got %v", err)
	}
}

func TestAPerRequestConfigOverridesTheProvidersSettings(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("proxy.test/v1/responses", httpclienttest.Text(`{"status":"completed","output":[]}`))

	_, err := prism.Text().Using(prism.OpenAI, "gpt-4o", prism.ProviderConfig{
		APIKey:  "sk-other",
		URL:     "https://proxy.test/v1/",
		Headers: map[string]string{"X-Team": "search"},
	}).WithPrompt("Hi").AsText(client.Context())
	noError(t, err)

	req := http.Sent()[0]
	equal(t, "key", req.Header.Get("Authorization"), "Bearer sk-other")
	equal(t, "no organization at another URL", req.Header.Get("OpenAI-Organization"), "")
	equal(t, "header", req.Header.Get("X-Team"), "search")
}

func TestBuildersAreImmutable(t *testing.T) {
	base := prism.Text().Using(prism.OpenAI, "gpt-4o").WithSystemPrompt("Base.").
		WithProviderOptions(map[string]any{"a": 1}).WithMaxTokens(10)
	first := base.WithSystemPrompt("First.").WithPrompt("one").WithProviderOptions(map[string]any{"b": 2})
	second := base.WithSystemPrompts("Only.").WithPrompt("two").UsingTemperature(0.2).UsingTopK(3)

	equal(t, "base prompts", strings.Join(base.Request().SystemPrompts, "|"), "Base.")
	equal(t, "first prompts", strings.Join(first.Request().SystemPrompts, "|"), "Base.|First.")
	equal(t, "second prompts", strings.Join(second.Request().SystemPrompts, "|"), "Only.")
	equal(t, "base prompt", base.Request().Prompt, "")
	equal(t, "base options", len(base.Request().ProviderOptions), 1)
	equal(t, "merged options", len(first.Request().ProviderOptions), 2)
	equal(t, "max tokens", second.Request().MaxTokens, 10)
	equal(t, "temperature", *second.Request().Temperature, 0.2)
	if base.Request().Temperature != nil {
		t.Error("temperature reached the base")
	}

	// Changing a returned request doesn't reach the builder.
	got := first.Request()
	got.SystemPrompts[0] = "changed"
	got.ProviderOptions["c"] = 3
	equal(t, "snapshot", first.Request().SystemPrompts[0], "Base.")
	equal(t, "snapshot options", len(first.Request().ProviderOptions), 2)

	when := base.WhenProvider(prism.OpenAI, func(p *prism.PendingRequest) *prism.PendingRequest { return p.WithMaxTokens(99) }).
		WhenProvider(prism.Anthropic, func(p *prism.PendingRequest) *prism.PendingRequest { return p.WithMaxTokens(1) }).
		WhenProvider(prism.OpenAI, nil)
	equal(t, "when provider", when.Request().MaxTokens, 99)

	var none *prism.PendingRequest
	equal(t, "nil builder", none.WithPrompt("x").Request().Prompt, "x")
	equal(t, "nil tools skipped", len(base.WithTools(nil, prism.NewTool("a")).Request().Tools), 1)
	equal(t, "steps", base.WithMaxSteps(0).Request().MaxSteps, 1)
	equal(t, "retry", base.WithClientRetry(2, time.Millisecond).Request().Retry.Times, 2)
	equal(t, "timeout", base.WithClientTimeout(time.Second).Request().Timeout, time.Second)
}

func TestConnectionFailuresAndRetries(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		httpclienttest.FailedConnection(),
		httpclienttest.Text(`{"error":{"message":"busy"}}`).WithStatus(503),
		httpclienttest.Text(`{"error":{"message":"busy"}}`).WithStatus(503),
		httpclienttest.Text(`{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`),
		httpclienttest.Text(`{"error":{"message":"bad","type":"invalid_request_error"}}`).WithStatus(400),
	))
	req := prism.Text().Using(prism.Groq, "m").WithPrompt("Hi")

	_, err := req.AsText(client.Context())
	var conn *httpclient.ConnectionError
	if !errors.As(err, &conn) {
		t.Errorf("got %v, want a connection error", err)
	}
	noKey(t, err)

	res, err := req.WithClientRetry(3).AsText(client.Context())
	noError(t, err)
	equal(t, "retried", res.Text, "ok")
	http.AssertSentCount(4)

	_, err = req.WithClientRetry(3).AsText(client.Context())
	var provider *prism.ProviderError
	if !errors.As(err, &provider) || provider.Status != 400 || provider.Type != "invalid_request_error" {
		t.Errorf("got %v, want the 400", err)
	}
	http.AssertSentCount(5)
}

func TestProviderErrorsAreTyped(t *testing.T) {
	client := newApp(t)
	fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		httpclienttest.Text(`{"error":{"message":"Rate limit reached","type":"tokens"}}`).WithStatus(429).
			WithHeader("Retry-After", "12").WithHeader("x-ratelimit-remaining-requests", "0"),
		httpclienttest.Text(`{"error":{"message":"Too big"}}`).WithStatus(413),
		httpclienttest.Text(`overloaded`).WithStatus(529),
		httpclienttest.Text(`{"error":{"message":"Invalid key `+groqKey+` and gsk_ab****cd"}}`).WithStatus(401),
	))
	req := prism.Text().Using(prism.Groq, "m").WithPrompt("Hi")

	_, err := req.AsText(client.Context())
	var limited *prism.RateLimitedError
	if !errors.As(err, &limited) || limited.RetryAfter != 12*time.Second || !errors.Is(err, prism.ErrRateLimited) {
		t.Fatalf("got %v, want rate limited", err)
	}
	equal(t, "limit name", limited.RateLimits[0].Name, "requests")
	equal(t, "remaining", deref(limited.RateLimits[0].Remaining), 0)
	equal(t, "message", strings.Contains(err.Error(), "Rate limit reached"), true)

	_, err = req.AsText(client.Context())
	if !errors.Is(err, prism.ErrRequestTooLarge) {
		t.Errorf("got %v, want too large", err)
	}
	_, err = req.AsText(client.Context())
	if !errors.Is(err, prism.ErrOverloaded) {
		t.Errorf("got %v, want overloaded", err)
	}
	_, err = req.AsText(client.Context())
	var provider *prism.ProviderError
	if !errors.As(err, &provider) || provider.Status != 401 {
		t.Fatalf("got %v", err)
	}
	noKey(t, err)
	if strings.Contains(err.Error(), "gsk_ab****cd") {
		t.Errorf("a masked key leaked: %v", err)
	}
}

func TestMessagesRoundTripThroughJSON(t *testing.T) {
	in := []prism.Message{
		prism.System("Be brief."),
		prism.User("Look", prism.ImageURL("https://example.com/a.png"), prism.DocumentText("Notes", "notes")),
		prism.AssistantMessage{Content: "Calling.", ToolCalls: []prism.ToolCall{{ID: "c1", Name: "add", Arguments: `{"a":1}`}},
			AdditionalContent: map[string]any{"thinking": "hm"}},
		prism.ToolResultMessage{ToolResults: []prism.ToolResult{{ToolCallID: "c1", ToolName: "add", Result: "2"}}},
		nil,
	}
	data, err := prism.MarshalMessages(in)
	noError(t, err)
	out, err := prism.UnmarshalMessages(data)
	noError(t, err)

	equal(t, "count", len(out), 4)
	equal(t, "system", out[0].(prism.SystemMessage).Content, "Be brief.")
	user := out[1].(prism.UserMessage)
	equal(t, "media", len(user.Media), 2)
	equal(t, "media url", user.Media[0].URL, "https://example.com/a.png")
	equal(t, "document", string(user.Media[1].Data), "Notes")
	assistant := out[2].(prism.AssistantMessage)
	equal(t, "call", assistant.ToolCalls[0].Args().Int("a"), 1)
	equal(t, "thinking", assistant.AdditionalContent["thinking"], any("hm"))
	equal(t, "result", out[3].(prism.ToolResultMessage).ToolResults[0].Result, "2")

	if _, err := prism.UnmarshalMessages([]byte(`[{"role":"robot"}]`)); err == nil {
		t.Error("an unknown role decoded")
	}
	if _, err := prism.UnmarshalMessages([]byte(`{`)); err == nil {
		t.Error("broken JSON decoded")
	}
	empty, err := prism.UnmarshalMessages([]byte(`null`))
	noError(t, err)
	equal(t, "null", len(empty), 0)
}

func TestMediaHelpers(t *testing.T) {
	m, err := prism.MediaFromBase64(prism.ImageMedia, "iVBORw0KGgo=", "image/png; charset=binary")
	noError(t, err)
	equal(t, "mime", m.MimeType, "image/png")
	equal(t, "data", len(m.Data), 8)
	if _, err := prism.MediaFromBase64(prism.ImageMedia, "%%%", ""); err == nil {
		t.Error("bad base64 decoded")
	}

	detected := prism.Image([]byte("\x89PNG\r\n\x1a\n"), "")
	equal(t, "detected", detected.MimeType, "image/png")

	path := t.TempDir() + "/doc.pdf"
	if err := os.WriteFile(path, []byte("%PDF-1.4"), 0o600); err != nil {
		t.Fatal(err)
	}
	doc, err := prism.MediaFromPath(prism.DocumentMedia, path)
	noError(t, err)
	equal(t, "pdf", doc.MimeType, "application/pdf")
	if _, err := prism.MediaFromPath(prism.DocumentMedia, path+".missing"); err == nil {
		t.Error("a missing file loaded")
	}
}
