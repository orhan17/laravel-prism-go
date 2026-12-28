# Prism for Laravel Go

A port of [prism-php/prism](https://github.com/prism-php/prism) to [Laravel Go](https://laravel.com/go): one API for text, structured output, tools, streaming and embeddings across LLM providers.

- OpenAI (Responses API), Anthropic, Gemini and Ollama, plus Mistral, Groq, xAI, DeepSeek, OpenRouter, Perplexity, Z.ai and Voyage AI
- Text generation with system prompts, message history, images and documents, temperature, top p and max tokens
- Tools with the multi-step loop: the package runs the tools the model calls and sends back the results
- Structured output into a Go struct, with a JSON Schema built from the struct's fields
- Streaming as Prism's events, as server-sent events, in the Vercel AI SDK protocol, or over WebSockets
- Embeddings, and an embedder for Laravel Go's semantic search
- Usage, finish reasons, rate limits, and provider errors as typed Go errors
- A fake for tests, like `Prism::fake()`, and the Prism Server for OpenAI-compatible clients

> **Status:** early release (`v0.x`). The API may change before `v1.0.0`; breaking changes will be listed in the release notes.

## Do you need this package?

Laravel Go has an [AI SDK](https://laravel.com/go/docs/ai) of its own, with agents, stored conversations, tool approvals, failover, images and audio, which this package doesn't have. **For a new application, start with that.** This package is for:

- **Applications that move from Prism.** The requests, stream events and test fake follow Prism's.
- **The [Prism Server](#the-prism-server)**, which offers your prompts to OpenAI-compatible clients such as Open WebUI.
- **More providers by name**, such as Mistral, Groq, DeepSeek, OpenRouter, Perplexity, Z.ai and Voyage AI. The AI SDK reaches OpenAI-compatible ones through `ai.OpenAICompatible`, with their URL.

## Installation

```shell
go get github.com/orhan17/laravel-prism-go
```

List the package in `bootstrap/app.go`:

```go
import prism "github.com/orhan17/laravel-prism-go"

Packages: []laravel.Package{prism.New()},
```

Set the keys of the providers you use in `.env`, such as `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. See [Configuration](#configuration).

## Usage

Requests are built with immutable builders and sent with a terminal method that takes the context: the `*web.Request` in a handler, or a job's `ctx`.

### Text

```go
res, err := prism.Text().
	Using(prism.Anthropic, "claude-sonnet-4-5").
	WithSystemPrompt("You are a helpful assistant.").
	WithPrompt("Tell me a short story about a brave knight.").
	WithMaxTokens(500).
	UsingTemperature(0.7).
	AsText(r)
if err != nil {
	return web.Fail(err)
}

fmt.Println(res.Text, res.FinishReason, res.Usage.PromptTokens, res.Usage.CompletionTokens)
```

`WithMessages` continues a conversation, and `WithPrompt` takes images and documents:

```go
prism.Text().Using(prism.OpenAI, "gpt-4o").WithMessages(
	prism.User("What's in this picture?", prism.ImageURL("https://example.com/cat.png")),
	prism.Assistant("A cat."),
	prism.User("What color is it?"),
)
```

`prism.Image`, `prism.Document`, `prism.DocumentText`, `prism.Audio`, `prism.Video`, `prism.MediaFromPath` and `prism.MediaFromBase64` build the other kinds. `prism.MarshalMessages` and `prism.UnmarshalMessages` store a conversation as JSON.

Not every provider fetches a URL itself. Gemini reads only YouTube videos, files from its Files API and `gs://` objects, and Ollama reads none, so they return `prism.ErrUnsupported` for any other URL before sending the request: download the file and pass its bytes instead.

A builder can be a template that many requests start from, since each method returns a copy:

```go
var support = prism.Text().Using(prism.OpenAI, "gpt-4o").WithSystemPrompt("You answer support questions.")

res, err := support.WithPrompt(question).AsText(r)
```

Provider-specific fields go in `WithProviderOptions`, which merges them into the body of the provider's request. `WhenProvider` applies a change only for one provider:

```go
prism.Text().Using(provider, model).
	WhenProvider(prism.Anthropic, func(p *prism.PendingRequest) *prism.PendingRequest {
		return p.WithProviderOptions(map[string]any{"thinking": map[string]any{"type": "enabled", "budget_tokens": 2048}})
	})
```

`Using` and `UsingProviderConfig` take a `prism.ProviderConfig` that overrides the configured key, URL or headers for one request, such as a customer's own API key. An override with a different URL starts without the configured key, organization, project and headers, so another endpoint never receives your credentials: give it its own `APIKey`, or the request fails with `prism.ErrMissingAPIKey`.

### Tools

```go
weather := prism.NewTool("weather").
	For("Get the current weather for a city").
	WithStringParameter("city", "The city name").
	Using(func(ctx context.Context, args prism.Arguments) (string, error) {
		return fmt.Sprintf("It's 20°C and sunny in %s.", args.String("city")), nil
	})

res, err := prism.Text().
	Using(prism.OpenAI, "gpt-4o").
	WithTools(weather).
	WithMaxSteps(3).
	WithPrompt("What's the weather like in Baku?").
	AsText(r)
```

Each step is a round trip: the model calls tools, the package runs them and sends back the results, and the model answers. A request with tools needs at least 2 steps. `res.Steps`, `res.ToolCalls` and `res.ToolResults` show what happened.

`ToolFor` builds a tool from a struct, whose fields are the parameters:

```go
type SearchArgs struct {
	Query string `json:"query" description:"What to look for"`
	Limit *int   `json:"limit,omitempty"`
}

search, err := prism.ToolFor("search", "Search the docs", func(ctx context.Context, args SearchArgs) (string, error) {
	return docs.Search(ctx, args.Query, args.Limit)
})
```

A required field (one without `omitempty` or a pointer) that the model leaves out is a validation error, and the handler doesn't run.

`prism.Arguments` keeps the model's numbers as `json.Number`, so large IDs keep every digit. Read them with `Int`, `Float` or `Decode` rather than a `float64` type assertion.

When the model sends arguments that don't fit, or a tool returns an error or panics, the model gets a message saying so, as in Prism, and can try again. `WithoutErrorHandling` on a tool, or `WithoutToolErrorHandling` on the request, makes a failure end the request with a `*prism.ToolError` instead. `Failed` sets the message the model gets. `Concurrent` lets a tool run at the same time as the step's other concurrent tools, and `UsingOutput` returns artifacts beside the result.

### Structured output

```go
type Review struct {
	Title  string `json:"title" description:"The movie's title"`
	Rating int    `json:"rating" description:"Stars out of 5"`
	Mood   string `json:"mood" enum:"happy,sad"`
}

review, res, err := prism.Generate[Review](r, prism.Structured().
	Using(prism.OpenAI, "gpt-4o").
	WithPrompt("Review the movie Inception."))
```

`Generate` builds the schema from the struct with `prism.SchemaFor`. You can also write it with `prism.ObjectSchema`, `prism.StringSchema` and the other constructors, pass it to `WithSchema`, and call `AsStructured`.

OpenAI, Anthropic, Gemini and Ollama get the schema in their native format. The other providers, and OpenAI's older models, get JSON mode with the schema in a system prompt. `UsingStructuredMode(prism.StructuredJSON)` or `prism.StructuredNative` picks one. On a refusal or a response cut short, `Structured` is empty and `FinishReason` says why.

OpenAI's strict mode, which makes the provider follow the schema exactly, also makes every property required, so optional fields stop being optional. It is off unless you ask for it with `WithProviderOptions(map[string]any{"schema": map[string]any{"strict": true}})`, which works for OpenAI and the OpenAI-compatible providers in native mode.

### Streaming

```go
for event, err := range prism.Text().Using(prism.Anthropic, "claude-sonnet-4-5").WithPrompt("Hi").AsStream(ctx) {
	if err != nil {
		return err
	}
	switch e := event.(type) {
	case prism.TextDeltaEvent:
		fmt.Print(e.Delta)
	case prism.StreamEndEvent:
		fmt.Println(e.FinishReason, e.Usage.CompletionTokens)
	}
}
```

The events are Prism's: `stream_start`, `step_start`, `text_start`, `text_delta`, `text_complete`, `thinking_start`, `thinking_delta`, `thinking_complete`, `tool_call_delta`, `tool_call`, `tool_result`, `artifact`, `error`, `step_finish` and `stream_end`. Tools run between steps as they do in `AsText`.

A stream that ends without the provider's end marker, such as when a proxy cuts the connection, ends with `prism.ErrIncompleteStream` rather than a short answer that looks complete.

To stream to a browser, return one of the responses from a handler:

```go
route.Get("/chat", func(r *web.Request) *web.Response {
	message := r.URL.Query().Get("message")

	return prism.Text().
		Using(prism.OpenAI, "gpt-4o").
		WithPrompt(message).
		AsEventStreamResponse(r, func(ctx context.Context, events []prism.StreamEvent) error {
			return conversations.Append(ctx, append([]prism.Message{prism.User(message)}, prism.StreamedMessages(events)...))
		})
})
```

- `AsEventStreamResponse` sends server-sent events named as Prism names them, each with a JSON payload.
- `AsDataStreamResponse` speaks the Vercel AI SDK 5 UI message stream protocol, for `useChat`.
- `AsBroadcast(ctx, channels)` broadcasts each event on Laravel Go's broadcasting, for a queued job.

The callbacks run once the stream ends, with every event it sent, even when the browser left early: their context isn't canceled with the request, so the partial conversation is still saved. Each runs even when another fails or panics, and failures are reported.

`StreamedMessages` rebuilds what the model said, keeping the provider state each step needs, such as Anthropic's signed thinking blocks. The messages you sent, such as the user's prompt, aren't events, so save them yourself as above.

When the provider fails, the browser and the broadcast channels get an `error` event with a generic message, never the provider's, which may name accounts or quotas. The full message is reported to the application as an error matching `prism.ErrProviderStream`, the callbacks see the original event, and `AsBroadcast` returns it.

### Embeddings

```go
res, err := prism.Embeddings().
	Using(prism.OpenAI, "text-embedding-3-small").
	FromInputs("first text", "second text").
	AsEmbeddings(ctx)

vector := res.Embeddings[0].Embedding
```

`prism.SearchEmbedder` is a `search.Embedder` for Laravel Go's semantic and hybrid search:

```go
SearchEmbedder: prism.SearchEmbedder(prism.OpenAI, "text-embedding-3-small"),
```

OpenAI, Gemini, Ollama, Mistral, OpenRouter and Voyage AI have embeddings. The others return `prism.ErrUnsupported`.

### Errors

Provider failures are typed, and match sentinels with `errors.Is`:

```go
var limited *prism.RateLimitedError
switch {
case errors.As(err, &limited):
	retryIn := limited.RetryAfter // and limited.RateLimits
case errors.Is(err, prism.ErrOverloaded):
case errors.Is(err, prism.ErrRequestTooLarge):
case errors.Is(err, prism.ErrMissingAPIKey):
}
```

Other failures are a `*prism.ProviderError` with the status, the provider's error type and its message, or the HTTP client's `*httpclient.ConnectionError`. API keys never appear in errors: the package removes the configured key, and the masked keys providers echo back, from every message. `prism.Secret` prints as `[redacted]` in logs and `%v`.

`WithClientTimeout` and `WithClientRetry` change the timeout and retries of one request. Retries skip errors that won't change, such as `400` and `401`.

### The Prism Server

The Prism Server answers OpenAI-compatible clients, such as Open WebUI, with the models you name:

```go
prism.New(func(cfg *prism.Config) {
	cfg.Server.Enabled = true
	cfg.Server.Middleware = []web.Middleware{requireTeamToken}
	cfg.Server.Models = map[string]*prism.PendingRequest{
		"support": prism.Text().Using(prism.Anthropic, "claude-sonnet-4-5").WithSystemPrompt("You answer support questions."),
	}
})
```

It adds `POST /prism/openai/v1/chat/completions`, streaming or not, and `GET /prism/openai/v1/models`. `cfg.Server.Prefix` moves them. The routes have no middleware but yours, such as `requireTeamToken` above checking the `Authorization` header, so without any, anyone may spend your API keys.

Answers carry OpenAI's finish reasons, such as `length` for an answer cut by the token limit, and a stream ends with a chunk that has its `finish_reason`. A provider failure mid-stream becomes an OpenAI-style `error` chunk with a generic message.

## Testing

`prismtest.New` fakes every request of the application a test client runs, as `Prism::fake()` does. Requests get the responses you queue, in order, and no provider is called:

```go
import "github.com/orhan17/laravel-prism-go/prismtest"

fake := prismtest.New(t, client,
	prismtest.Text("Hello!"),
	prismtest.Structured(`{"title":"Inception"}`, map[string]any{"title": "Inception"}),
	prismtest.Embeddings([]float64{0.1, 0.2}),
)

client.Get("/chat?message=Hi").AssertOK()

fake.AssertPrompt("Hi").AssertCallCount(1)
fake.AssertRequest(func(requests []prism.Request) {
	// check the provider, model, tools or messages
})
```

A queued `*prism.TextResponse` also answers a stream: the fake sends its text in chunks of 5 characters, which `WithFakeChunkSize` changes, with the tool calls and results of its `Steps`. `prism.BuildResponse` builds a response from steps.

To test the requests the package sends, fake the provider with `httpclienttest` instead, since the package talks to every provider through Laravel Go's HTTP client.

The package's own tests run with `go test -race ./...`. They fake each provider at the HTTP level with bodies shaped like the providers' real responses.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `PRISM_REQUEST_TIMEOUT` | `30` | Seconds each provider request may take. For a stream, how long each wait for more of the body may take |
| `PRISM_SERVER_ENABLED` | `false` | Adds the Prism Server's routes |
| `OPENAI_API_KEY`, `OPENAI_URL` | `https://api.openai.com/v1` | |
| `OPENAI_ORGANIZATION`, `OPENAI_PROJECT` | | Sent as headers when set |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_URL` | `https://api.anthropic.com/v1` | |
| `ANTHROPIC_API_VERSION` | `2023-06-01` | |
| `ANTHROPIC_BETA` | | Beta features, separated by commas |
| `GEMINI_API_KEY`, `GEMINI_URL` | `https://generativelanguage.googleapis.com/v1beta/models` | |
| `OLLAMA_URL` | `http://localhost:11434` | |
| `OLLAMA_API_KEY` | | Only for Ollama's cloud |
| `MISTRAL_API_KEY`, `MISTRAL_URL` | `https://api.mistral.ai/v1` | |
| `GROQ_API_KEY`, `GROQ_URL` | `https://api.groq.com/openai/v1` | |
| `XAI_API_KEY`, `XAI_URL` | `https://api.x.ai/v1` | |
| `DEEPSEEK_API_KEY`, `DEEPSEEK_URL` | `https://api.deepseek.com/v1` | |
| `OPENROUTER_API_KEY`, `OPENROUTER_URL` | `https://openrouter.ai/api/v1` | |
| `OPENROUTER_SITE_HTTP_REFERER`, `OPENROUTER_SITE_X_TITLE` | | Your site, for OpenRouter's rankings |
| `PERPLEXITY_API_KEY`, `PERPLEXITY_URL` | `https://api.perplexity.ai` | |
| `Z_API_KEY`, `Z_URL` | `https://api.z.ai/api/paas/v4` | |
| `VOYAGEAI_API_KEY`, `VOYAGEAI_URL` | `https://api.voyageai.com/v1` | |

`prism.New` takes functions that change the `prism.Config` read from these variables:

```go
prism.New(func(cfg *prism.Config) {
	cfg.RequestTimeout = time.Minute
	openai := cfg.Providers[prism.OpenAI]
	openai.Headers = map[string]string{"X-Team": "search"}
	cfg.Providers[prism.OpenAI] = openai
})
```

A request to a provider without a key fails with `prism.ErrMissingAPIKey` before anything is sent.

## Why the HTTP client and not the providers' SDKs

Laravel Go has what an LLM client needs: its HTTP client reads server-sent events with `httpclient.Events`, `web.StreamEvents` streams them to browsers, and `search.Embedder` is the hook for embeddings. The package builds on those and talks to each provider's HTTP API directly, as the PHP package does, rather than pulling in the vendors' Go SDKs:

- `httpclienttest` fakes every provider in your tests with one line, and the requests show up in `Sent()`.
- Retries, timeouts and connection errors behave the same for every provider, and apps keep one set of dependencies.
- Prism's job is to make the providers look alike, and the SDKs each bring their own types, errors and streaming models to translate.

## Differences from the Laravel package

- **Go API:** `Prism::text()` is `prism.Text()`, and the terminals take a `context.Context`. Results are typed: `Generate[T]` decodes structured output into a struct, and tools can take a struct with `ToolFor`.
- **Not ported:** images (`Prism::image()`), audio (text to speech and transcription), moderation, ElevenLabs, and embeddings from images. They are provider-specific endpoints that few apps share, and each would need its own fake shapes. Amazon Bedrock is a separate package in PHP and isn't ported either.
- **Provider tools and MCP:** OpenAI's and Anthropic's built-in tools (web search, code execution), Prism Relay and citations aren't ported. Their result formats differ per provider and change often.
- **Provider options:** Prism's typed options, such as cache control on a message, are raw `WithProviderOptions` fields merged into the request body. Tools take `WithProviderOptions` too, but messages and system prompts don't, so Anthropic's cache control works on tools only.
- **Anthropic structured output:** the package uses Anthropic's native `output_config.format`. Prism's tool-calling mode for structured output isn't ported.
- **Gemini cached content** (`Gemini::cache()`) isn't ported.
- **Views:** there are no Blade views, so `withPrompt(view(...))` becomes rendering your template to a string first.
- **Server models:** `Config.Server.Models` holds request templates where Prism registers closures. Each request starts from a copy of its template.
- **Client options:** `withClientOptions` takes Guzzle options; here only `WithClientTimeout` and `WithClientRetry` exist.
- **Stream errors:** the browser gets a generic message and the error type, never the provider's message, and the full error is reported to the application. A stream cut off before its end marker is `ErrIncompleteStream`.
- **Strict schemas:** OpenAI's strict mode is opt-in, as optional fields can't exist under it.
- **Stream callbacks:** `then` callbacks receive the events, and `StreamedMessages` turns them into messages, where Prism hands over a collection of objects. One failing callback doesn't stop the others.
- **Testing:** `prismtest` has `AssertPrompt`, `AssertCallCount`, `AssertRequest` and `AssertProviderConfig`. A faked text response doesn't run tools, as in Prism.

### Laravel Go limits

- A package can't set `laravel.Options.SearchEmbedder`, so you pass `prism.SearchEmbedder(...)` yourself.
- `web.StreamEvents` ends every stream with Laravel's `</stream>` event, so clients of `AsEventStreamResponse` see it after `stream_end`.
- The HTTP client has no request or response events, so there is no hook to log provider traffic beside the reported errors.
- Laravel Go rejects a request whose JSON body doesn't parse before the Prism Server's handler runs, so that error is Laravel's `400` page rather than an OpenAI-style error.

## Contributing

Contributions are welcome, from bug reports to the parts of Prism that aren't ported yet. If you use the package and miss something, open an issue or send a pull request. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to run the checks.

## License

MIT. See [LICENSE.md](LICENSE.md).
