// Package prism talks to large language models from Laravel Go applications.
// It is a port of prism-php/prism: one fluent API for text generation,
// tools with a multi-step loop, structured output, streaming and embeddings
// across OpenAI, Anthropic, Gemini, Ollama and the OpenAI-compatible
// providers, with a testing fake and an OpenAI-compatible server.
//
// Every request goes through Laravel Go's HTTP client, so the application's
// timeouts and hooks apply and httpclienttest can fake the providers.
package prism

import (
	"context"
	"fmt"
	"log/slog"
	"sort"
	"strings"
	"sync"
	"time"

	laravel "go.laravel.com"
	"go.laravel.com/config"
	"go.laravel.com/routing"
	"go.laravel.com/web"
)

// Provider names an LLM provider, such as [OpenAI].
type Provider string

// The providers Prism talks to. The OpenAI-compatible ones (Mistral, Groq,
// XAI, DeepSeek, OpenRouter, Perplexity and Z) share the chat completions
// format, and VoyageAI only makes embeddings.
const (
	OpenAI     Provider = "openai"
	Anthropic  Provider = "anthropic"
	Gemini     Provider = "gemini"
	Ollama     Provider = "ollama"
	Mistral    Provider = "mistral"
	Groq       Provider = "groq"
	XAI        Provider = "xai"
	DeepSeek   Provider = "deepseek"
	OpenRouter Provider = "openrouter"
	Perplexity Provider = "perplexity"
	Z          Provider = "z"
	VoyageAI   Provider = "voyageai"
)

// Secret is an API key. It prints as "[redacted]" in logs, errors and JSON,
// so a Config can be logged or dumped without leaking keys.
type Secret string

// String returns "[redacted]" for a set key and "" for an empty one.
func (s Secret) String() string {
	if s == "" {
		return ""
	}

	return "[redacted]"
}

// GoString keeps %#v from printing the key.
func (s Secret) GoString() string { return `prism.Secret("` + s.String() + `")` }

// LogValue keeps slog from printing the key.
func (s Secret) LogValue() slog.Value { return slog.StringValue(s.String()) }

// MarshalText keeps encoders from writing the key.
func (s Secret) MarshalText() ([]byte, error) { return []byte(s.String()), nil }

// ProviderConfig is one provider's settings.
type ProviderConfig struct {
	// APIKey authenticates the requests. Ollama needs none.
	APIKey Secret
	// URL is the API's base URL, such as https://api.openai.com/v1.
	URL string
	// Organization and Project are OpenAI's optional
	// OpenAI-Organization and OpenAI-Project headers.
	Organization string
	Project      string
	// Version is Anthropic's anthropic-version header.
	Version string
	// Beta are Anthropic's anthropic-beta features.
	Beta []string
	// Headers are sent with every request to the provider, such as
	// OpenRouter's HTTP-Referer and X-Title.
	Headers map[string]string
}

// merge returns c with the non-empty fields of override. An override that
// points the provider at another URL doesn't inherit the configured
// credentials: the key, organization, project and headers are only the
// override's own, so a tenant's endpoint never receives the application's
// key.
func (c ProviderConfig) merge(override ProviderConfig) ProviderConfig {
	if override.URL != "" && strings.TrimRight(override.URL, "/") != strings.TrimRight(c.URL, "/") {
		c.APIKey, c.Organization, c.Project, c.Headers = "", "", "", nil
	}
	if override.APIKey != "" {
		c.APIKey = override.APIKey
	}
	if override.URL != "" {
		c.URL = override.URL
	}
	if override.Organization != "" {
		c.Organization = override.Organization
	}
	if override.Project != "" {
		c.Project = override.Project
	}
	if override.Version != "" {
		c.Version = override.Version
	}
	if override.Beta != nil {
		c.Beta = override.Beta
	}
	if override.Headers != nil {
		headers := make(map[string]string, len(c.Headers)+len(override.Headers))
		for k, v := range c.Headers {
			headers[k] = v
		}
		for k, v := range override.Headers {
			headers[k] = v
		}
		c.Headers = headers
	}

	return c
}

// ServerConfig is the Prism Server's settings.
type ServerConfig struct {
	// Enabled adds the OpenAI-compatible routes under Prefix.
	// PRISM_SERVER_ENABLED sets it, and it is off unless set.
	Enabled bool
	// Prefix is where the routes live. It defaults to "/prism/openai/v1".
	Prefix string
	// Middleware runs before the routes, such as an authentication check.
	// The routes are bare: without middleware anyone may use your keys.
	Middleware []web.Middleware
	// Models are the models the server offers, by the name clients send.
	// Each request starts from a copy of its PendingRequest.
	Models map[string]*PendingRequest
}

// Config is the package's settings. Register fills it from the environment,
// then applies the functions passed to [New].
type Config struct {
	// RequestTimeout limits each request to a provider. PRISM_REQUEST_TIMEOUT
	// sets it in seconds, and it defaults to 30. A stream's timeout limits
	// each wait for more of the body rather than the whole stream.
	RequestTimeout time.Duration
	// Providers are the providers' settings, read from variables such as
	// OPENAI_API_KEY and OPENAI_URL.
	Providers map[Provider]ProviderConfig
	// Server is the Prism Server's settings.
	Server ServerConfig
}

// Prism is the package. Install it with laravel.Options.Packages, and reach it
// from a context with [From].
type Prism struct {
	configure []func(cfg *Config)
	cfg       Config

	mu   sync.RWMutex
	fake Fake
}

// New returns the package. Each configure function changes the settings that
// Register read from the environment.
func New(configure ...func(cfg *Config)) *Prism {
	return &Prism{configure: configure}
}

// Register installs the package in an application.
func (p *Prism) Register(app *laravel.Registrar) error {
	cfg := ReadConfig(app.Env())
	for _, change := range p.configure {
		if change != nil {
			change(&cfg)
		}
	}
	if cfg.RequestTimeout <= 0 {
		return fmt.Errorf("prism: the request timeout must be positive, got %s", cfg.RequestTimeout)
	}
	if cfg.Server.Prefix == "" {
		cfg.Server.Prefix = "/prism/openai/v1"
	}
	for name, model := range cfg.Server.Models {
		if model == nil {
			return fmt.Errorf("prism: the server model %q is nil", name)
		}
	}
	p.cfg = cfg

	app.Services(p)
	if cfg.Server.Enabled {
		server := &server{prism: p}
		app.Bare(func(route *routing.Router, _ *config.Config) {
			route.Prefix(cfg.Server.Prefix).Middleware(cfg.Server.Middleware...).Group(func(route *routing.Router) {
				route.Post("/chat/completions", server.chat).Name("prism.server.chat")
				route.Get("/models", server.models).Name("prism.server.models")
			})
		})
	}

	return nil
}

// ReadConfig reads the settings from env, with Prism's defaults for anything
// unset.
func ReadConfig(env *config.Env) Config {
	str := func(name, fallback string) string { return env.String(name, fallback) }
	key := func(name string) Secret { return Secret(env.String(name, "")) }

	providers := map[Provider]ProviderConfig{
		OpenAI: {
			APIKey:       key("OPENAI_API_KEY"),
			URL:          str("OPENAI_URL", "https://api.openai.com/v1"),
			Organization: str("OPENAI_ORGANIZATION", ""),
			Project:      str("OPENAI_PROJECT", ""),
		},
		Anthropic: {
			APIKey:  key("ANTHROPIC_API_KEY"),
			URL:     str("ANTHROPIC_URL", "https://api.anthropic.com/v1"),
			Version: str("ANTHROPIC_API_VERSION", "2023-06-01"),
			Beta:    env.List("ANTHROPIC_BETA"),
		},
		Gemini: {
			APIKey: key("GEMINI_API_KEY"),
			URL:    str("GEMINI_URL", "https://generativelanguage.googleapis.com/v1beta/models"),
		},
		Ollama: {
			APIKey: key("OLLAMA_API_KEY"),
			URL:    str("OLLAMA_URL", "http://localhost:11434"),
		},
		Mistral:    {APIKey: key("MISTRAL_API_KEY"), URL: str("MISTRAL_URL", "https://api.mistral.ai/v1")},
		Groq:       {APIKey: key("GROQ_API_KEY"), URL: str("GROQ_URL", "https://api.groq.com/openai/v1")},
		XAI:        {APIKey: key("XAI_API_KEY"), URL: str("XAI_URL", "https://api.x.ai/v1")},
		DeepSeek:   {APIKey: key("DEEPSEEK_API_KEY"), URL: str("DEEPSEEK_URL", "https://api.deepseek.com/v1")},
		Perplexity: {APIKey: key("PERPLEXITY_API_KEY"), URL: str("PERPLEXITY_URL", "https://api.perplexity.ai")},
		Z:          {APIKey: key("Z_API_KEY"), URL: str("Z_URL", "https://api.z.ai/api/paas/v4")},
		VoyageAI:   {APIKey: key("VOYAGEAI_API_KEY"), URL: str("VOYAGEAI_URL", "https://api.voyageai.com/v1")},
	}
	openRouter := ProviderConfig{APIKey: key("OPENROUTER_API_KEY"), URL: str("OPENROUTER_URL", "https://openrouter.ai/api/v1")}
	if referer := str("OPENROUTER_SITE_HTTP_REFERER", ""); referer != "" {
		openRouter.Headers = map[string]string{"HTTP-Referer": referer}
	}
	if title := str("OPENROUTER_SITE_X_TITLE", ""); title != "" {
		if openRouter.Headers == nil {
			openRouter.Headers = map[string]string{}
		}
		openRouter.Headers["X-Title"] = title
	}
	providers[OpenRouter] = openRouter

	return Config{
		RequestTimeout: time.Duration(env.Int("PRISM_REQUEST_TIMEOUT", 30)) * time.Second,
		Providers:      providers,
		Server:         ServerConfig{Enabled: env.Bool("PRISM_SERVER_ENABLED", false)},
	}
}

// From returns the Prism that ctx's application installed. It panics when the
// application didn't list the package; the requests' terminals return
// [ErrNotInstalled] instead.
func From(ctx context.Context) *Prism {
	return laravel.ServicesOf[*Prism](ctx)
}

// lookup is From without the panic.
func lookup(ctx context.Context) (p *Prism, err error) {
	if ctx == nil {
		return nil, ErrNotInstalled
	}
	defer func() {
		if recover() != nil {
			p, err = nil, ErrNotInstalled
		}
	}()

	return From(ctx), nil
}

// Config returns a copy of the settings, with every API key redacted when
// printed.
func (p *Prism) Config() Config {
	cfg := p.cfg
	cfg.Providers = make(map[Provider]ProviderConfig, len(p.cfg.Providers))
	for name, provider := range p.cfg.Providers {
		cfg.Providers[name] = provider
	}

	return cfg
}

// Providers returns the names of the configured providers, sorted.
func (p *Prism) Providers() []Provider {
	names := make([]Provider, 0, len(p.cfg.Providers))
	for name := range p.cfg.Providers {
		names = append(names, name)
	}
	sort.Slice(names, func(i, j int) bool { return names[i] < names[j] })

	return names
}

// providerConfig returns the settings for a request to provider, with the
// request's overrides.
func (p *Prism) providerConfig(provider Provider, override ProviderConfig) (ProviderConfig, error) {
	base, ok := p.cfg.Providers[provider]
	if !ok {
		return ProviderConfig{}, fmt.Errorf("%w: %q", ErrUnknownProvider, string(provider))
	}

	return base.merge(override), nil
}

// Fake answers requests in place of the providers. prismtest installs one;
// applications don't need it.
type Fake interface {
	Text(ctx context.Context, req Request) (*TextResponse, error)
	Structured(ctx context.Context, req Request) (*StructuredResponse, error)
	Stream(ctx context.Context, req Request) func(yield func(StreamEvent, error) bool)
	Embeddings(ctx context.Context, req EmbeddingsRequest) (*EmbeddingsResponse, error)
	// ProviderConfig receives the provider settings of each request.
	ProviderConfig(cfg ProviderConfig)
}

// SetFake makes f answer every request of this application, or the providers
// again when f is nil.
func (p *Prism) SetFake(f Fake) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.fake = f
}

func (p *Prism) currentFake() Fake {
	p.mu.RLock()
	defer p.mu.RUnlock()

	return p.fake
}

// resolve finds the Prism in ctx and the settings for a request.
func resolve(ctx context.Context, provider Provider, override ProviderConfig) (*Prism, ProviderConfig, error) {
	p, err := lookup(ctx)
	if err != nil {
		return nil, ProviderConfig{}, err
	}
	if provider == "" {
		return nil, ProviderConfig{}, ErrNoProvider
	}
	cfg, err := p.providerConfig(provider, override)
	if err != nil {
		return nil, ProviderConfig{}, err
	}

	return p, cfg, nil
}

// needsKey reports whether provider refuses requests without an API key.
func needsKey(provider Provider) bool {
	return provider != Ollama
}

func checkKey(provider Provider, cfg ProviderConfig) error {
	if needsKey(provider) && strings.TrimSpace(string(cfg.APIKey)) == "" {
		return fmt.Errorf("%w for %s: set %s_API_KEY", ErrMissingAPIKey, provider, strings.ToUpper(string(provider)))
	}

	return nil
}
