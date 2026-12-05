package prism

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/url"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"go.laravel.com/date"
	"go.laravel.com/httpclient"
)

// driver is one provider's API.
type driver interface {
	generate(ctx context.Context, t *turn) (*stepResult, error)
	stream(ctx context.Context, t *turn, s *streamer) (*stepResult, error)
	embed(ctx context.Context, req EmbeddingsRequest) (*EmbeddingsResponse, error)
	// structuredMode is the mode StructuredAuto means for model.
	structuredMode(model string) StructuredMode
}

// newDriver returns the driver for a request. It is built for each request,
// so a key or URL fixed after an error takes effect on the next request.
func newDriver(p *Prism, req Request, cfg ProviderConfig) (driver, error) {
	return driverFor(p, req.Provider, cfg, req.Timeout, req.Retry)
}

func driverFor(p *Prism, provider Provider, cfg ProviderConfig, timeout time.Duration, retry Retry) (driver, error) {
	if err := checkKey(provider, cfg); err != nil {
		return nil, err
	}
	if timeout <= 0 {
		timeout = p.cfg.RequestTimeout
	}
	h := &transport{provider: provider, cfg: cfg, timeout: timeout, retry: retry}

	switch provider {
	case OpenAI:
		return &openAI{h: h}, nil
	case Anthropic:
		return &anthropic{h: h}, nil
	case Gemini:
		return &gemini{h: h}, nil
	case Ollama:
		return &ollama{h: h}, nil
	default:
		return &chat{h: h}, nil
	}
}

// transport sends a provider's requests through the application's HTTP
// client, and turns its failures into the package's errors.
type transport struct {
	provider Provider
	cfg      ProviderConfig
	timeout  time.Duration
	retry    Retry
	// auth adds the provider's credentials to a request.
	auth func(c *httpclient.Client) *httpclient.Client
	// rateLimits reads the provider's rate limit headers.
	rateLimits func(h http.Header, now time.Time) []RateLimit
}

// url joins the base URL and path.
func (h *transport) url(path string) string {
	return strings.TrimRight(h.cfg.URL, "/") + "/" + strings.TrimLeft(path, "/")
}

func (h *transport) client(body []byte) *httpclient.Client {
	c := httpclient.Timeout(h.timeout).AcceptJSON()
	if body != nil {
		c = c.Body(body, "application/json")
	}
	if h.auth != nil {
		c = h.auth(c)
	} else if h.cfg.APIKey != "" {
		c = c.Token(string(h.cfg.APIKey))
	}
	if len(h.cfg.Headers) > 0 {
		c = c.Headers(maps.Clone(h.cfg.Headers))
	}
	if h.retry.Times > 1 {
		c = c.Retry(h.retry.Times, h.retry.Waits...).RetryWhen(func(err error, _ int) bool {
			var status *httpclient.StatusError
			if errors.As(err, &status) {
				return !httpclient.PermanentStatus(status.Response.Status)
			}
			return true
		})
	}

	return c
}

// post sends body as JSON and returns the successful response.
func (h *transport) post(ctx context.Context, path string, body map[string]any) (*httpclient.Response, error) {
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, fmt.Errorf("prism: encode the %s request: %w", h.provider, err)
	}
	res, err := h.client(payload).Post(ctx, h.url(path))
	if err != nil {
		return nil, h.sendError(ctx, err)
	}
	if !res.Successful() {
		return nil, h.statusError(ctx, res.Status, res.Header, res.Body)
	}

	return res, nil
}

// stream sends body as JSON and returns the response once its headers
// arrive. The caller closes the body.
func (h *transport) stream(ctx context.Context, path string, body map[string]any) (*http.Response, error) {
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, fmt.Errorf("prism: encode the %s request: %w", h.provider, err)
	}
	res, err := h.client(payload).Stream(ctx, http.MethodPost, h.url(path))
	if err != nil {
		return nil, h.sendError(ctx, err)
	}
	if res.StatusCode < 200 || res.StatusCode > 299 {
		defer res.Body.Close()
		data, _ := io.ReadAll(io.LimitReader(res.Body, 64<<10))

		return nil, h.statusError(ctx, res.StatusCode, res.Header, data)
	}

	return res, nil
}

// sendError maps an error of the HTTP client, such as the last status of a
// retried request.
func (h *transport) sendError(ctx context.Context, err error) error {
	var status *httpclient.StatusError
	if errors.As(err, &status) && status.Response != nil {
		return h.statusError(ctx, status.Response.Status, status.Response.Header, status.Response.Body)
	}

	return err
}

// statusError maps a failed response to a typed error, without the key.
func (h *transport) statusError(ctx context.Context, status int, header http.Header, body []byte) error {
	errType, message := errorDetails(body)
	message = redact(message, h.cfg.APIKey)
	errType = redact(errType, h.cfg.APIKey)

	switch status {
	case http.StatusTooManyRequests:
		e := &RateLimitedError{Provider: h.provider, Message: message, RetryAfter: retryAfter(header, body)}
		if h.rateLimits != nil {
			e.RateLimits = h.rateLimits(header, now(ctx))
		}
		return e
	case 529, http.StatusServiceUnavailable:
		return &OverloadedError{Provider: h.provider, Message: message}
	case http.StatusRequestEntityTooLarge:
		return &RequestTooLargeError{Provider: h.provider, Message: message}
	}

	return &ProviderError{Provider: h.provider, Status: status, Type: errType, Message: message}
}

// meta returns the response's metadata with its rate limits.
func (h *transport) meta(ctx context.Context, header http.Header, id, model string) Meta {
	m := Meta{ID: id, Model: model}
	if h.rateLimits != nil {
		m.RateLimits = h.rateLimits(header, now(ctx))
	}

	return m
}

func now(ctx context.Context) (t time.Time) {
	defer func() {
		if recover() != nil {
			t = time.Now()
		}
	}()

	return date.Now(ctx)
}

// errorDetails reads the error type and message out of the providers'
// error bodies.
func errorDetails(body []byte) (string, string) {
	var shape struct {
		Error   json.RawMessage `json:"error"`
		Message string          `json:"message"`
		Detail  any             `json:"detail"`
	}
	if json.Unmarshal(body, &shape) != nil {
		return "", strings.TrimSpace(truncate(string(body), 500))
	}
	var text string
	if json.Unmarshal(shape.Error, &text) == nil && text != "" {
		return "", text
	}
	var inner struct {
		Type    string `json:"type"`
		Code    any    `json:"code"`
		Status  string `json:"status"`
		Message string `json:"message"`
	}
	if json.Unmarshal(shape.Error, &inner) == nil && (inner.Message != "" || inner.Type != "" || inner.Status != "") {
		errType := inner.Type
		if errType == "" {
			errType = inner.Status
		}
		if errType == "" && inner.Code != nil {
			errType = fmt.Sprint(inner.Code)
		}
		return errType, inner.Message
	}
	if shape.Message != "" {
		return "", shape.Message
	}
	if shape.Detail != nil {
		return "", fmt.Sprint(shape.Detail)
	}

	return "", strings.TrimSpace(truncate(string(body), 500))
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}

	return s[:n] + "..."
}

// retryAfter reads how long to wait from a Retry-After header, or from a
// Gemini RetryInfo in the body.
func retryAfter(header http.Header, body []byte) time.Duration {
	if v := strings.TrimSpace(header.Get("Retry-After")); v != "" {
		if seconds, err := strconv.ParseFloat(v, 64); err == nil && seconds > 0 {
			return time.Duration(seconds * float64(time.Second))
		}
	}
	var shape struct {
		Error struct {
			Details []struct {
				Type       string `json:"@type"`
				RetryDelay string `json:"retryDelay"`
			} `json:"details"`
		} `json:"error"`
	}
	if json.Unmarshal(body, &shape) == nil {
		for _, d := range shape.Error.Details {
			if strings.HasSuffix(d.Type, "RetryInfo") {
				if delay, err := time.ParseDuration(d.RetryDelay); err == nil {
					return delay
				}
			}
		}
	}

	return 0
}

// openAIRateLimits reads OpenAI's x-ratelimit headers, which the
// OpenAI-compatible providers share.
func openAIRateLimits(h http.Header, now time.Time) []RateLimit {
	var limits []RateLimit
	for _, name := range []string{"requests", "tokens"} {
		limit, okLimit := headerInt(h, "X-Ratelimit-Limit-"+name)
		remaining, okRemaining := headerInt(h, "X-Ratelimit-Remaining-"+name)
		if !okLimit && !okRemaining {
			continue
		}
		rl := RateLimit{Name: name}
		if okLimit {
			rl.Limit = &limit
		}
		if okRemaining {
			rl.Remaining = &remaining
		}
		if reset, err := time.ParseDuration(strings.TrimSpace(h.Get("X-Ratelimit-Reset-" + name))); err == nil {
			at := now.Add(reset)
			rl.ResetsAt = &at
		}
		limits = append(limits, rl)
	}

	return limits
}

// anthropicRateLimits reads Anthropic's anthropic-ratelimit headers.
func anthropicRateLimits(h http.Header, _ time.Time) []RateLimit {
	const prefix = "anthropic-ratelimit-"
	byName := map[string]*RateLimit{}
	var order []string
	for key, values := range h {
		lower := strings.ToLower(key)
		if !strings.HasPrefix(lower, prefix) || len(values) == 0 {
			continue
		}
		rest := strings.TrimPrefix(lower, prefix)
		i := strings.LastIndexByte(rest, '-')
		if i <= 0 {
			continue
		}
		name, field := rest[:i], rest[i+1:]
		rl, ok := byName[name]
		if !ok {
			rl = &RateLimit{Name: name}
			byName[name] = rl
			order = append(order, name)
		}
		value := strings.TrimSpace(values[0])
		switch field {
		case "limit":
			if n, err := strconv.Atoi(value); err == nil {
				rl.Limit = &n
			}
		case "remaining":
			if n, err := strconv.Atoi(value); err == nil {
				rl.Remaining = &n
			}
		case "reset":
			if at, err := time.Parse(time.RFC3339, value); err == nil {
				rl.ResetsAt = &at
			}
		}
	}
	sort.Strings(order)
	limits := make([]RateLimit, 0, len(order))
	for _, name := range order {
		limits = append(limits, *byName[name])
	}

	return limits
}

func headerInt(h http.Header, key string) (int, bool) {
	v := strings.TrimSpace(h.Get(key))
	if v == "" {
		return 0, false
	}
	n, err := strconv.Atoi(v)

	return n, err == nil
}

// pathEscape escapes a model name for a URL path.
func pathEscape(s string) string { return url.PathEscape(s) }

// mergeOptions adds the request's provider options to body.
func mergeOptions(body map[string]any, options map[string]any, skip ...string) {
	for k, v := range options {
		if !slices.Contains(skip, k) {
			body[k] = v
		}
	}
}

// strictSchema is the strict flag of the "schema" provider option. Strict
// mode makes every property required, so it's only sent when asked for.
func strictSchema(options map[string]any) (strict, ok bool) {
	schema, _ := options["schema"].(map[string]any)
	strict, ok = schema["strict"].(bool)

	return strict, ok
}

// optionalInt copies a count the provider may leave out.
func optionalInt(n *int) *int {
	if n == nil {
		return nil
	}
	v := *n

	return &v
}
