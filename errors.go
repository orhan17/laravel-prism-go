package prism

import (
	"errors"
	"fmt"
	"regexp"
	"strings"
	"time"
)

var (
	// ErrNotInstalled is returned when the context's application didn't list
	// the package in laravel.Options.Packages.
	ErrNotInstalled = errors.New("prism: the application didn't install the package; add prism.New() to laravel.Options.Packages")
	// ErrNoProvider is returned by a request without Using.
	ErrNoProvider = errors.New("prism: the request has no provider; call Using")
	// ErrUnknownProvider is returned for a provider without settings.
	ErrUnknownProvider = errors.New("prism: unknown provider")
	// ErrMissingAPIKey is returned before a request to a provider without a
	// key is sent.
	ErrMissingAPIKey = errors.New("prism: missing API key")
	// ErrUnsupported is returned for a feature the provider doesn't offer,
	// such as embeddings from Anthropic.
	ErrUnsupported = errors.New("prism: not supported")
	// ErrNoSchema is returned by AsStructured without WithSchema.
	ErrNoSchema = errors.New("prism: the structured request has no schema; call WithSchema")
	// ErrToolNotFound is the error a tool call to an unknown tool gets.
	ErrToolNotFound = errors.New("prism: tool not found")
	// ErrIncompleteStream is returned when a provider's stream ends without
	// its end marker, such as when a proxy cuts the connection: the answer
	// may be cut short.
	ErrIncompleteStream = errors.New("prism: the provider's stream ended early")
	// ErrProviderStream matches the error that AsEventStreamResponse,
	// AsDataStreamResponse and AsBroadcast report for an [ErrorEvent] the
	// provider sent in the stream, with the provider's message.
	ErrProviderStream = errors.New("prism: the provider reported an error in the stream")

	// ErrRateLimited matches every [*RateLimitedError].
	ErrRateLimited = errors.New("prism: rate limited")
	// ErrOverloaded matches every [*OverloadedError].
	ErrOverloaded = errors.New("prism: provider overloaded")
	// ErrRequestTooLarge matches every [*RequestTooLargeError].
	ErrRequestTooLarge = errors.New("prism: request too large")
)

// RateLimit is one of a provider's rate limits, as its headers report it.
type RateLimit struct {
	// Name is the provider's name for the limit, such as "requests" or
	// "input-tokens".
	Name string `json:"name"`
	// Limit and Remaining are nil when the provider didn't send them.
	Limit     *int `json:"limit"`
	Remaining *int `json:"remaining"`
	// ResetsAt is when Remaining goes back to Limit, or nil.
	ResetsAt *time.Time `json:"resets_at"`
}

// RateLimitedError is a 429 from the provider.
type RateLimitedError struct {
	Provider   Provider
	RateLimits []RateLimit
	// RetryAfter is how long the provider asked to wait, or 0.
	RetryAfter time.Duration
	// Message is the provider's explanation, with the API key removed.
	Message string
}

func (e *RateLimitedError) Error() string {
	msg := fmt.Sprintf("prism: %s rate limited the request", e.Provider)
	if e.RetryAfter > 0 {
		msg += fmt.Sprintf(", retry after %s", e.RetryAfter)
	}
	if e.Message != "" {
		msg += ": " + e.Message
	}

	return msg
}

// Is makes errors.Is(err, ErrRateLimited) true.
func (e *RateLimitedError) Is(target error) bool { return target == ErrRateLimited }

// OverloadedError is a provider out of capacity, such as Anthropic's 529.
type OverloadedError struct {
	Provider Provider
	Message  string
}

func (e *OverloadedError) Error() string {
	msg := fmt.Sprintf("prism: %s is overloaded", e.Provider)
	if e.Message != "" {
		msg += ": " + e.Message
	}

	return msg
}

// Is makes errors.Is(err, ErrOverloaded) true.
func (e *OverloadedError) Is(target error) bool { return target == ErrOverloaded }

// RequestTooLargeError is a 413 from the provider.
type RequestTooLargeError struct {
	Provider Provider
	Message  string
}

func (e *RequestTooLargeError) Error() string {
	msg := fmt.Sprintf("prism: the request is too large for %s", e.Provider)
	if e.Message != "" {
		msg += ": " + e.Message
	}

	return msg
}

// Is makes errors.Is(err, ErrRequestTooLarge) true.
func (e *RequestTooLargeError) Is(target error) bool { return target == ErrRequestTooLarge }

// ProviderError is any other failure the provider reported, with a status
// outside 2xx or as an error in a stream.
type ProviderError struct {
	Provider Provider
	// Status is the HTTP status, or 0 for an error inside a stream.
	Status int
	// Type is the provider's error type or code, such as
	// "invalid_request_error".
	Type string
	// Message is the provider's explanation, with the API key removed.
	Message string
}

func (e *ProviderError) Error() string {
	var b strings.Builder
	fmt.Fprintf(&b, "prism: %s", e.Provider)
	if e.Status != 0 {
		fmt.Fprintf(&b, " returned %d", e.Status)
	} else {
		b.WriteString(" reported an error")
	}
	if e.Type != "" {
		fmt.Fprintf(&b, " (%s)", e.Type)
	}
	if e.Message != "" {
		b.WriteString(": " + e.Message)
	}

	return b.String()
}

// StructuredDecodingError is a structured response whose text isn't the
// JSON object the schema asked for.
type StructuredDecodingError struct {
	Text string
	Err  error
}

func (e *StructuredDecodingError) Error() string {
	return fmt.Sprintf("prism: the structured response isn't a JSON object: %v", e.Err)
}

func (e *StructuredDecodingError) Unwrap() error { return e.Err }

// StreamDecodeError is a chunk of a stream that couldn't be decoded.
type StreamDecodeError struct {
	Provider Provider
	Err      error
}

func (e *StreamDecodeError) Error() string {
	return fmt.Sprintf("prism: couldn't decode a chunk of the %s stream: %v", e.Provider, e.Err)
}

func (e *StreamDecodeError) Unwrap() error { return e.Err }

// ToolError is a tool that failed with error handling turned off.
type ToolError struct {
	Tool string
	Err  error
}

func (e *ToolError) Error() string {
	return fmt.Sprintf("prism: the tool %q failed: %v", e.Tool, e.Err)
}

func (e *ToolError) Unwrap() error { return e.Err }

// maskedKey matches keys that providers echo back half hidden, such as
// OpenAI's "sk-proj-abc*********wxyz".
var maskedKey = regexp.MustCompile(`\b(sk|pk|rk|key|gsk|xai)[-_][A-Za-z0-9_\-]*\*{3,}[A-Za-z0-9_\-]*`)

// redact removes the API key, whole or masked, from s.
func redact(s string, key Secret) string {
	if k := strings.TrimSpace(string(key)); k != "" {
		s = strings.ReplaceAll(s, k, "[redacted]")
	}

	return maskedKey.ReplaceAllString(s, "[redacted]")
}
