package prism

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"runtime/debug"
	"strings"

	"go.laravel.com/task"
)

// ToolCall is the model asking to run one of the request's tools.
type ToolCall struct {
	// ID pairs the call with its result.
	ID   string `json:"id"`
	Name string `json:"name"`
	// Arguments is the JSON object the model sent.
	Arguments string `json:"arguments"`
}

// Args returns the decoded arguments, or an empty map when they aren't a
// JSON object. Numbers are [json.Number], so large IDs keep every digit.
func (c ToolCall) Args() Arguments {
	args := Arguments{}
	if strings.TrimSpace(c.Arguments) != "" {
		_ = decodeArguments(c.Arguments, &args)
	}

	return args
}

// decodeArguments decodes a JSON object, keeping numbers as json.Number.
func decodeArguments(raw string, args *Arguments) error {
	dec := json.NewDecoder(strings.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(args); err != nil {
		return err
	}
	if dec.More() {
		return errors.New("invalid character after the arguments object")
	}

	return nil
}

// ToolResult is what a tool returned for a call.
type ToolResult struct {
	ToolCallID string `json:"tool_call_id"`
	ToolName   string `json:"tool_name"`
	Arguments  string `json:"arguments"`
	// Result is the text the model receives.
	Result string `json:"result"`
	// Failed is true when Result explains an error rather than an answer.
	Failed bool `json:"failed,omitempty"`
	// Artifacts are the tool's files for your application, which the model
	// doesn't see.
	Artifacts []Artifact `json:"artifacts,omitempty"`
}

// Artifact is binary data a tool produces for your application, such as a
// generated image, kept out of the model's context.
type Artifact struct {
	ID       string         `json:"id,omitempty"`
	Data     []byte         `json:"data"`
	MimeType string         `json:"mime_type"`
	Metadata map[string]any `json:"metadata,omitempty"`
}

// ToolOutput is a tool's result with its artifacts.
type ToolOutput struct {
	Result    string
	Artifacts []Artifact
}

// Arguments are a tool call's decoded arguments. A number the model sent is
// a [json.Number]: read it with Int or Float, which also take float64 and
// int values from Arguments built by hand.
type Arguments map[string]any

// String returns the string argument name, or "".
func (a Arguments) String(name string) string {
	s, _ := a[name].(string)

	return s
}

// Float returns the number argument name, or 0.
func (a Arguments) Float(name string) float64 {
	switch v := a[name].(type) {
	case json.Number:
		f, _ := v.Float64()
		return f
	case float64:
		return v
	case int:
		return float64(v)
	case int64:
		return float64(v)
	}

	return 0
}

// Int returns the number argument name as an int, or 0. A fraction is
// truncated.
func (a Arguments) Int(name string) int {
	switch v := a[name].(type) {
	case json.Number:
		if n, err := v.Int64(); err == nil {
			return int(n)
		}
	case int:
		return v
	case int64:
		return int(v)
	}

	return int(a.Float(name))
}

// Bool returns the boolean argument name, or false.
func (a Arguments) Bool(name string) bool {
	b, _ := a[name].(bool)

	return b
}

// Decode decodes the arguments into v, such as a struct.
func (a Arguments) Decode(v any) error {
	body, err := json.Marshal(a)
	if err != nil {
		return err
	}

	return json.Unmarshal(body, v)
}

// Tool is a function the model may call. Build one with [NewTool] or
// [ToolFor]. Each method returns a new Tool.
type Tool struct {
	name        string
	description string
	params      []*Schema
	required    []string
	handler     func(ctx context.Context, call ToolCall) (ToolOutput, error)
	typed       bool
	failed      func(err error, args Arguments) string
	noErrors    bool
	concurrent  bool
	options     map[string]any
}

// NewTool starts a tool named name.
func NewTool(name string) *Tool { return &Tool{name: name} }

// ToolFor returns a tool whose parameters are the fields of T, which the
// model's arguments are decoded into, as [SchemaFor] describes them.
// Arguments that don't fit T, or that T doesn't have, are a validation
// error the model sees.
func ToolFor[T any](name, description string, fn func(ctx context.Context, args T) (string, error)) (*Tool, error) {
	schema, err := SchemaFor[T]()
	if err != nil {
		return nil, err
	}
	t := &Tool{name: name, description: description, params: schema.Properties, required: schema.Required, typed: true}
	t.handler = func(ctx context.Context, call ToolCall) (ToolOutput, error) {
		var args T
		raw := strings.TrimSpace(call.Arguments)
		if raw == "" {
			raw = "{}"
		}
		dec := json.NewDecoder(bytes.NewReader([]byte(raw)))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&args); err != nil {
			return ToolOutput{}, &validationError{kind: validationKind(err), err: err}
		}
		if err := missingRequired(raw, t.required); err != nil {
			return ToolOutput{}, err
		}
		if fn == nil {
			return ToolOutput{}, fmt.Errorf("the tool %q has no handler", name)
		}
		result, err := fn(ctx, args)

		return ToolOutput{Result: result}, err
	}

	return t, nil
}

func (t *Tool) clone() *Tool {
	if t == nil {
		return &Tool{}
	}
	c := *t
	c.params = append([]*Schema{}, t.params...)
	c.required = append([]string{}, t.required...)
	c.options = maps.Clone(t.options)

	return &c
}

// For describes what the tool does, for the model.
func (t *Tool) For(description string) *Tool {
	c := t.clone()
	c.description = description

	return c
}

// WithParameter adds a parameter described by schema, whose Name is the
// parameter's name.
func (t *Tool) WithParameter(schema *Schema, required bool) *Tool {
	c := t.clone()
	if schema == nil {
		return c
	}
	c.params = append(c.params, schema)
	if required {
		c.required = append(c.required, schema.Name)
	}

	return c
}

// WithStringParameter adds a required string parameter.
func (t *Tool) WithStringParameter(name, description string) *Tool {
	return t.WithParameter(StringSchema(name, description), true)
}

// WithNumberParameter adds a required number parameter.
func (t *Tool) WithNumberParameter(name, description string) *Tool {
	return t.WithParameter(NumberSchema(name, description), true)
}

// WithBooleanParameter adds a required boolean parameter.
func (t *Tool) WithBooleanParameter(name, description string) *Tool {
	return t.WithParameter(BooleanSchema(name, description), true)
}

// WithArrayParameter adds a required array parameter whose items match
// items.
func (t *Tool) WithArrayParameter(name, description string, items *Schema) *Tool {
	return t.WithParameter(ArraySchema(name, description, items), true)
}

// WithEnumParameter adds a required parameter that takes one of options.
func (t *Tool) WithEnumParameter(name, description string, options ...any) *Tool {
	return t.WithParameter(EnumSchema(name, description, options...), true)
}

// WithObjectParameter adds a required object parameter.
func (t *Tool) WithObjectParameter(name, description string, properties []*Schema, required ...string) *Tool {
	return t.WithParameter(ObjectSchema(name, description, properties, required...), true)
}

// Using sets the function that runs the tool. Its string goes to the model.
func (t *Tool) Using(fn func(ctx context.Context, args Arguments) (string, error)) *Tool {
	return t.UsingOutput(func(ctx context.Context, args Arguments) (ToolOutput, error) {
		if fn == nil {
			return ToolOutput{}, fmt.Errorf("the tool %q has no handler", t.name)
		}
		result, err := fn(ctx, args)

		return ToolOutput{Result: result}, err
	})
}

// UsingOutput sets a function that returns artifacts beside the result.
func (t *Tool) UsingOutput(fn func(ctx context.Context, args Arguments) (ToolOutput, error)) *Tool {
	c := t.clone()
	c.typed = false
	c.handler = func(ctx context.Context, call ToolCall) (ToolOutput, error) {
		args := Arguments{}
		raw := strings.TrimSpace(call.Arguments)
		if raw != "" {
			if err := decodeArguments(raw, &args); err != nil {
				return ToolOutput{}, &validationError{kind: "Invalid parameters", err: err}
			}
		}
		if err := c.validate(args); err != nil {
			return ToolOutput{}, err
		}
		if fn == nil {
			return ToolOutput{}, fmt.Errorf("the tool %q has no handler", c.name)
		}

		return fn(ctx, args)
	}

	return c
}

// Concurrent lets the tool run at the same time as the step's other
// concurrent tools. Mark only tools that don't share state.
func (t *Tool) Concurrent() *Tool {
	c := t.clone()
	c.concurrent = true

	return c
}

// WithoutErrorHandling makes the tool's errors fail the request, rather than
// reach the model as the tool's result.
func (t *Tool) WithoutErrorHandling() *Tool {
	c := t.clone()
	c.noErrors = true

	return c
}

// Failed sets the text the model receives when the tool fails.
func (t *Tool) Failed(handler func(err error, args Arguments) string) *Tool {
	c := t.clone()
	c.failed = handler
	c.noErrors = false

	return c
}

// WithProviderOptions sets provider-specific fields of the tool's
// definition, such as {"strict": true} for OpenAI or
// {"cache_control": ...} for Anthropic.
func (t *Tool) WithProviderOptions(options map[string]any) *Tool {
	c := t.clone()
	c.options = maps.Clone(options)

	return c
}

// Name returns the tool's name.
func (t *Tool) Name() string { return t.name }

// Description returns the tool's description.
func (t *Tool) Description() string { return t.description }

// Parameters returns the tool's parameters as a JSON Schema object.
func (t *Tool) Parameters() map[string]any {
	properties := map[string]any{}
	for _, p := range t.params {
		properties[p.Name] = p.JSONSchema()
	}
	out := map[string]any{"type": "object", "properties": properties}
	if len(t.required) > 0 {
		out["required"] = append([]string{}, t.required...)
	}

	return out
}

// validationError is a call whose arguments don't fit the parameters.
type validationError struct {
	kind string
	err  error
}

func (e *validationError) Error() string { return e.kind + ": " + e.err.Error() }

func (e *validationError) Unwrap() error { return e.err }

func validationKind(err error) string {
	var typeErr *json.UnmarshalTypeError
	switch {
	case errors.As(err, &typeErr):
		return "Type mismatch"
	case strings.Contains(err.Error(), "unknown field"):
		return "Unknown parameters"
	default:
		return "Invalid parameters"
	}
}

// missingRequired returns a validation error for the first required field
// the arguments object leaves out. Decoding alone would leave it zero.
func missingRequired(raw string, required []string) error {
	var present map[string]json.RawMessage
	if err := json.Unmarshal([]byte(raw), &present); err != nil {
		return &validationError{kind: "Invalid parameters", err: err}
	}
	for _, name := range required {
		if _, ok := present[name]; !ok {
			return &validationError{kind: "Missing required parameters", err: fmt.Errorf("%q is missing", name)}
		}
	}

	return nil
}

// validate checks args against the declared parameters.
func (t *Tool) validate(args Arguments) error {
	declared := map[string]*Schema{}
	for _, p := range t.params {
		declared[p.Name] = p
	}
	for _, name := range t.required {
		if _, ok := args[name]; !ok {
			return &validationError{kind: "Missing required parameters", err: fmt.Errorf("%q is missing", name)}
		}
	}
	for name, value := range args {
		p, ok := declared[name]
		if !ok {
			return &validationError{kind: "Unknown parameters", err: fmt.Errorf("%q isn't a parameter", name)}
		}
		if !fits(p, value) {
			return &validationError{kind: "Type mismatch", err: fmt.Errorf("%q isn't a %s", name, p.Type)}
		}
	}

	return nil
}

// fits reports whether value has the schema's JSON type.
func fits(s *Schema, value any) bool {
	if value == nil {
		return s.Nullable || s.Type == ""
	}
	switch s.Type {
	case "string":
		_, ok := value.(string)
		return ok
	case "number":
		switch value.(type) {
		case json.Number, float64, int, int64:
			return true
		}
		return false
	case "integer":
		switch v := value.(type) {
		case json.Number:
			if _, err := v.Int64(); err == nil {
				return true
			}
			f, err := v.Float64()
			return err == nil && f == math.Trunc(f)
		case float64:
			return v == math.Trunc(v)
		case int, int64:
			return true
		}
		return false
	case "boolean":
		_, ok := value.(bool)
		return ok
	case "array":
		_, ok := value.([]any)
		return ok
	case "object":
		_, ok := value.(map[string]any)
		return ok
	}

	return true
}

// expected describes the parameters for a validation error.
func (t *Tool) expected() string {
	required := map[string]bool{}
	for _, name := range t.required {
		required[name] = true
	}
	parts := make([]string, 0, len(t.params))
	for _, p := range t.params {
		typ := p.Type
		if typ == "" {
			typ = "any"
		}
		if required[p.Name] {
			typ += ", required"
		}
		parts = append(parts, fmt.Sprintf("%s (%s)", p.Name, typ))
	}

	return strings.Join(parts, ", ")
}

// failureText is what the model receives for a failed call.
func (t *Tool) failureText(err error, call ToolCall) string {
	if t.failed != nil {
		return t.failed(err, call.Args())
	}
	var invalid *validationError
	if errors.As(err, &invalid) {
		received := strings.TrimSpace(call.Arguments)
		if received == "" {
			received = "{}"
		}

		return fmt.Sprintf("Parameter validation error: %s. Expected: [%s]. Received: %s. Please provide correct parameter types and names.",
			invalid.kind, t.expected(), received)
	}

	return fmt.Sprintf("Tool execution error: %s. This error occurred during tool execution, not due to invalid parameters.", err)
}

// toolRun is the outcome of one call.
type toolRun struct {
	result ToolResult
	err    error
}

// runTools runs calls with tools, the concurrent ones at once, and returns
// the results in the calls' order. Every call runs even when another fails.
// The error is the failures of tools without error handling.
func runTools(ctx context.Context, tools []*Tool, calls []ToolCall, handleErrors bool) ([]ToolResult, error) {
	runs := make([]toolRun, len(calls))
	var concurrent []func(ctx context.Context) error
	var sequential []int
	for i, call := range calls {
		tool, _ := findTool(tools, call.Name)
		if tool != nil && tool.concurrent {
			concurrent = append(concurrent, func(ctx context.Context) error {
				runs[i] = runTool(ctx, tools, call, handleErrors)
				return nil
			})
		} else {
			sequential = append(sequential, i)
		}
	}
	if len(concurrent) > 0 {
		_ = task.Run(ctx, concurrent...)
	}
	for _, i := range sequential {
		runs[i] = runTool(ctx, tools, calls[i], handleErrors)
	}

	results := make([]ToolResult, len(runs))
	var errs []error
	for i, run := range runs {
		results[i] = run.result
		if run.err != nil {
			errs = append(errs, run.err)
		}
	}

	return results, errors.Join(errs...)
}

func findTool(tools []*Tool, name string) (*Tool, error) {
	var found *Tool
	for _, t := range tools {
		if t == nil || t.name != name {
			continue
		}
		if found != nil {
			return nil, fmt.Errorf("prism: more than one tool is named %q", name)
		}
		found = t
	}
	if found == nil {
		return nil, fmt.Errorf("%w: %q", ErrToolNotFound, name)
	}

	return found, nil
}

// runTool runs one call, turning a panic into an error.
func runTool(ctx context.Context, tools []*Tool, call ToolCall, handleErrors bool) (run toolRun) {
	run.result = ToolResult{ToolCallID: call.ID, ToolName: call.Name, Arguments: call.Arguments}

	tool, err := findTool(tools, call.Name)
	if err != nil {
		run.result.Result = err.Error()
		run.result.Failed = true

		return run
	}
	if tool.handler == nil {
		tool = tool.Using(nil)
	}

	output, err := func() (out ToolOutput, err error) {
		defer func() {
			if p := recover(); p != nil {
				err = fmt.Errorf("panic: %v\n%s", p, debug.Stack())
			}
		}()

		return tool.handler(ctx, call)
	}()
	if err == nil {
		run.result.Result = output.Result
		run.result.Artifacts = output.Artifacts

		return run
	}

	if tool.noErrors || (!handleErrors && tool.failed == nil) {
		run.err = &ToolError{Tool: call.Name, Err: err}
	}
	run.result.Result = tool.failureText(firstLine(err), call)
	run.result.Failed = true

	return run
}

// firstLine drops a panic's stack trace from what the model sees.
func firstLine(err error) error {
	msg := err.Error()
	if i := strings.Index(msg, "\ngoroutine "); i >= 0 {
		return &trimmedError{msg: msg[:i], err: err}
	}

	return err
}

type trimmedError struct {
	msg string
	err error
}

func (e *trimmedError) Error() string { return e.msg }
func (e *trimmedError) Unwrap() error { return e.err }
