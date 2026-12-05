package prism_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"go.laravel.com/httpclienttest"

	prism "github.com/orhan17/laravel-prism-go"
)

// callTools is a Chat Completions answer that calls tools, each given as a
// name and its JSON arguments.
func callTools(calls ...string) httpclienttest.Response {
	var items []string
	for i := 0; i+1 < len(calls); i += 2 {
		args, _ := json.Marshal(calls[i+1])
		items = append(items, fmt.Sprintf(`{"id":"call_%d","type":"function","function":{"name":%q,"arguments":%s}}`, i/2, calls[i], args))
	}

	return httpclienttest.Text(`{"choices":[{"message":{"content":"","tool_calls":[` + strings.Join(items, ",") + `]},"finish_reason":"tool_calls"}]}`)
}

func answer(text string) httpclienttest.Response {
	return httpclienttest.Text(`{"choices":[{"message":{"content":"` + text + `"},"finish_reason":"stop"}]}`)
}

// toolResults returns the tool messages of the nth request.
func toolResults(t *testing.T, http *httpclienttest.Fake, n int) []string {
	t.Helper()
	var out []string
	for _, m := range path(sent(t, http, n), "messages").([]any) {
		if path(m, "role") == "tool" {
			out = append(out, path(m, "content").(string))
		}
	}

	return out
}

func TestToolFailuresGoToTheModel(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		callTools(
			"weather", `{"city":42}`,
			"weather", `{"town":"Baku"}`,
			"weather", `{}`,
			"missing", `{}`,
			"weather", `{"city":"Paris"}`,
			"weather", `not json`,
			"panics", `{}`,
		),
		answer("Done."),
	))
	weather := prism.NewTool("weather").For("Weather").WithStringParameter("city", "The city").
		Using(func(_ context.Context, a prism.Arguments) (string, error) {
			if a.String("city") == "Paris" {
				return "", errors.New("the weather service is down")
			}
			return "sunny", nil
		})
	panics := prism.NewTool("panics").Using(func(context.Context, prism.Arguments) (string, error) { panic("boom") })

	res, err := prism.Text().Using(prism.Groq, "m").WithTools(weather, panics).WithMaxSteps(3).WithPrompt("?").AsText(client.Context())
	noError(t, err)
	equal(t, "answer", res.Text, "Done.")

	results := toolResults(t, http, 1)
	equal(t, "count", len(results), 7)
	want := []string{
		`Parameter validation error: Type mismatch. Expected: [city (string, required)]. Received: {"city":42}. Please provide correct parameter types and names.`,
		`Parameter validation error: Missing required parameters. Expected: [city (string, required)]. Received: {"town":"Baku"}. Please provide correct parameter types and names.`,
		`Parameter validation error: Missing required parameters. Expected: [city (string, required)]. Received: {}. Please provide correct parameter types and names.`,
		`prism: tool not found: "missing"`,
		`Tool execution error: the weather service is down. This error occurred during tool execution, not due to invalid parameters.`,
		`Parameter validation error: Invalid parameters. Expected: [city (string, required)]. Received: not json. Please provide correct parameter types and names.`,
		`Tool execution error: panic: boom. This error occurred during tool execution, not due to invalid parameters.`,
	}
	for i, w := range want {
		equal(t, fmt.Sprint("result ", i), results[i], w)
	}
	for i, r := range res.ToolResults {
		equal(t, fmt.Sprint("failed ", i), r.Failed, true)
	}
}

func TestToolErrorHandlingCanBeTurnedOff(t *testing.T) {
	client := newApp(t)
	fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		callTools("strict", `{}`, "ok", `{}`),
		callTools("loose", `{}`),
		answer("Recovered."),
		callTools("loose", `{}`, "handled", `{}`),
		answer("Recovered again."),
	))
	var okRan atomic.Int32
	boom := errors.New("boom")
	strict := prism.NewTool("strict").WithoutErrorHandling().Using(func(context.Context, prism.Arguments) (string, error) { return "", boom })
	ok := prism.NewTool("ok").Using(func(context.Context, prism.Arguments) (string, error) { okRan.Add(1); return "fine", nil })
	loose := prism.NewTool("loose").Using(func(context.Context, prism.Arguments) (string, error) { return "", boom })
	handled := prism.NewTool("handled").Failed(func(err error, _ prism.Arguments) string { return "custom: " + err.Error() }).
		Using(func(context.Context, prism.Arguments) (string, error) { return "", boom })
	req := prism.Text().Using(prism.Groq, "m").WithMaxSteps(3).WithPrompt("?")

	_, err := req.WithTools(strict, ok).AsText(client.Context())
	var toolErr *prism.ToolError
	if !errors.As(err, &toolErr) || toolErr.Tool != "strict" || !errors.Is(err, boom) {
		t.Fatalf("got %v, want the strict tool's error", err)
	}
	equal(t, "the other tool still ran", okRan.Load(), int32(1))

	res, err := req.WithTools(loose).AsText(client.Context())
	noError(t, err)
	equal(t, "handled by default", res.Text, "Recovered.")

	_, err = req.WithTools(loose, handled).WithoutToolErrorHandling().AsText(client.Context())
	if !errors.As(err, &toolErr) || toolErr.Tool != "loose" {
		t.Fatalf("got %v, want the loose tool's error", err)
	}
	if strings.Contains(err.Error(), "handled") {
		t.Errorf("a tool with a Failed handler failed the request: %v", err)
	}
}

func TestConcurrentToolsRunTogetherAndKeepTheirOrder(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		callTools("slow", `{"n":1}`, "plain", `{}`, "slow", `{"n":2}`),
		answer("ok"),
	))
	var running, peak atomic.Int32
	release := make(chan struct{})
	started := make(chan struct{}, 2)
	slow := prism.NewTool("slow").WithNumberParameter("n", "").Concurrent().
		Using(func(_ context.Context, a prism.Arguments) (string, error) {
			now := running.Add(1)
			for {
				old := peak.Load()
				if now <= old || peak.CompareAndSwap(old, now) {
					break
				}
			}
			started <- struct{}{}
			select {
			case <-release:
			case <-time.After(2 * time.Second):
			}
			running.Add(-1)
			if a.Int("n") == 2 {
				panic("second")
			}
			return fmt.Sprint("slow ", a.Int("n")), nil
		})
	plain := prism.NewTool("plain").Using(func(context.Context, prism.Arguments) (string, error) { return "plain", nil })
	go func() {
		<-started
		<-started
		close(release)
	}()

	res, err := prism.Text().Using(prism.Groq, "m").WithTools(slow, plain).WithMaxSteps(2).WithPrompt("?").AsText(client.Context())
	noError(t, err)
	equal(t, "ran together", peak.Load(), int32(2))
	results := toolResults(t, http, 1)
	equal(t, "first", results[0], "slow 1")
	equal(t, "second", results[1], "plain")
	equal(t, "third", strings.HasPrefix(results[2], "Tool execution error: panic: second."), true)
	equal(t, "ids", res.ToolResults[2].ToolCallID, "call_2")
	if strings.Contains(results[2], "goroutine") {
		t.Errorf("the stack reached the model: %s", results[2])
	}
}

type weatherArgs struct {
	City  string  `json:"city" description:"The city"`
	Units *string `json:"units,omitempty" enum:"c,f"`
}

func TestTypedTools(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		callTools("weather", `{"city":"Baku","units":"c"}`, "weather", `{"city":"Baku","extra":1}`, "weather", `{"city":7}`, "weather", ``),
		answer("ok"),
	))
	var got []weatherArgs
	weather, err := prism.ToolFor("weather", "Weather", func(_ context.Context, a weatherArgs) (string, error) {
		got = append(got, a)
		return "sunny in " + a.City, nil
	})
	noError(t, err)

	_, err = prism.Text().Using(prism.Groq, "m").WithTools(weather).WithMaxSteps(2).WithPrompt("?").AsText(client.Context())
	noError(t, err)

	equal(t, "calls", len(got), 1)
	equal(t, "units", *got[0].Units, "c")
	results := toolResults(t, http, 1)
	equal(t, "ok", results[0], "sunny in Baku")
	equal(t, "unknown field", strings.HasPrefix(results[1], "Parameter validation error: Unknown parameters."), true)
	equal(t, "type", strings.HasPrefix(results[2], "Parameter validation error: Type mismatch."), true)
	equal(t, "empty arguments", strings.HasPrefix(results[3], "Parameter validation error: Missing required parameters."), true)

	def := path(sent(t, http, 0), "tools", 0, "function", "parameters")
	equal(t, "required", path(def, "required", 0), any("city"))
	equal(t, "description", path(def, "properties", "city", "description"), any("The city"))
	equal(t, "enum", path(def, "properties", "units", "enum", 1), any("f"))

	if _, err := prism.ToolFor[func()]("bad", "", nil); err == nil {
		t.Error("a func type made a tool")
	}
}

func TestOneStepRunsTheToolsAndStops(t *testing.T) {
	client := newApp(t)
	http := fakeHTTP(client).Respond("api.groq.com/*", callTools("noop", `{}`))
	var ran atomic.Bool
	noop := prism.NewTool("noop").Using(func(context.Context, prism.Arguments) (string, error) { ran.Store(true); return "done", nil })

	res, err := prism.Text().Using(prism.Groq, "m").WithTools(noop).WithPrompt("?").AsText(client.Context())
	noError(t, err)
	equal(t, "ran", ran.Load(), true)
	equal(t, "finish", res.FinishReason, prism.FinishToolCalls)
	equal(t, "result", res.ToolResults[0].Result, "done")
	equal(t, "steps", len(res.Steps), 1)
	equal(t, "messages", len(res.Messages), 3)
	http.AssertSentCount(1)
}

func TestToolBuildersAndArguments(t *testing.T) {
	base := prism.NewTool("search").For("Search the docs")
	full := base.WithStringParameter("q", "").WithBooleanParameter("exact", "").
		WithArrayParameter("tags", "", prism.StringSchema("", "")).WithEnumParameter("lang", "", "go", "php").
		WithObjectParameter("filter", "", []*prism.Schema{prism.IntegerSchema("year", "")}).
		WithParameter(prism.NumberSchema("boost", ""), false).WithParameter(nil, true).
		WithProviderOptions(map[string]any{"cache_control": map[string]any{"type": "ephemeral"}})

	equal(t, "name", full.Name(), "search")
	equal(t, "description", full.Description(), "Search the docs")
	equal(t, "base untouched", len(base.Parameters()["properties"].(map[string]any)), 0)
	params := full.Parameters()
	equal(t, "params", len(params["properties"].(map[string]any)), 6)
	equal(t, "required", len(params["required"].([]string)), 5)

	args := prism.Arguments{"s": "x", "f": 2.5, "b": true, "o": map[string]any{"year": 2026.0}}
	equal(t, "string", args.String("s"), "x")
	equal(t, "float", args.Float("f"), 2.5)
	equal(t, "int", args.Int("f"), 2)
	equal(t, "bool", args.Bool("b"), true)
	equal(t, "missing", args.String("nope"), "")
	equal(t, "wrong type", args.Float("s"), 0.0)
	var o struct{ Year int }
	noError(t, prism.Arguments(args["o"].(map[string]any)).Decode(&o))
	equal(t, "decode", o.Year, 2026)

	equal(t, "bad call args", len(prism.ToolCall{Arguments: "nope"}.Args()), 0)

	var none *prism.Tool
	equal(t, "nil tool", none.For("x").Description(), "x")
}

func TestStructuredRequestsCanCallToolsFirst(t *testing.T) {
	client := newApp(t)
	fakeHTTP(client).Respond("api.groq.com/*", httpclienttest.NewSequence(
		httpclienttest.Text(`{"choices":[{"message":{"content":"Let me look that up.","tool_calls":[
			{"id":"call_0","type":"function","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`),
		answer(`{\"year\":2010}`),
	))
	lookup := prism.NewTool("lookup").Using(func(context.Context, prism.Arguments) (string, error) { return "2010", nil })
	schema := prism.ObjectSchema("movie", "", []*prism.Schema{prism.IntegerSchema("year", "")}, "year")

	res, err := prism.Structured().Using(prism.Groq, "m").WithSchema(schema).WithTools(lookup).WithMaxSteps(2).
		WithPrompt("When was Inception released?").AsStructured(client.Context())
	noError(t, err)
	equal(t, "year", res.Structured["year"], any(2010.0))
	equal(t, "steps", len(res.Steps), 2)
	equal(t, "tool step has no output", res.Steps[0].Structured == nil, true)
}
