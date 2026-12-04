package prism

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"runtime/debug"

	"go.laravel.com/broadcast"
	"go.laravel.com/web"
)

// StreamCallback runs once a stream ends, with every event it sent, such as
// to save the conversation. [StreamedMessages] turns the events into
// messages.
type StreamCallback func(ctx context.Context, events []StreamEvent) error

// AsEventStreamResponse streams the answer to the browser as server-sent
// events named as Prism names them, such as text_delta and stream_end,
// each with a JSON payload. The callbacks run once the stream ends.
//
//	route.Get("/chat", func(r *web.Request) *web.Response {
//		return prism.Text().Using(prism.Anthropic, "claude-sonnet-4-5").
//			WithPrompt(r.URL.Query().Get("message")).
//			AsEventStreamResponse(r)
//	})
func (p *PendingRequest) AsEventStreamResponse(r *web.Request, then ...StreamCallback) *web.Response {
	return web.StreamEvents(func(send func(web.Event) error) error {
		var events []StreamEvent
		var streamErr error
		for event, err := range p.AsStream(r) {
			if err != nil {
				streamErr = err
				break
			}
			events = append(events, event)
			payload, err := json.Marshal(event)
			if err != nil {
				return err
			}
			if err := send(web.Event{Name: string(event.Type()), Data: json.RawMessage(payload)}); err != nil {
				return err
			}
		}
		if streamErr != nil {
			payload, _ := json.Marshal(clientError(streamErr))
			_ = send(web.Event{Name: string(EventError), Data: json.RawMessage(payload)})
			r.Report(streamErr)
		}
		runCallbacks(r, r.Report, events, then)

		return nil
	})
}

// AsDataStreamResponse streams the answer in the Vercel AI SDK's UI message
// stream protocol, for the useChat hook of AI SDK 5.
func (p *PendingRequest) AsDataStreamResponse(r *web.Request, then ...StreamCallback) *web.Response {
	return web.Stream(func(w io.Writer) error {
		write := func(part map[string]any) error {
			payload, err := json.Marshal(part)
			if err != nil {
				return err
			}
			_, err = fmt.Fprintf(w, "data: %s\n\n", payload)
			return err
		}

		var events []StreamEvent
		var streamErr error
		for event, err := range p.AsStream(r) {
			if err != nil {
				streamErr = err
				break
			}
			events = append(events, event)
			for _, part := range dataParts(event) {
				if err := write(part); err != nil {
					return err
				}
			}
		}
		if streamErr != nil {
			_ = write(map[string]any{"type": "error", "errorText": clientError(streamErr)["message"]})
			r.Report(streamErr)
		}
		if _, err := io.WriteString(w, "data: [DONE]\n\n"); err != nil {
			return err
		}
		runCallbacks(r, r.Report, events, then)

		return nil
	}).WithHeader("Content-Type", "text/event-stream").
		WithHeader("Cache-Control", "no-cache").
		WithHeader("X-Accel-Buffering", "no").
		WithHeader("x-vercel-ai-ui-message-stream", "v1")
}

// dataParts maps an event to the AI SDK's stream parts.
func dataParts(event StreamEvent) []map[string]any {
	switch e := event.(type) {
	case StreamStartEvent:
		return []map[string]any{{"type": "start", "messageId": e.ID}}
	case StepStartEvent:
		return []map[string]any{{"type": "start-step"}}
	case TextStartEvent:
		return []map[string]any{{"type": "text-start", "id": e.MessageID}}
	case TextDeltaEvent:
		return []map[string]any{{"type": "text-delta", "id": e.MessageID, "delta": e.Delta}}
	case TextCompleteEvent:
		return []map[string]any{{"type": "text-end", "id": e.MessageID}}
	case ThinkingStartEvent:
		return []map[string]any{{"type": "reasoning-start", "id": e.ReasoningID}}
	case ThinkingEvent:
		return []map[string]any{{"type": "reasoning-delta", "id": e.ReasoningID, "delta": e.Delta}}
	case ThinkingCompleteEvent:
		return []map[string]any{{"type": "reasoning-end", "id": e.ReasoningID}}
	case ToolCallEvent:
		return []map[string]any{{"type": "tool-input-available", "toolCallId": e.ToolCall.ID, "toolName": e.ToolCall.Name, "input": e.ToolCall.Args()}}
	case ToolResultEvent:
		if !e.Success {
			return []map[string]any{{"type": "tool-output-error", "toolCallId": e.ToolResult.ToolCallID, "errorText": e.ToolResult.Result}}
		}
		return []map[string]any{{"type": "tool-output-available", "toolCallId": e.ToolResult.ToolCallID, "output": e.ToolResult.Result}}
	case ArtifactEvent:
		return []map[string]any{{"type": "data-artifact", "data": e}}
	case ErrorEvent:
		return []map[string]any{{"type": "error", "errorText": e.Message}}
	case StepFinishEvent:
		return []map[string]any{{"type": "finish-step"}}
	case StreamEndEvent:
		return []map[string]any{{"type": "finish", "messageMetadata": map[string]any{"finishReason": e.FinishReason, "usage": e.Usage}}}
	}

	return nil
}

// AsBroadcast streams the answer over WebSockets: each event is broadcast
// on the channels, named as Prism names it, such as text_delta. Run it in a
// queued job. The callbacks run once the stream ends.
func (p *PendingRequest) AsBroadcast(ctx context.Context, channels []broadcast.Channel, then ...StreamCallback) error {
	if len(channels) == 0 {
		return errors.New("prism: AsBroadcast needs at least one channel")
	}
	var events []StreamEvent
	var streamErr error
	for event, err := range p.AsStream(ctx) {
		if err != nil {
			streamErr = err
			break
		}
		events = append(events, event)
		for _, channel := range channels {
			if err := broadcast.SendNow(ctx, channel, string(event.Type()), event); err != nil {
				return err
			}
		}
	}
	if streamErr != nil {
		for _, channel := range channels {
			_ = broadcast.SendNow(ctx, channel, string(EventError), clientError(streamErr))
		}
	}
	var callbackErrs []error
	runCallbacks(ctx, func(err error) { callbackErrs = append(callbackErrs, err) }, events, then)

	return errors.Join(append([]error{streamErr}, callbackErrs...)...)
}

// runCallbacks runs every callback, even after one fails or panics, and
// reports each failure.
func runCallbacks(ctx context.Context, report func(error), events []StreamEvent, then []StreamCallback) {
	for _, callback := range then {
		if callback == nil {
			continue
		}
		func() {
			defer func() {
				if p := recover(); p != nil {
					report(fmt.Errorf("prism: a stream callback panicked: %v\n%s", p, debug.Stack()))
				}
			}()
			if err := callback(ctx, events); err != nil {
				report(err)
			}
		}()
	}
}

// clientError is what a browser learns about a failed stream: the kind of
// failure, not the provider's details.
func clientError(err error) map[string]any {
	kind, message := "error", "The AI provider couldn't answer."
	switch {
	case errors.Is(err, ErrRateLimited):
		kind, message = "rate_limited", "The AI provider is rate limiting requests. Try again later."
	case errors.Is(err, ErrOverloaded):
		kind, message = "overloaded", "The AI provider is overloaded. Try again later."
	case errors.Is(err, ErrRequestTooLarge):
		kind, message = "request_too_large", "The request is too large for the AI provider."
	}

	return map[string]any{"error_type": kind, "message": message, "recoverable": false}
}

// StreamedMessages rebuilds the assistant and tool result messages of a
// stream from its events, so a callback can save a conversation that
// WithMessages continues. Tool calls of a step that didn't end with
// FinishToolCalls are left out, as the provider never ran them.
func StreamedMessages(events []StreamEvent) []Message {
	var messages []Message
	var text string
	var thinking string
	var calls []ToolCall
	var results []ToolResult
	flush := func(finish FinishReason) {
		if finish != FinishToolCalls {
			calls, results = nil, nil
		}
		if text != "" || len(calls) > 0 {
			msg := AssistantMessage{Content: text, ToolCalls: calls}
			if thinking != "" {
				msg.AdditionalContent = map[string]any{"thinking": thinking}
			}
			messages = append(messages, msg)
		}
		if len(results) > 0 {
			messages = append(messages, ToolResultMessage{ToolResults: results})
		}
		text, thinking, calls, results = "", "", nil, nil
	}
	for _, event := range events {
		switch e := event.(type) {
		case TextDeltaEvent:
			text += e.Delta
		case ThinkingEvent:
			thinking += e.Delta
		case ToolCallEvent:
			calls = append(calls, e.ToolCall)
		case ToolResultEvent:
			results = append(results, e.ToolResult)
		case StepFinishEvent:
			flush(e.FinishReason)
		}
	}
	if text != "" || len(calls) > 0 {
		flush(FinishStop)
	}

	return messages
}
