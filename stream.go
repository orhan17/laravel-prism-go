package prism

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"iter"
	"strings"

	"go.laravel.com/date"
)

// EventType names a stream event, as Prism's event streams name them.
type EventType string

const (
	EventStreamStart      EventType = "stream_start"
	EventStepStart        EventType = "step_start"
	EventTextStart        EventType = "text_start"
	EventTextDelta        EventType = "text_delta"
	EventTextComplete     EventType = "text_complete"
	EventThinkingStart    EventType = "thinking_start"
	EventThinkingDelta    EventType = "thinking_delta"
	EventThinkingComplete EventType = "thinking_complete"
	EventToolCall         EventType = "tool_call"
	EventToolCallDelta    EventType = "tool_call_delta"
	EventToolResult       EventType = "tool_result"
	EventArtifact         EventType = "artifact"
	EventStepFinish       EventType = "step_finish"
	EventError            EventType = "error"
	EventStreamEnd        EventType = "stream_end"
)

// StreamEvent is one event of a stream. Switch on its type:
//
//	switch e := event.(type) {
//	case prism.TextDeltaEvent:
//		fmt.Print(e.Delta)
//	case prism.StreamEndEvent:
//		fmt.Println(e.FinishReason)
//	}
type StreamEvent interface {
	Type() EventType
}

// EventBase is what every event has.
type EventBase struct {
	ID        string `json:"id"`
	Timestamp int64  `json:"timestamp"`
}

// StreamStartEvent starts the stream.
type StreamStartEvent struct {
	EventBase
	Model    string `json:"model"`
	Provider string `json:"provider"`
}

// StepStartEvent starts a round trip.
type StepStartEvent struct{ EventBase }

// TextStartEvent starts a text message.
type TextStartEvent struct {
	EventBase
	MessageID string `json:"message_id"`
}

// TextDeltaEvent is a piece of text.
type TextDeltaEvent struct {
	EventBase
	Delta     string `json:"delta"`
	MessageID string `json:"message_id"`
}

// TextCompleteEvent ends a text message.
type TextCompleteEvent struct {
	EventBase
	MessageID string `json:"message_id"`
}

// ThinkingStartEvent starts the model's reasoning.
type ThinkingStartEvent struct {
	EventBase
	ReasoningID string `json:"reasoning_id"`
}

// ThinkingEvent is a piece of the model's reasoning.
type ThinkingEvent struct {
	EventBase
	Delta       string `json:"delta"`
	ReasoningID string `json:"reasoning_id"`
}

// ThinkingCompleteEvent ends the model's reasoning.
type ThinkingCompleteEvent struct {
	EventBase
	ReasoningID string `json:"reasoning_id"`
}

// ToolCallDeltaEvent is a piece of a tool call's arguments.
type ToolCallDeltaEvent struct {
	EventBase
	ToolID    string `json:"tool_id"`
	ToolName  string `json:"tool_name"`
	Delta     string `json:"delta"`
	MessageID string `json:"message_id"`
}

// ToolCallEvent is a complete tool call.
type ToolCallEvent struct {
	EventBase
	ToolCall  ToolCall
	MessageID string
}

// ToolResultEvent is a tool's result.
type ToolResultEvent struct {
	EventBase
	ToolResult ToolResult
	MessageID  string
	Success    bool
}

// ArtifactEvent is a file a tool produced.
type ArtifactEvent struct {
	EventBase
	Artifact   Artifact `json:"artifact"`
	ToolCallID string   `json:"tool_call_id"`
	ToolName   string   `json:"tool_name"`
	MessageID  string   `json:"message_id"`
}

// ErrorEvent is an error the provider reported in the stream. It ends the
// step, whose finish reason is then FinishError.
type ErrorEvent struct {
	EventBase
	ErrorType   string `json:"error_type"`
	Message     string `json:"message"`
	Recoverable bool   `json:"recoverable"`
}

// StepFinishEvent ends a round trip. Usage is nil when the provider didn't
// report it.
type StepFinishEvent struct {
	EventBase
	FinishReason FinishReason `json:"finish_reason"`
	Usage        *Usage       `json:"usage"`
	// AdditionalContent is the step's provider state, such as Anthropic's
	// signed thinking blocks, which [StreamedMessages] keeps so the
	// provider accepts the conversation back. It isn't sent to browsers.
	AdditionalContent map[string]any `json:"-"`
}

// StreamEndEvent ends the stream, with the usage of every step.
type StreamEndEvent struct {
	EventBase
	FinishReason FinishReason `json:"finish_reason"`
	Usage        Usage        `json:"usage"`
}

func (StreamStartEvent) Type() EventType      { return EventStreamStart }
func (StepStartEvent) Type() EventType        { return EventStepStart }
func (TextStartEvent) Type() EventType        { return EventTextStart }
func (TextDeltaEvent) Type() EventType        { return EventTextDelta }
func (TextCompleteEvent) Type() EventType     { return EventTextComplete }
func (ThinkingStartEvent) Type() EventType    { return EventThinkingStart }
func (ThinkingEvent) Type() EventType         { return EventThinkingDelta }
func (ThinkingCompleteEvent) Type() EventType { return EventThinkingComplete }
func (ToolCallDeltaEvent) Type() EventType    { return EventToolCallDelta }
func (ToolCallEvent) Type() EventType         { return EventToolCall }
func (ToolResultEvent) Type() EventType       { return EventToolResult }
func (ArtifactEvent) Type() EventType         { return EventArtifact }
func (ErrorEvent) Type() EventType            { return EventError }
func (StepFinishEvent) Type() EventType       { return EventStepFinish }
func (StreamEndEvent) Type() EventType        { return EventStreamEnd }

// MarshalJSON encodes the event as Prism's event streams send it.
func (e ToolCallEvent) MarshalJSON() ([]byte, error) {
	return json.Marshal(map[string]any{
		"id":         e.ID,
		"timestamp":  e.Timestamp,
		"tool_id":    e.ToolCall.ID,
		"tool_name":  e.ToolCall.Name,
		"arguments":  e.ToolCall.Args(),
		"message_id": e.MessageID,
	})
}

// MarshalJSON encodes the event as Prism's event streams send it.
func (e ToolResultEvent) MarshalJSON() ([]byte, error) {
	out := map[string]any{
		"id":           e.ID,
		"timestamp":    e.Timestamp,
		"tool_id":      e.ToolResult.ToolCallID,
		"tool_name":    e.ToolResult.ToolName,
		"args":         ToolCall{Arguments: e.ToolResult.Arguments}.Args(),
		"result":       e.ToolResult.Result,
		"message_id":   e.MessageID,
		"success":      e.Success,
		"error":        nil,
		"artifacts":    e.ToolResult.Artifacts,
		"tool_call_id": e.ToolResult.ToolCallID,
	}
	if !e.Success {
		out["error"] = e.ToolResult.Result
	}

	return json.Marshal(out)
}

// AsStream sends the request and returns its events as they arrive. The
// request starts when you range over the events, and stops when you stop.
// An error ends the events: check it in the loop.
//
//	for event, err := range prism.Text().Using(prism.OpenAI, "gpt-4o").WithPrompt("Hi").AsStream(ctx) {
//		if err != nil {
//			return err
//		}
//		// ...
//	}
func (p *PendingRequest) AsStream(ctx context.Context) iter.Seq2[StreamEvent, error] {
	req := p.Request()

	return func(yield func(StreamEvent, error) bool) {
		prism, cfg, err := resolve(ctx, req.Provider, req.ProviderConfig)
		if err != nil {
			yield(nil, err)
			return
		}
		if fake := prism.currentFake(); fake != nil {
			fake.ProviderConfig(cfg)
			fake.Stream(ctx, req)(yield)
			return
		}
		d, err := newDriver(prism, req, cfg)
		if err != nil {
			yield(nil, err)
			return
		}
		err = runStream(ctx, d, req, func(e StreamEvent) error {
			if !yield(e, nil) {
				return errStopped
			}
			return nil
		})
		if err != nil && !errors.Is(err, errStopped) {
			yield(nil, err)
		}
	}
}

// emitter stamps events with an ID and the application's time.
type emitter struct {
	ctx  context.Context
	emit func(StreamEvent) error
}

func (e *emitter) base() EventBase {
	return EventBase{ID: newID(), Timestamp: date.Now(e.ctx).Unix()}
}

// runStream runs the multi-step loop for AsStream.
func runStream(ctx context.Context, d driver, req Request, emit func(StreamEvent) error) error {
	em := &emitter{ctx: ctx, emit: emit}
	t := newTurn(d, req, false)
	if err := emit(StreamStartEvent{EventBase: em.base(), Model: req.Model, Provider: string(req.Provider)}); err != nil {
		return err
	}

	var total Usage
	finish := FinishStop
	for range max(req.MaxSteps, 1) {
		if err := emit(StepStartEvent{EventBase: em.base()}); err != nil {
			return err
		}
		s := &streamer{emitter: em, messageID: newID()}
		res, err := d.stream(ctx, t, s)
		if err != nil {
			return err
		}
		if err := s.closeAll(); err != nil {
			return err
		}
		if res.finish == "" {
			res.finish = FinishStop
		}
		if res.text == "" {
			res.text = s.fullText.String()
		}
		if s.fullThinking.Len() > 0 {
			if res.additional == nil {
				res.additional = map[string]any{}
			}
			if _, ok := res.additional["thinking"]; !ok {
				res.additional["thinking"] = s.fullThinking.String()
			}
		}
		step, _ := finishStep(t, res)
		total = total.Add(step.Usage)
		finish = step.FinishReason

		next, err := advance(ctx, t, &step)
		for _, result := range step.ToolResults {
			if err := emit(ToolResultEvent{EventBase: em.base(), ToolResult: result, MessageID: s.messageID, Success: !result.Failed}); err != nil {
				return err
			}
			for _, artifact := range result.Artifacts {
				if err := emit(ArtifactEvent{EventBase: em.base(), Artifact: artifact, ToolCallID: result.ToolCallID, ToolName: result.ToolName, MessageID: s.messageID}); err != nil {
					return err
				}
			}
		}
		if err != nil {
			return err
		}
		usage := step.Usage
		if err := emit(StepFinishEvent{EventBase: em.base(), FinishReason: step.FinishReason, Usage: &usage, AdditionalContent: step.AdditionalContent}); err != nil {
			return err
		}
		if !next {
			break
		}
	}

	return emit(StreamEndEvent{EventBase: em.base(), FinishReason: finish, Usage: total})
}

// streamer helps a driver emit one step's events in order: each text and
// thinking block opens before its deltas and closes before a tool call.
type streamer struct {
	*emitter
	messageID string

	textOpen     bool
	thinkingOpen bool
	reasoningID  string
	fullText     strings.Builder
	fullThinking strings.Builder
}

func (s *streamer) text(delta string) error {
	if delta == "" {
		return nil
	}
	if err := s.closeThinking(); err != nil {
		return err
	}
	if !s.textOpen {
		s.textOpen = true
		if err := s.emit(TextStartEvent{EventBase: s.base(), MessageID: s.messageID}); err != nil {
			return err
		}
	}
	s.fullText.WriteString(delta)

	return s.emit(TextDeltaEvent{EventBase: s.base(), Delta: delta, MessageID: s.messageID})
}

func (s *streamer) thinking(delta string) error {
	if delta == "" {
		return nil
	}
	if err := s.closeText(); err != nil {
		return err
	}
	if !s.thinkingOpen {
		s.thinkingOpen = true
		s.reasoningID = newID()
		if err := s.emit(ThinkingStartEvent{EventBase: s.base(), ReasoningID: s.reasoningID}); err != nil {
			return err
		}
	}
	s.fullThinking.WriteString(delta)

	return s.emit(ThinkingEvent{EventBase: s.base(), Delta: delta, ReasoningID: s.reasoningID})
}

func (s *streamer) toolCallDelta(id, name, delta string) error {
	if delta == "" {
		return nil
	}
	if err := s.closeAll(); err != nil {
		return err
	}

	return s.emit(ToolCallDeltaEvent{EventBase: s.base(), ToolID: id, ToolName: name, Delta: delta, MessageID: s.messageID})
}

func (s *streamer) toolCall(call ToolCall) error {
	if err := s.closeAll(); err != nil {
		return err
	}

	return s.emit(ToolCallEvent{EventBase: s.base(), ToolCall: call, MessageID: s.messageID})
}

// failure emits the provider's error in the stream.
func (s *streamer) failure(errorType, message string) error {
	if err := s.closeAll(); err != nil {
		return err
	}

	return s.emit(ErrorEvent{EventBase: s.base(), ErrorType: errorType, Message: message})
}

func (s *streamer) closeText() error {
	if !s.textOpen {
		return nil
	}
	s.textOpen = false

	return s.emit(TextCompleteEvent{EventBase: s.base(), MessageID: s.messageID})
}

func (s *streamer) closeThinking() error {
	if !s.thinkingOpen {
		return nil
	}
	s.thinkingOpen = false

	return s.emit(ThinkingCompleteEvent{EventBase: s.base(), ReasoningID: s.reasoningID})
}

func (s *streamer) closeAll() error {
	if err := s.closeThinking(); err != nil {
		return err
	}

	return s.closeText()
}

// emitToolCalls emits the calls a step ends with, unless it ends otherwise.
func (s *streamer) emitToolCalls(calls []ToolCall, finish FinishReason) error {
	if finish != FinishToolCalls {
		return nil
	}
	for _, call := range calls {
		if err := s.toolCall(call); err != nil {
			return err
		}
	}

	return nil
}

func newID() string {
	b := make([]byte, 12)
	_, _ = rand.Read(b)

	return hex.EncodeToString(b)
}
