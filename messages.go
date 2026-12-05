package prism

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"mime"
	"net/http"
	"os"
	"path/filepath"
	"strings"
)

// Message is one turn of a conversation: a [SystemMessage], [UserMessage],
// [AssistantMessage] or [ToolResultMessage].
type Message interface {
	// Role is "system", "user", "assistant" or "tool".
	Role() string
	isMessage()
}

// SystemMessage gives the model instructions. Providers without system
// messages in the conversation, such as Anthropic and Gemini, receive it as
// a system prompt.
type SystemMessage struct {
	Content string `json:"content"`
}

// UserMessage is what the user says, with optional media.
type UserMessage struct {
	Content string  `json:"content"`
	Media   []Media `json:"media,omitempty"`
}

// AssistantMessage is a reply of the model, with the tools it called.
type AssistantMessage struct {
	Content   string     `json:"content"`
	ToolCalls []ToolCall `json:"tool_calls,omitempty"`
	// AdditionalContent carries what the provider needs back exactly as it
	// sent it, such as Anthropic's signed thinking blocks and OpenAI's
	// reasoning items. Store it with the message when you keep
	// conversations.
	AdditionalContent map[string]any `json:"additional_content,omitempty"`
}

// ToolResultMessage carries the results of the tools the previous
// assistant message called.
type ToolResultMessage struct {
	ToolResults []ToolResult `json:"tool_results"`
}

func (SystemMessage) Role() string     { return "system" }
func (UserMessage) Role() string       { return "user" }
func (AssistantMessage) Role() string  { return "assistant" }
func (ToolResultMessage) Role() string { return "tool" }

func (SystemMessage) isMessage()     {}
func (UserMessage) isMessage()       {}
func (AssistantMessage) isMessage()  {}
func (ToolResultMessage) isMessage() {}

// System returns a SystemMessage.
func System(content string) SystemMessage { return SystemMessage{Content: content} }

// User returns a UserMessage.
func User(content string, media ...Media) UserMessage {
	return UserMessage{Content: content, Media: media}
}

// Assistant returns an AssistantMessage.
func Assistant(content string, toolCalls ...ToolCall) AssistantMessage {
	return AssistantMessage{Content: content, ToolCalls: toolCalls}
}

// MarshalMessages encodes a conversation, such as a response's Messages, so
// you can store it and continue it later with [UnmarshalMessages].
func MarshalMessages(messages []Message) ([]byte, error) {
	out := make([]json.RawMessage, 0, len(messages))
	for _, m := range messages {
		if m == nil {
			continue
		}
		body, err := json.Marshal(m)
		if err != nil {
			return nil, err
		}
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(body, &fields); err != nil {
			return nil, err
		}
		fields["role"], _ = json.Marshal(m.Role())
		encoded, err := json.Marshal(fields)
		if err != nil {
			return nil, err
		}
		out = append(out, encoded)
	}

	return json.Marshal(out)
}

// UnmarshalMessages decodes a conversation that [MarshalMessages] encoded.
func UnmarshalMessages(data []byte) ([]Message, error) {
	var raw []json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("prism: decode messages: %w", err)
	}
	messages := make([]Message, 0, len(raw))
	for i, item := range raw {
		var head struct {
			Role string `json:"role"`
		}
		if err := json.Unmarshal(item, &head); err != nil {
			return nil, fmt.Errorf("prism: decode message %d: %w", i, err)
		}
		var (
			m   Message
			err error
		)
		switch head.Role {
		case "system":
			var v SystemMessage
			err = json.Unmarshal(item, &v)
			m = v
		case "user":
			var v UserMessage
			err = json.Unmarshal(item, &v)
			m = v
		case "assistant":
			var v AssistantMessage
			err = json.Unmarshal(item, &v)
			m = v
		case "tool":
			var v ToolResultMessage
			err = json.Unmarshal(item, &v)
			m = v
		default:
			return nil, fmt.Errorf("prism: message %d has the unknown role %q", i, head.Role)
		}
		if err != nil {
			return nil, fmt.Errorf("prism: decode message %d: %w", i, err)
		}
		messages = append(messages, m)
	}

	return messages, nil
}

// MediaKind is the kind of a [Media].
type MediaKind string

const (
	ImageMedia    MediaKind = "image"
	DocumentMedia MediaKind = "document"
	AudioMedia    MediaKind = "audio"
	VideoMedia    MediaKind = "video"
)

// Media is an image, document, audio or video file in a user message. It
// holds either the file's bytes or a URL the provider fetches.
type Media struct {
	Kind     MediaKind `json:"kind"`
	MimeType string    `json:"mime_type,omitempty"`
	Data     []byte    `json:"data,omitempty"`
	URL      string    `json:"url,omitempty"`
	// Title names a document, for providers that show it to the model.
	Title string `json:"title,omitempty"`
}

// Image returns an image from its bytes. An empty mimeType is detected from
// the bytes.
func Image(data []byte, mimeType string) Media { return newMedia(ImageMedia, data, mimeType) }

// ImageURL returns an image the provider fetches from url.
func ImageURL(url string) Media { return Media{Kind: ImageMedia, URL: url} }

// Document returns a document, such as a PDF, from its bytes.
func Document(data []byte, mimeType string) Media { return newMedia(DocumentMedia, data, mimeType) }

// DocumentURL returns a document the provider fetches from url.
func DocumentURL(url string) Media { return Media{Kind: DocumentMedia, URL: url} }

// DocumentText returns a plain text document.
func DocumentText(text, title string) Media {
	return Media{Kind: DocumentMedia, MimeType: "text/plain", Data: []byte(text), Title: title}
}

// Audio returns an audio file from its bytes.
func Audio(data []byte, mimeType string) Media { return newMedia(AudioMedia, data, mimeType) }

// Video returns a video file from its bytes.
func Video(data []byte, mimeType string) Media { return newMedia(VideoMedia, data, mimeType) }

// VideoURL returns a video the provider fetches from url, such as a YouTube
// link for Gemini.
func VideoURL(url string) Media { return Media{Kind: VideoMedia, URL: url} }

// MediaFromBase64 returns media from base64-encoded bytes.
func MediaFromBase64(kind MediaKind, encoded, mimeType string) (Media, error) {
	data, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil {
		return Media{}, fmt.Errorf("prism: the %s isn't valid base64: %w", kind, err)
	}

	return newMedia(kind, data, mimeType), nil
}

// MediaFromPath reads a file into media. The MIME type comes from the
// file's extension, or from its bytes when the extension is unknown.
func MediaFromPath(kind MediaKind, path string) (Media, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Media{}, fmt.Errorf("prism: read the %s: %w", kind, err)
	}
	m := newMedia(kind, data, mime.TypeByExtension(filepath.Ext(path)))
	if kind == DocumentMedia {
		m.Title = filepath.Base(path)
	}

	return m, nil
}

func newMedia(kind MediaKind, data []byte, mimeType string) Media {
	if mimeType == "" && len(data) > 0 {
		mimeType = http.DetectContentType(data)
	}
	if i := strings.IndexByte(mimeType, ';'); i >= 0 {
		mimeType = mimeType[:i]
	}

	return Media{Kind: kind, MimeType: mimeType, Data: data}
}

// base64Data returns the media's bytes in base64.
func (m Media) base64Data() string { return base64.StdEncoding.EncodeToString(m.Data) }

// dataURL returns the media as a data: URL, or its URL.
func (m Media) dataURL() string {
	if m.URL != "" {
		return m.URL
	}

	return "data:" + m.MimeType + ";base64," + m.base64Data()
}

// checkMediaURLs returns ErrUnsupported for the first media URL in the
// turn's messages that readable refuses, so a provider that can't fetch
// arbitrary URLs fails before the request instead of answering without the
// file.
func checkMediaURLs(t *turn, provider Provider, readable func(url string) bool) error {
	for _, m := range t.messages {
		user, ok := m.(UserMessage)
		if !ok {
			continue
		}
		for _, media := range user.Media {
			if media.URL != "" && len(media.Data) == 0 && !readable(media.URL) {
				return fmt.Errorf("%w: %s can't fetch media from %s; send the bytes instead", ErrUnsupported, provider, media.URL)
			}
		}
	}

	return nil
}
