package prism

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"slices"
	"time"

	"go.laravel.com/db"
)

// EmbeddingsRequest is what an embeddings request asks for.
type EmbeddingsRequest struct {
	Provider        Provider
	Model           string
	ProviderConfig  ProviderConfig
	Inputs          []string
	ProviderOptions map[string]any
	Timeout         time.Duration
	Retry           Retry
}

func (r EmbeddingsRequest) clone() EmbeddingsRequest {
	r.Inputs = slices.Clone(r.Inputs)
	r.ProviderOptions = maps.Clone(r.ProviderOptions)
	r.Retry.Waits = slices.Clone(r.Retry.Waits)
	r.ProviderConfig.Beta = slices.Clone(r.ProviderConfig.Beta)
	r.ProviderConfig.Headers = maps.Clone(r.ProviderConfig.Headers)

	return r
}

// PendingEmbeddings builds an embeddings request. Each method returns a new
// PendingEmbeddings.
type PendingEmbeddings struct {
	req EmbeddingsRequest
	err error
}

// ErrNoInput is returned by an embeddings request without input.
var ErrNoInput = errors.New("prism: the embeddings request has no input; call FromInput")

// Embeddings starts an embeddings request.
func Embeddings() *PendingEmbeddings { return &PendingEmbeddings{} }

func (p *PendingEmbeddings) with(change func(r *EmbeddingsRequest)) *PendingEmbeddings {
	c := &PendingEmbeddings{}
	if p != nil {
		c.req, c.err = p.req.clone(), p.err
	}
	change(&c.req)

	return c
}

// Request returns a copy of what the request asks for.
func (p *PendingEmbeddings) Request() EmbeddingsRequest {
	if p == nil {
		return EmbeddingsRequest{}
	}

	return p.req.clone()
}

// Using sets the provider and model, and optionally overrides the
// provider's settings.
func (p *PendingEmbeddings) Using(provider Provider, model string, config ...ProviderConfig) *PendingEmbeddings {
	return p.with(func(r *EmbeddingsRequest) {
		r.Provider, r.Model = provider, model
		for _, c := range config {
			r.ProviderConfig = r.ProviderConfig.merge(c)
		}
	})
}

// UsingProviderConfig overrides the provider's settings with the non-empty
// fields of config.
func (p *PendingEmbeddings) UsingProviderConfig(config ProviderConfig) *PendingEmbeddings {
	return p.with(func(r *EmbeddingsRequest) { r.ProviderConfig = r.ProviderConfig.merge(config) })
}

// FromInput adds a text to embed.
func (p *PendingEmbeddings) FromInput(input string) *PendingEmbeddings {
	return p.with(func(r *EmbeddingsRequest) { r.Inputs = append(r.Inputs, input) })
}

// FromInputs adds texts to embed, one embedding each.
func (p *PendingEmbeddings) FromInputs(inputs ...string) *PendingEmbeddings {
	return p.with(func(r *EmbeddingsRequest) { r.Inputs = append(r.Inputs, inputs...) })
}

// FromFile adds the contents of a text file. A file that can't be read
// fails the request.
func (p *PendingEmbeddings) FromFile(path string) *PendingEmbeddings {
	data, err := os.ReadFile(path)
	c := p.with(func(r *EmbeddingsRequest) {
		if err == nil {
			r.Inputs = append(r.Inputs, string(data))
		}
	})
	if err != nil && c.err == nil {
		c.err = fmt.Errorf("prism: read the embeddings input: %w", err)
	}

	return c
}

// WithProviderOptions adds fields to the provider's request, such as
// {"dimensions": 256} for OpenAI.
func (p *PendingEmbeddings) WithProviderOptions(options map[string]any) *PendingEmbeddings {
	return p.with(func(r *EmbeddingsRequest) {
		if r.ProviderOptions == nil {
			r.ProviderOptions = map[string]any{}
		}
		maps.Copy(r.ProviderOptions, options)
	})
}

// WithClientTimeout replaces Config.RequestTimeout for this request.
func (p *PendingEmbeddings) WithClientTimeout(timeout time.Duration) *PendingEmbeddings {
	return p.with(func(r *EmbeddingsRequest) { r.Timeout = timeout })
}

// WithClientRetry retries failures that may succeed when repeated.
func (p *PendingEmbeddings) WithClientRetry(times int, waits ...time.Duration) *PendingEmbeddings {
	return p.with(func(r *EmbeddingsRequest) { r.Retry = Retry{Times: times, Waits: slices.Clone(waits)} })
}

// AsEmbeddings sends the request and returns one embedding per input.
func (p *PendingEmbeddings) AsEmbeddings(ctx context.Context) (*EmbeddingsResponse, error) {
	if p != nil && p.err != nil {
		return nil, p.err
	}
	req := p.Request()
	if len(req.Inputs) == 0 {
		return nil, ErrNoInput
	}
	prism, cfg, err := resolve(ctx, req.Provider, req.ProviderConfig)
	if err != nil {
		return nil, err
	}
	if fake := prism.currentFake(); fake != nil {
		fake.ProviderConfig(cfg)
		return fake.Embeddings(ctx, req)
	}
	d, err := driverFor(prism, req.Provider, cfg, req.Timeout, req.Retry)
	if err != nil {
		return nil, err
	}

	return d.embed(ctx, req)
}

// SearchEmbedder returns a search.Embedder for laravel.Options.SearchEmbedder,
// so Laravel's semantic and hybrid searches embed with this provider and
// model:
//
//	SearchEmbedder: prism.SearchEmbedder(prism.OpenAI, "text-embedding-3-small"),
//
// Pass a request to set options, such as Embeddings().WithProviderOptions.
func SearchEmbedder(provider Provider, model string, base ...*PendingEmbeddings) Embedder {
	p := Embeddings()
	if len(base) > 0 && base[0] != nil {
		p = base[0]
	}

	return Embedder{request: p.Using(provider, model)}
}

// Embedder embeds texts for Laravel's search. Build one with
// [SearchEmbedder].
type Embedder struct {
	request *PendingEmbeddings
}

// Embed returns one embedding of each text, in order.
func (e Embedder) Embed(ctx context.Context, texts []string) ([]db.Vector, error) {
	if len(texts) == 0 {
		return []db.Vector{}, nil
	}
	res, err := e.request.FromInputs(texts...).AsEmbeddings(ctx)
	if err != nil {
		return nil, err
	}
	if len(res.Embeddings) != len(texts) {
		return nil, fmt.Errorf("prism: asked for %d embeddings, got %d", len(texts), len(res.Embeddings))
	}
	vectors := make([]db.Vector, len(res.Embeddings))
	for i, e := range res.Embeddings {
		v := make(db.Vector, len(e.Embedding))
		for j, f := range e.Embedding {
			v[j] = float32(f)
		}
		vectors[i] = v
	}

	return vectors, nil
}
