package prism_test

import (
	"os"
	"strings"
	"testing"

	laravel "go.laravel.com"
	"go.laravel.com/httpclienttest"
	"go.laravel.com/search"

	prism "github.com/orhan17/laravel-prism-go"
)

func TestSearchEmbedderEmbedsForLaravelSearch(t *testing.T) {
	embedder := prism.SearchEmbedder(prism.OpenAI, "text-embedding-3-small",
		prism.Embeddings().WithProviderOptions(map[string]any{"dimensions": 2}))
	var _ search.Embedder = embedder
	client := newAppWith(t, nil, func(o *laravel.Options) { o.SearchEmbedder = embedder })
	http := fakeHTTP(client).Respond("api.openai.com/v1/embeddings", httpclienttest.NewSequence(
		httpclienttest.Text(`{"data":[{"index":1,"embedding":[0.5,0.25]},{"index":0,"embedding":[1,2]}],"usage":{"prompt_tokens":4,"total_tokens":4}}`),
		httpclienttest.Text(`{"data":[{"index":0,"embedding":[1,2]}]}`),
	))

	vectors, err := embedder.Embed(client.Context(), []string{"first", "second"})
	noError(t, err)
	equal(t, "count", len(vectors), 2)
	equal(t, "ordered by index", vectors[0][1], float32(2))
	equal(t, "second", vectors[1][0], float32(0.5))
	body := sent(t, http, 0)
	equal(t, "inputs", path(body, "input", 1), any("second"))
	equal(t, "options", body["dimensions"], any(2.0))
	equal(t, "model", body["model"], any("text-embedding-3-small"))

	_, err = embedder.Embed(client.Context(), []string{"a", "b"})
	if err == nil || !strings.Contains(err.Error(), "asked for 2 embeddings, got 1") {
		t.Errorf("got %v", err)
	}

	empty, err := embedder.Embed(client.Context(), nil)
	noError(t, err)
	equal(t, "empty", len(empty), 0)
	http.AssertSentCount(2)

	var bare prism.Embedder
	if _, err := bare.Embed(client.Context(), []string{"x"}); err == nil {
		t.Error("a zero Embedder embedded")
	}
	_, err = prism.SearchEmbedder(prism.OpenAI, "e", nil).Embed(client.Context(), []string{"x"})
	if err == nil {
		t.Error("a request past the sequence succeeded")
	}
}

func TestEmbeddingsBuilders(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(dir+"/a.txt", []byte("from a file"), 0o600); err != nil {
		t.Fatal(err)
	}
	base := prism.Embeddings().Using(prism.OpenAI, "e").FromInput("one")
	more := base.FromInputs("two", "three").FromFile(dir + "/a.txt").WithProviderOptions(map[string]any{"a": 1})

	equal(t, "base", len(base.Request().Inputs), 1)
	equal(t, "more", strings.Join(more.Request().Inputs, "|"), "one|two|three|from a file")
	equal(t, "base options", len(base.Request().ProviderOptions), 0)
	got := more.Request()
	got.Inputs[0] = "changed"
	equal(t, "snapshot", more.Request().Inputs[0], "one")

	broken := base.FromFile(dir + "/missing.txt").FromFile(dir + "/a.txt")
	equal(t, "input skipped", len(broken.Request().Inputs), 2)

	client := newApp(t)
	fakeHTTP(client)
	_, err := broken.AsEmbeddings(client.Context())
	if err == nil || !strings.Contains(err.Error(), "missing.txt") {
		t.Errorf("got %v, want the file error", err)
	}
}
