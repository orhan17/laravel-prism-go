package prism_test

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	prism "github.com/orhan17/laravel-prism-go"
)

func schemaJSON(t *testing.T, s *prism.Schema) string {
	t.Helper()
	data, err := json.Marshal(s)
	noError(t, err)

	return string(data)
}

func TestSchemasEncodeAsJSONSchema(t *testing.T) {
	minimum, maxItems := 1.0, 3
	tags := prism.ArraySchema("tags", "", prism.StringSchema("", ""))
	tags.MaxItems = &maxItems
	score := prism.NumberSchema("score", "")
	score.Minimum = &minimum
	email := prism.StringSchema("email", "")
	email.Format = "email"
	email.Pattern = ".+@.+"
	review := prism.ObjectSchema("review", "A review", []*prism.Schema{
		prism.StringSchema("title", "The title"),
		prism.IntegerSchema("stars", "").AsNullable(),
		prism.EnumSchema("mood", "", "happy", "sad").AsNullable(),
		prism.EnumSchema("level", "", 1, "two"),
		prism.EnumSchema("size", "", 1, 2.5),
		prism.BooleanSchema("ok", ""),
		prism.AnyOfSchema("id", "", prism.StringSchema("", ""), prism.IntegerSchema("", "")).AsNullable(),
		tags, score, email,
		prism.RawSchema("extra", map[string]any{"type": "string", "const": "x"}),
		nil,
	}, "title", "stars")

	got := schemaJSON(t, review)
	for _, want := range []string{
		`"type":"object"`, `"description":"A review"`, `"additionalProperties":false`, `"required":["title","stars"]`,
		`"title":{"description":"The title","type":"string"}`,
		`"stars":{"type":["integer","null"]}`,
		`"mood":{"enum":["happy","sad",null],"type":["string","null"]}`,
		`"level":{"enum":[1,"two"],"type":["string","number"]}`,
		`"size":{"enum":[1,2.5],"type":"number"}`,
		`"id":{"anyOf":[{"type":"string"},{"type":"integer"},{"type":"null"}]}`,
		`"tags":{"items":{"type":"string"},"maxItems":3,"type":"array"}`,
		`"score":{"minimum":1,"type":"number"}`,
		`"email":{"format":"email","pattern":".+@.+","type":"string"}`,
		`"extra":{"const":"x","type":"string"}`,
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %s in\n%s", want, got)
		}
	}

	var none *prism.Schema
	equal(t, "nil", len(none.JSONSchema()), 0)
	equal(t, "nil nullable", none.AsNullable() == nil, true)
	original := prism.StringSchema("a", "")
	_ = original.AsNullable()
	equal(t, "AsNullable copies", original.Nullable, false)
}

type Address struct {
	City string `json:"city"`
}

type Base struct {
	ID int `json:"id"`
}

type MovieReview struct {
	Base
	Title    string            `json:"title" description:"The movie's title"`
	Rating   int               `json:"rating" enum:"1, 2, 3"`
	Mood     string            `json:"mood,omitempty" enum:"happy,sad"`
	Note     *string           `json:"note"`
	Tags     []string          `json:"tags,omitzero"`
	Seen     time.Time         `json:"seen"`
	Raw      []byte            `json:"raw"`
	Meta     map[string]string `json:"meta"`
	Any      any               `json:"any"`
	Address  *Address          `json:"address"`
	Score    float64           `json:"score"`
	Skipped  string            `json:"-"`
	NoTag    bool
	internal string
}

// The unexported field stays out of the schema.
var _ = MovieReview{}.internal

type node struct {
	Next *node `json:"next"`
}

func TestSchemaForReadsAStruct(t *testing.T) {
	s, err := prism.SchemaFor[*MovieReview]()
	noError(t, err)
	equal(t, "name", s.Name, "movie_review")
	got := schemaJSON(t, s)
	for _, want := range []string{
		`"id":{"type":"integer"}`,
		`"title":{"description":"The movie's title","type":"string"}`,
		`"rating":{"enum":[1,2,3],"type":"number"}`,
		`"mood":{"enum":["happy","sad"],"type":"string"}`,
		`"note":{"type":["string","null"]}`,
		`"tags":{"items":{"type":"string"},"type":"array"}`,
		`"seen":{"format":"date-time","type":"string"}`,
		`"raw":{"type":"string"}`,
		`"meta":{"additionalProperties":true,"properties":{},"type":"object"}`,
		`"any":{}`,
		`"address":{"additionalProperties":false,"properties":{"city":{"type":"string"}},"required":["city"],"type":["object","null"]}`,
		`"score":{"type":"number"}`,
		`"NoTag":{"type":"boolean"}`,
		`"required":["id","title","rating","note","seen","raw","meta","any","address","score","NoTag"]`,
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %s in\n%s", want, got)
		}
	}
	for _, unwanted := range []string{"Skipped", "internal", `"-"`} {
		if strings.Contains(got, unwanted) {
			t.Errorf("%s leaked into %s", unwanted, got)
		}
	}

	if _, err := prism.SchemaFor[node](); err == nil || !strings.Contains(err.Error(), "recursive") {
		t.Errorf("recursive: got %v", err)
	}
	if _, err := prism.SchemaFor[string](); err == nil {
		t.Error("a string made a schema")
	}
	if _, err := prism.SchemaFor[struct {
		M map[int]string `json:"m"`
	}](); err == nil {
		t.Error("a map with int keys made a schema")
	}
	if _, err := prism.SchemaFor[struct {
		C chan int `json:"c"`
	}](); err == nil {
		t.Error("a channel made a schema")
	}
	anon, err := prism.SchemaFor[struct {
		A string `json:"a"`
	}]()
	noError(t, err)
	equal(t, "anonymous name", anon.Name, "output")
}
