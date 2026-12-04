package prism

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"time"
)

// Schema describes a value in JSON Schema: a tool's parameter, or the shape
// of structured output. Build one with the constructors, such as
// [ObjectSchema] and [StringSchema], or from a Go type with [SchemaFor].
type Schema struct {
	// Name is the property's name inside an object, and the schema's name
	// for providers that ask for one.
	Name        string
	Description string
	// Type is "string", "number", "integer", "boolean", "array" or
	// "object", or empty for AnyOf and Raw schemas.
	Type string
	// Nullable allows null too.
	Nullable bool
	// Enum lists the allowed values.
	Enum []any
	// Items is the schema of an array's items.
	Items *Schema
	// Properties are an object's properties, in order.
	Properties []*Schema
	// Required names the properties an object must have.
	Required []string
	// AdditionalProperties allows properties beyond Properties. Strict
	// structured output (OpenAI) needs it off.
	AdditionalProperties bool
	// AnyOf lists the schemas a value may match.
	AnyOf []*Schema
	// Format, Pattern, Minimum, Maximum, MinItems and MaxItems are the
	// usual JSON Schema constraints.
	Format             string
	Pattern            string
	Minimum, Maximum   *float64
	MinItems, MaxItems *int
	// Raw is used as is in place of every other field.
	Raw map[string]any
}

// StringSchema returns a string property.
func StringSchema(name, description string) *Schema {
	return &Schema{Name: name, Description: description, Type: "string"}
}

// NumberSchema returns a number property.
func NumberSchema(name, description string) *Schema {
	return &Schema{Name: name, Description: description, Type: "number"}
}

// IntegerSchema returns an integer property.
func IntegerSchema(name, description string) *Schema {
	return &Schema{Name: name, Description: description, Type: "integer"}
}

// BooleanSchema returns a boolean property.
func BooleanSchema(name, description string) *Schema {
	return &Schema{Name: name, Description: description, Type: "boolean"}
}

// ArraySchema returns an array property whose items match items.
func ArraySchema(name, description string, items *Schema) *Schema {
	return &Schema{Name: name, Description: description, Type: "array", Items: items}
}

// EnumSchema returns a property that takes one of options, strings or
// numbers.
func EnumSchema(name, description string, options ...any) *Schema {
	return &Schema{Name: name, Description: description, Enum: options}
}

// ObjectSchema returns an object with properties, of which required are
// required.
func ObjectSchema(name, description string, properties []*Schema, required ...string) *Schema {
	return &Schema{Name: name, Description: description, Type: "object", Properties: properties, Required: required}
}

// AnyOfSchema returns a property that matches any of schemas.
func AnyOfSchema(name, description string, schemas ...*Schema) *Schema {
	return &Schema{Name: name, Description: description, AnyOf: schemas}
}

// RawSchema returns a property described by a JSON Schema you wrote.
func RawSchema(name string, schema map[string]any) *Schema {
	return &Schema{Name: name, Raw: schema}
}

// AsNullable returns a copy of s that allows null.
func (s *Schema) AsNullable() *Schema {
	if s == nil {
		return nil
	}
	c := *s
	c.Nullable = true

	return &c
}

// MarshalJSON encodes the schema as JSON Schema.
func (s *Schema) MarshalJSON() ([]byte, error) { return json.Marshal(s.JSONSchema()) }

// JSONSchema returns the schema as a JSON Schema document.
func (s *Schema) JSONSchema() map[string]any {
	if s == nil {
		return map[string]any{}
	}
	if s.Raw != nil {
		out := make(map[string]any, len(s.Raw))
		for k, v := range s.Raw {
			out[k] = v
		}

		return out
	}

	out := map[string]any{}
	if s.Description != "" {
		out["description"] = s.Description
	}

	switch {
	case len(s.AnyOf) > 0:
		options := make([]any, 0, len(s.AnyOf)+1)
		for _, option := range s.AnyOf {
			options = append(options, option.JSONSchema())
		}
		if s.Nullable {
			options = append(options, map[string]any{"type": "null"})
		}
		out["anyOf"] = options

		return out
	case s.Enum != nil:
		enum := append([]any{}, s.Enum...)
		if s.Nullable {
			enum = append(enum, nil)
		}
		out["enum"] = enum
		out["type"] = s.nullableType(enumType(s.Enum))

		return out
	}

	if s.Type != "" {
		out["type"] = s.nullableType(s.Type)
	}
	switch s.Type {
	case "array":
		if s.Items != nil {
			out["items"] = s.Items.JSONSchema()
		}
		setInt(out, "minItems", s.MinItems)
		setInt(out, "maxItems", s.MaxItems)
	case "object":
		properties := map[string]any{}
		for _, p := range s.Properties {
			if p != nil {
				properties[p.Name] = p.JSONSchema()
			}
		}
		out["properties"] = properties
		if len(s.Required) > 0 {
			out["required"] = append([]string{}, s.Required...)
		}
		out["additionalProperties"] = s.AdditionalProperties
	case "string":
		if s.Format != "" {
			out["format"] = s.Format
		}
		if s.Pattern != "" {
			out["pattern"] = s.Pattern
		}
	case "number", "integer":
		if s.Minimum != nil {
			out["minimum"] = *s.Minimum
		}
		if s.Maximum != nil {
			out["maximum"] = *s.Maximum
		}
	}

	return out
}

// nullableType returns t, with null when the schema is nullable.
func (s *Schema) nullableType(t any) any {
	if !s.Nullable {
		return t
	}
	if list, ok := t.([]string); ok {
		return append(list, "null")
	}

	return []string{t.(string), "null"}
}

// enumType returns the JSON type of an enum's options.
func enumType(options []any) any {
	var strs, nums int
	for _, o := range options {
		switch o.(type) {
		case string:
			strs++
		case int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64, float32, float64, json.Number:
			nums++
		}
	}
	switch {
	case nums == 0:
		return "string"
	case strs == 0:
		return "number"
	default:
		return []string{"string", "number"}
	}
}

func setInt(out map[string]any, key string, v *int) {
	if v != nil {
		out[key] = *v
	}
}

// SchemaFor returns the schema of T, which must be a struct. Each exported
// field is a property named by its json tag, and is required unless the tag
// has omitempty or omitzero. A pointer field is nullable. The description
// tag describes a field, and the enum tag lists its values, separated by
// commas:
//
//	type Review struct {
//		Title  string  `json:"title" description:"The movie's title"`
//		Rating int     `json:"rating" description:"Stars out of 5"`
//		Mood   string  `json:"mood" enum:"happy,sad"`
//		Note   *string `json:"note"`
//	}
func SchemaFor[T any]() (*Schema, error) {
	t := reflect.TypeFor[T]()
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if t.Kind() != reflect.Struct {
		return nil, fmt.Errorf("prism: SchemaFor needs a struct, got %s", t)
	}
	s, err := schemaOf(t, map[reflect.Type]bool{})
	if err != nil {
		return nil, err
	}
	s.Name = snakeCase(t.Name())
	if s.Name == "" {
		s.Name = "output"
	}

	return s, nil
}

var timeType = reflect.TypeFor[time.Time]()

func schemaOf(t reflect.Type, seen map[reflect.Type]bool) (*Schema, error) {
	switch {
	case t == timeType:
		return &Schema{Type: "string", Format: "date-time"}, nil
	case t.Kind() == reflect.Pointer:
		inner, err := schemaOf(t.Elem(), seen)
		if err != nil {
			return nil, err
		}
		inner.Nullable = true

		return inner, nil
	}

	switch t.Kind() {
	case reflect.String:
		return &Schema{Type: "string"}, nil
	case reflect.Bool:
		return &Schema{Type: "boolean"}, nil
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return &Schema{Type: "integer"}, nil
	case reflect.Float32, reflect.Float64:
		return &Schema{Type: "number"}, nil
	case reflect.Slice, reflect.Array:
		if t.Elem().Kind() == reflect.Uint8 {
			return &Schema{Type: "string"}, nil
		}
		items, err := schemaOf(t.Elem(), seen)
		if err != nil {
			return nil, err
		}

		return &Schema{Type: "array", Items: items}, nil
	case reflect.Map:
		if t.Key().Kind() != reflect.String {
			return nil, fmt.Errorf("prism: SchemaFor can't describe %s: map keys must be strings", t)
		}

		return &Schema{Type: "object", AdditionalProperties: true}, nil
	case reflect.Interface:
		return &Schema{Raw: map[string]any{}}, nil
	case reflect.Struct:
		if seen[t] {
			return nil, fmt.Errorf("prism: SchemaFor can't describe the recursive type %s", t)
		}
		seen[t] = true
		defer delete(seen, t)

		obj := &Schema{Type: "object"}
		if err := addFields(obj, t, seen); err != nil {
			return nil, err
		}

		return obj, nil
	}

	return nil, fmt.Errorf("prism: SchemaFor can't describe %s", t)
}

func addFields(obj *Schema, t reflect.Type, seen map[reflect.Type]bool) error {
	for i := range t.NumField() {
		f := t.Field(i)
		tag := f.Tag.Get("json")
		if tag == "-" {
			continue
		}
		name, opts, _ := strings.Cut(tag, ",")
		if f.Anonymous && name == "" {
			embedded := f.Type
			for embedded.Kind() == reflect.Pointer {
				embedded = embedded.Elem()
			}
			if embedded.Kind() == reflect.Struct {
				if err := addFields(obj, embedded, seen); err != nil {
					return err
				}

				continue
			}
		}
		if !f.IsExported() {
			continue
		}
		if name == "" {
			name = f.Name
		}

		prop, err := schemaOf(f.Type, seen)
		if err != nil {
			return err
		}
		prop.Name = name
		prop.Description = f.Tag.Get("description")
		if enum := f.Tag.Get("enum"); enum != "" {
			for _, option := range strings.Split(enum, ",") {
				prop.Enum = append(prop.Enum, enumValue(strings.TrimSpace(option), prop.Type))
			}
		}
		obj.Properties = append(obj.Properties, prop)
		if !strings.Contains(","+opts+",", ",omitempty,") && !strings.Contains(","+opts+",", ",omitzero,") {
			obj.Required = append(obj.Required, name)
		}
	}

	return nil
}

// enumValue returns an enum tag's option as a number for numeric fields.
func enumValue(option, typ string) any {
	if typ == "integer" || typ == "number" {
		var n json.Number = json.Number(option)
		if _, err := n.Float64(); err == nil {
			return n
		}
	}

	return option
}

func snakeCase(s string) string {
	var b strings.Builder
	for i, r := range s {
		if r >= 'A' && r <= 'Z' {
			if i > 0 {
				b.WriteByte('_')
			}
			r += 'a' - 'A'
		}
		b.WriteRune(r)
	}

	return b.String()
}
