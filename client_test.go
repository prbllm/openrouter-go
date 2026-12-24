package openrouter

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestNewRequiresAPIKey(t *testing.T) {
	_, err := New("")
	if err == nil {
		t.Fatal("expected error for empty apiKey")
	}
	_, err = New("   ")
	if err == nil {
		t.Fatal("expected error for whitespace apiKey")
	}
}

func TestNewFromEnv(t *testing.T) {
	t.Setenv("OPENROUTER_API_KEY", "sk-test")
	t.Setenv("OPENROUTER_BASE_URL", "https://example.test/v1/")
	t.Setenv("OPENROUTER_HTTP_REFERER", "https://app.example")
	t.Setenv("OPENROUTER_APP_TITLE", "Demo")
	t.Setenv("OPENROUTER_MODELS", " model-a , model-b, ")

	c, err := NewFromEnv()
	if err != nil {
		t.Fatal(err)
	}
	if c.apiKey != "sk-test" {
		t.Fatalf("apiKey = %q", c.apiKey)
	}
	if c.baseURL != "https://example.test/v1" {
		t.Fatalf("baseURL = %q", c.baseURL)
	}
	if c.referer != "https://app.example" {
		t.Fatalf("referer = %q", c.referer)
	}
	if c.title != "Demo" {
		t.Fatalf("title = %q", c.title)
	}
	if len(c.defaultModels) != 2 || c.defaultModels[0] != "model-a" || c.defaultModels[1] != "model-b" {
		t.Fatalf("defaultModels = %#v", c.defaultModels)
	}

	t.Setenv("OPENROUTER_API_KEY", "")
	if _, err := NewFromEnv(); err == nil {
		t.Fatal("expected error when OPENROUTER_API_KEY is missing")
	}
}

func TestNewFromEnvOptsOverride(t *testing.T) {
	t.Setenv("OPENROUTER_API_KEY", "sk-env")
	t.Setenv("OPENROUTER_BASE_URL", "https://env.example/v1")
	t.Setenv("OPENROUTER_HTTP_REFERER", "https://env-ref")
	t.Setenv("OPENROUTER_APP_TITLE", "EnvTitle")
	t.Setenv("OPENROUTER_MODELS", "env-model")

	c, err := NewFromEnv(
		WithBaseURL("https://opt.example/v1"),
		WithReferer("https://opt-ref"),
		WithTitle("OptTitle"),
		WithDefaultModels("opt-model"),
	)
	if err != nil {
		t.Fatal(err)
	}
	if c.baseURL != "https://opt.example/v1" || c.referer != "https://opt-ref" || c.title != "OptTitle" {
		t.Fatalf("options did not override env: %+v", c)
	}
	if len(c.defaultModels) != 1 || c.defaultModels[0] != "opt-model" {
		t.Fatalf("defaultModels = %#v", c.defaultModels)
	}
}

func TestChatHeadersAndText(t *testing.T) {
	var gotAuth, gotReferer, gotTitle, gotCT string
	var gotBody map[string]any

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("path = %s", r.URL.Path)
		}
		gotAuth = r.Header.Get("Authorization")
		gotReferer = r.Header.Get("HTTP-Referer")
		gotTitle = r.Header.Get("X-Title")
		gotCT = r.Header.Get("Content-Type")
		_ = json.NewDecoder(r.Body).Decode(&gotBody)

		_ = json.NewEncoder(w).Encode(ChatResponse{
			ID:    "chatcmpl-1",
			Model: "openai/gpt-4o-mini",
			Choices: []Choice{{
				Index: 0,
				Message: Message{
					Role:    "assistant",
					Content: "hello",
				},
				FinishReason: "stop",
			}},
		})
	}))
	defer srv.Close()

	c, err := New("sk-test",
		WithBaseURL(srv.URL),
		WithReferer("https://my.app"),
		WithTitle("MyApp"),
	)
	if err != nil {
		t.Fatal(err)
	}

	temp := 0.2
	maxTok := 64
	resp, err := c.Chat(context.Background(), ChatRequest{
		Model: "openai/gpt-4o-mini",
		Messages: []Message{
			TextMessage("user", "hi"),
		},
		Temperature: &temp,
		MaxTokens:   &maxTok,
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "hello" {
		t.Fatalf("Text() = %q", resp.Text())
	}
	if gotAuth != "Bearer sk-test" || gotReferer != "https://my.app" || gotTitle != "MyApp" || gotCT != "application/json" {
		t.Fatalf("headers: auth=%q ref=%q title=%q ct=%q", gotAuth, gotReferer, gotTitle, gotCT)
	}
	if gotBody["model"] != "openai/gpt-4o-mini" {
		t.Fatalf("body model = %#v", gotBody["model"])
	}
	if gotBody["temperature"] != 0.2 {
		t.Fatalf("temperature = %#v", gotBody["temperature"])
	}
	if gotBody["max_tokens"] != float64(64) {
		t.Fatalf("max_tokens = %#v", gotBody["max_tokens"])
	}
}

func TestImageDataPartEncoding(t *testing.T) {
	png := []byte{0x89, 0x50, 0x4e, 0x47}
	part := ImageDataPart("image/png", png)
	wantURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString(png)
	if part.Type != "image_url" || part.ImageURL == nil || part.ImageURL.URL != wantURL {
		t.Fatalf("part = %#v, want url %q", part, wantURL)
	}

	var gotBody struct {
		Messages []struct {
			Content []ContentPart `json:"content"`
		} `json:"messages"`
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		_ = json.NewEncoder(w).Encode(ChatResponse{
			Choices: []Choice{{Message: Message{Role: "assistant", Content: "ok"}}},
		})
	}))
	defer srv.Close()

	c, err := New("sk-test", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	_, err = c.Chat(context.Background(), ChatRequest{
		Model: "vision-model",
		Messages: []Message{{
			Role: "user",
			ContentParts: []ContentPart{
				TextPart("what is this?"),
				ImageDataPart("image/png", png),
			},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(gotBody.Messages) != 1 || len(gotBody.Messages[0].Content) != 2 {
		t.Fatalf("messages = %#v", gotBody.Messages)
	}
	img := gotBody.Messages[0].Content[1]
	if img.Type != "image_url" || img.ImageURL == nil || img.ImageURL.URL != wantURL {
		t.Fatalf("image part = %#v", img)
	}
}

func TestFallbackRetryableStatuses(t *testing.T) {
	tests := []struct {
		name   string
		status int
	}{
		{"429", http.StatusTooManyRequests},
		{"502", http.StatusBadGateway},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var calls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				n := calls.Add(1)
				var body struct {
					Model string `json:"model"`
				}
				_ = json.NewDecoder(r.Body).Decode(&body)
				if n == 1 {
					if body.Model != "model-a" {
						t.Errorf("first model = %q", body.Model)
					}
					w.WriteHeader(tt.status)
					_, _ = io.WriteString(w, `{"error":{"message":"busy","code":"rate_limit"}}`)
					return
				}
				if body.Model != "model-b" {
					t.Errorf("second model = %q", body.Model)
				}
				_ = json.NewEncoder(w).Encode(ChatResponse{
					Choices: []Choice{{Message: Message{Content: "fallback-ok"}}},
				})
			}))
			defer srv.Close()

			c, err := New("sk-test", WithBaseURL(srv.URL))
			if err != nil {
				t.Fatal(err)
			}
			resp, err := c.Chat(context.Background(), ChatRequest{
				Models:   []string{"model-a", "model-b"},
				Messages: []Message{TextMessage("user", "hi")},
			})
			if err != nil {
				t.Fatal(err)
			}
			if resp.Text() != "fallback-ok" {
				t.Fatalf("Text() = %q", resp.Text())
			}
			if calls.Load() != 2 {
				t.Fatalf("calls = %d", calls.Load())
			}
		})
	}
}

func TestStopOnUnauthorized(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = io.WriteString(w, `{"error":{"message":"invalid key","code":401}}`)
	}))
	defer srv.Close()

	c, err := New("sk-bad", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	_, err = c.Chat(context.Background(), ChatRequest{
		Models:   []string{"model-a", "model-b"},
		Messages: []Message{TextMessage("user", "hi")},
	})
	if err == nil {
		t.Fatal("expected error")
	}
	var ae *APIError
	if !errors.As(err, &ae) {
		t.Fatalf("want *APIError, got %T: %v", err, err)
	}
	if ae.StatusCode != 401 || ae.Retryable() || ae.Model != "model-a" {
		t.Fatalf("APIError = %#v retryable=%v", ae, ae.Retryable())
	}
	if calls.Load() != 1 {
		t.Fatalf("calls = %d, want 1 (no fallback)", calls.Load())
	}
}

func TestReasoningOmittedWhenNil(t *testing.T) {
	raw, _ := json.Marshal(ChatRequest{
		Model:    "m1",
		Messages: []Message{TextMessage("user", "hi")},
	})
	if bytes.Contains(raw, []byte(`"reasoning"`)) {
		t.Fatalf("nil Reasoning must be omitted: %s", raw)
	}

	var got []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got, _ = io.ReadAll(r.Body)
		_ = json.NewEncoder(w).Encode(ChatResponse{
			Choices: []Choice{{Message: Message{Content: "ok"}}},
		})
	}))
	defer srv.Close()

	c, err := New("sk-test", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	_, err = c.Chat(context.Background(), ChatRequest{
		Model:    "m1",
		Messages: []Message{TextMessage("user", "hi")},
	})
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(got, []byte(`"reasoning"`)) {
		t.Fatalf("request body must omit reasoning when nil: %s", got)
	}
}

func TestDisableReasoningSerialized(t *testing.T) {
	raw, err := json.Marshal(ChatRequest{
		Model:     "m1",
		Messages:  []Message{TextMessage("user", "hi")},
		Reasoning: DisableReasoning(),
	})
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(raw, []byte(`"reasoning":{"enabled":false}`)) {
		t.Fatalf("DisableReasoning marshal = %s", raw)
	}

	var got []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got, _ = io.ReadAll(r.Body)
		_ = json.NewEncoder(w).Encode(ChatResponse{
			Choices: []Choice{{Message: Message{Content: "ok"}}},
		})
	}))
	defer srv.Close()

	c, err := New("sk-test", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	_, err = c.Chat(context.Background(), ChatRequest{
		Model:     "m1",
		Messages:  []Message{TextMessage("user", "hi")},
		Reasoning: DisableReasoning(),
	})
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(got, []byte(`"reasoning":{"enabled":false}`)) {
		t.Fatalf("request body = %s, want reasoning.enabled=false", got)
	}
}

func TestChatJSONPlainAndFenced(t *testing.T) {
	type out struct {
		Name string `json:"name"`
	}

	tests := []struct {
		name string
		raw  string
		want string
	}{
		{"plain", `{"name":"plain"}`, "plain"},
		{"fenced", "```json\n{\"name\":\"fenced\"}\n```", "fenced"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var gotRF map[string]any
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body map[string]any
				_ = json.NewDecoder(r.Body).Decode(&body)
				gotRF, _ = body["response_format"].(map[string]any)
				_ = json.NewEncoder(w).Encode(ChatResponse{
					Choices: []Choice{{Message: Message{Content: tt.raw}}},
				})
			}))
			defer srv.Close()

			c, err := New("sk-test", WithBaseURL(srv.URL))
			if err != nil {
				t.Fatal(err)
			}
			got, resp, err := ChatJSON[out](context.Background(), c, ChatRequest{
				Model:    "m1",
				Messages: []Message{TextMessage("user", "json please")},
			})
			if err != nil {
				t.Fatal(err)
			}
			if got.Name != tt.want {
				t.Fatalf("got = %#v", got)
			}
			if resp == nil {
				t.Fatal("nil response")
			}
			if gotRF["type"] != "json_object" {
				t.Fatalf("response_format = %#v", gotRF)
			}
		})
	}
}

func TestChatJSONRetriesWithoutSchemaOn400(t *testing.T) {
	type out struct {
		Name string `json:"name"`
	}
	var calls atomic.Int32
	var sawSchema, sawNoFormat atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		rf, _ := body["response_format"].(map[string]any)
		if rf != nil && rf["type"] == "json_schema" {
			sawSchema.Store(true)
			w.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(w, `{"error":{"message":"response_format json_schema is not supported","code":400}}`)
			return
		}
		if rf == nil {
			sawNoFormat.Store(true)
		}
		_ = json.NewEncoder(w).Encode(ChatResponse{
			Choices: []Choice{{Message: Message{Content: "```json\n{\"name\":\"fenced\"}\n```"}}},
		})
	}))
	defer srv.Close()

	c, err := New("sk-test", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	got, resp, err := ChatJSON[out](context.Background(), c, ChatRequest{
		Model:    "plain-model",
		Messages: []Message{TextMessage("user", "json")},
		ResponseFormat: &ResponseFormat{
			Type: "json_schema",
			JSONSchema: &JSONSchema{
				Name:   "out",
				Schema: json.RawMessage(`{"type":"object"}`),
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if got.Name != "fenced" || resp == nil {
		t.Fatalf("got=%#v resp=%v", got, resp)
	}
	if !sawSchema.Load() || !sawNoFormat.Load() {
		t.Fatalf("schema=%v noFormat=%v calls=%d", sawSchema.Load(), sawNoFormat.Load(), calls.Load())
	}
	if calls.Load() != 2 {
		t.Fatalf("calls = %d, want 2 (schema then retry without format)", calls.Load())
	}
}

func TestChatJSONFallbackOnJSONSchema400(t *testing.T) {
	type out struct {
		OK bool `json:"ok"`
	}
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := calls.Add(1)
		var body struct {
			Model          string         `json:"model"`
			ResponseFormat map[string]any `json:"response_format"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		if body.Model == "schema-model" {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(w, `{"error":{"message":"json_schema unsupported","code":400}}`)
			return
		}
		if body.Model != "json-model" {
			t.Errorf("call %d model = %q", n, body.Model)
		}
		_ = json.NewEncoder(w).Encode(ChatResponse{
			Model:   body.Model,
			Choices: []Choice{{Message: Message{Content: "```json\n{\"ok\":true}\n```"}}},
		})
	}))
	defer srv.Close()

	c, err := New("sk-test", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	got, resp, err := ChatJSON[out](context.Background(), c, ChatRequest{
		Models:   []string{"schema-model", "json-model"},
		Messages: []Message{TextMessage("user", "json")},
		ResponseFormat: &ResponseFormat{
			Type: "json_schema",
			JSONSchema: &JSONSchema{
				Name:   "out",
				Schema: json.RawMessage(`{"type":"object"}`),
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !got.OK || resp.Model != "json-model" {
		t.Fatalf("got=%#v resp.Model=%q", got, resp.Model)
	}
	// schema-model: json_schema, then retry without format; then json-model.
	if calls.Load() != 3 {
		t.Fatalf("calls = %d, want 3", calls.Load())
	}
}

func TestChatJSONFallbackOnMalformed(t *testing.T) {
	type out struct {
		OK bool `json:"ok"`
	}
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := calls.Add(1)
		var body struct {
			Model string `json:"model"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		content := "not-json"
		if n == 2 {
			content = `{"ok":true}`
		}
		_ = json.NewEncoder(w).Encode(ChatResponse{
			Model:   body.Model,
			Choices: []Choice{{Message: Message{Content: content}}},
		})
	}))
	defer srv.Close()

	c, err := New("sk-test", WithBaseURL(srv.URL), WithDefaultModels("bad-model", "good-model"))
	if err != nil {
		t.Fatal(err)
	}
	got, resp, err := ChatJSON[out](context.Background(), c, ChatRequest{
		Messages: []Message{TextMessage("user", "json")},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !got.OK || resp.Model != "good-model" {
		t.Fatalf("got=%#v resp.Model=%q", got, resp.Model)
	}
	if calls.Load() != 2 {
		t.Fatalf("calls = %d", calls.Load())
	}
}

func TestContextCancellation(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
			return
		case <-time.After(2 * time.Second):
			_ = json.NewEncoder(w).Encode(ChatResponse{
				Choices: []Choice{{Message: Message{Content: "late"}}},
			})
		}
	}))
	defer srv.Close()

	c, err := New("sk-test", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err = c.Chat(ctx, ChatRequest{
		Model:    "m1",
		Messages: []Message{TextMessage("user", "hi")},
	})
	if err == nil {
		t.Fatal("expected error")
	}
	if !errors.Is(err, context.Canceled) && !strings.Contains(err.Error(), "context canceled") {
		t.Fatalf("want context canceled, got %v", err)
	}
}

func TestAPIErrorRetryable(t *testing.T) {
	cases := []struct {
		code int
		want bool
	}{
		{400, false},
		{401, false},
		{402, false},
		{403, false},
		{408, true},
		{429, true},
		{500, true},
		{502, true},
		{503, true},
	}
	for _, tt := range cases {
		ae := &APIError{StatusCode: tt.code, Message: "x"}
		if ae.Retryable() != tt.want {
			t.Errorf("status %d: Retryable() = %v, want %v", tt.code, ae.Retryable(), tt.want)
		}
	}
}

func TestStripJSONFences(t *testing.T) {
	tests := []struct {
		in, want string
	}{
		{`{"a":1}`, `{"a":1}`},
		{"```json\n{\"a\":1}\n```", `{"a":1}`},
		{"```\n{\"a\":1}\n```", `{"a":1}`},
		{"  ```JSON\n{\"a\":1}\n```  ", `{"a":1}`},
	}
	for _, tt := range tests {
		if got := stripJSONFences(tt.in); got != tt.want {
			t.Errorf("stripJSONFences(%q) = %q, want %q", tt.in, got, tt.want)
		}
	}
}

func TestDefaultModelsWhenModelEmpty(t *testing.T) {
	var gotModel string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model string `json:"model"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		gotModel = body.Model
		_ = json.NewEncoder(w).Encode(ChatResponse{
			Choices: []Choice{{Message: Message{Content: "ok"}}},
		})
	}))
	defer srv.Close()

	c, err := New("sk-test", WithBaseURL(srv.URL), WithDefaultModels("default-model"))
	if err != nil {
		t.Fatal(err)
	}
	_, err = c.Chat(context.Background(), ChatRequest{
		Messages: []Message{TextMessage("user", "hi")},
	})
	if err != nil {
		t.Fatal(err)
	}
	if gotModel != "default-model" {
		t.Fatalf("model = %q", gotModel)
	}
}
