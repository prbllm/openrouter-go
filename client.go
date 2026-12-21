package openrouter

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

const defaultBaseURL = "https://openrouter.ai/api/v1"

// Client talks to the OpenRouter API.
type Client struct {
	apiKey        string
	baseURL       string
	referer       string
	title         string
	defaultModels []string
	httpClient    *http.Client
	timeout       time.Duration
}

// New builds a Client. apiKey must be non-empty.
func New(apiKey string, opts ...Option) (*Client, error) {
	if strings.TrimSpace(apiKey) == "" {
		return nil, errors.New("openrouter: apiKey is required")
	}
	c := &Client{
		apiKey:     apiKey,
		baseURL:    defaultBaseURL,
		httpClient: &http.Client{},
	}
	for _, opt := range opts {
		opt(c)
	}
	if c.baseURL == "" {
		c.baseURL = defaultBaseURL
	}
	return c, nil
}

// NewFromEnv builds a Client from OPENROUTER_* environment variables.
// OPENROUTER_API_KEY is required. Optional: OPENROUTER_BASE_URL,
// OPENROUTER_HTTP_REFERER, OPENROUTER_APP_TITLE, OPENROUTER_MODELS.
func NewFromEnv(opts ...Option) (*Client, error) {
	key := os.Getenv("OPENROUTER_API_KEY")
	if key == "" {
		return nil, errors.New("openrouter: OPENROUTER_API_KEY is required")
	}

	var envOpts []Option
	if v := os.Getenv("OPENROUTER_BASE_URL"); v != "" {
		envOpts = append(envOpts, WithBaseURL(v))
	}
	if v := os.Getenv("OPENROUTER_HTTP_REFERER"); v != "" {
		envOpts = append(envOpts, WithReferer(v))
	}
	if v := os.Getenv("OPENROUTER_APP_TITLE"); v != "" {
		envOpts = append(envOpts, WithTitle(v))
	}
	if v := os.Getenv("OPENROUTER_MODELS"); v != "" {
		parts := strings.Split(v, ",")
		models := make([]string, 0, len(parts))
		for _, p := range parts {
			p = strings.TrimSpace(p)
			if p != "" {
				models = append(models, p)
			}
		}
		if len(models) > 0 {
			envOpts = append(envOpts, WithDefaultModels(models...))
		}
	}

	return New(key, append(envOpts, opts...)...)
}

func (c *Client) modelsFor(req ChatRequest) []string {
	if len(req.Models) > 0 {
		return req.Models
	}
	if req.Model != "" {
		return []string{req.Model}
	}
	return c.defaultModels
}

func (c *Client) doJSON(ctx context.Context, method, path string, body any, out any) error {
	if c.timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, c.timeout)
		defer cancel()
	}

	var rdr io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return fmt.Errorf("openrouter: marshal request: %w", err)
		}
		rdr = bytes.NewReader(b)
	}

	httpReq, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, rdr)
	if err != nil {
		return fmt.Errorf("openrouter: build request: %w", err)
	}
	httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)
	httpReq.Header.Set("Content-Type", "application/json")
	if c.referer != "" {
		httpReq.Header.Set("HTTP-Referer", c.referer)
	}
	if c.title != "" {
		httpReq.Header.Set("X-Title", c.title)
	}

	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return fmt.Errorf("openrouter: read response: %w", err)
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return parseAPIError(resp.StatusCode, respBody)
	}
	if out == nil || len(respBody) == 0 {
		return nil
	}
	if err := json.Unmarshal(respBody, out); err != nil {
		return fmt.Errorf("openrouter: decode response: %w", err)
	}
	return nil
}

type apiErrorBody struct {
	Error *struct {
		Code    any    `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

func parseAPIError(status int, body []byte) *APIError {
	ae := &APIError{StatusCode: status, Message: strings.TrimSpace(string(body))}
	var parsed apiErrorBody
	if err := json.Unmarshal(body, &parsed); err == nil && parsed.Error != nil {
		ae.Message = parsed.Error.Message
		ae.Code = fmt.Sprint(parsed.Error.Code)
		if ae.Code == "<nil>" {
			ae.Code = ""
		}
	}
	if ae.Message == "" {
		ae.Message = http.StatusText(status)
	}
	return ae
}
