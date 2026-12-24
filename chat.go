package openrouter

import (
	"context"
	"errors"
)

// Chat sends a chat completions request, trying models in order on retryable failures.
func (c *Client) Chat(ctx context.Context, req ChatRequest) (*ChatResponse, error) {
	models := c.modelsFor(req)
	if len(models) == 0 {
		return nil, errors.New("openrouter: no model specified")
	}

	var lastErr error
	for i, model := range models {
		resp, err := c.chatOnce(ctx, req, model)
		if err == nil {
			return resp, nil
		}
		lastErr = err

		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if !isRetryableErr(err) || i == len(models)-1 {
			return nil, err
		}
	}
	return nil, lastErr
}

func (c *Client) chatOnce(ctx context.Context, req ChatRequest, model string) (*ChatResponse, error) {
	payload := struct {
		Model          string           `json:"model"`
		Messages       []Message        `json:"messages"`
		Temperature    *float64         `json:"temperature,omitempty"`
		MaxTokens      *int             `json:"max_tokens,omitempty"`
		ResponseFormat *ResponseFormat  `json:"response_format,omitempty"`
		Reasoning      *ReasoningConfig `json:"reasoning,omitempty"`
	}{
		Model:          model,
		Messages:       req.Messages,
		Temperature:    req.Temperature,
		MaxTokens:      req.MaxTokens,
		ResponseFormat: req.ResponseFormat,
		Reasoning:      req.Reasoning,
	}

	var out ChatResponse
	if err := c.doJSON(ctx, "POST", "/chat/completions", payload, &out); err != nil {
		var ae *APIError
		if errors.As(err, &ae) {
			ae.Model = model
		}
		return nil, err
	}
	if out.Model == "" {
		out.Model = model
	}
	return &out, nil
}
