package openrouter

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
)

// ChatJSON runs a chat completion and unmarshals the first choice's text into T.
// If ResponseFormat is unset, it requests json_object. If a model returns HTTP 400
// for the requested format, ChatJSON retries that model without response_format
// and then the next model. Accidental markdown fences around the JSON are stripped.
// Empty or invalid JSON from a model falls through to the next model.
func ChatJSON[T any](ctx context.Context, c *Client, req ChatRequest) (T, *ChatResponse, error) {
	var zero T

	if req.ResponseFormat == nil {
		req.ResponseFormat = &ResponseFormat{Type: "json_object"}
	}

	models := c.modelsFor(req)
	if len(models) == 0 {
		return zero, nil, errors.New("openrouter: no model specified")
	}

	var lastErr error
	var lastResp *ChatResponse
	for i, model := range models {
		resp, err := chatJSONOnce(ctx, c, req, model)
		if err != nil {
			lastErr = err
			if ctx.Err() != nil {
				return zero, nil, ctx.Err()
			}
			if !isChatJSONFallbackErr(err) || i == len(models)-1 {
				return zero, nil, err
			}
			continue
		}
		lastResp = resp

		raw := strings.TrimSpace(resp.Text())
		if raw == "" {
			lastErr = fmt.Errorf("openrouter: empty response from model %s", model)
			if i == len(models)-1 {
				return zero, resp, lastErr
			}
			continue
		}

		raw = stripJSONFences(raw)
		var out T
		if err := json.Unmarshal([]byte(raw), &out); err != nil {
			lastErr = fmt.Errorf("openrouter: decode JSON from model %s: %w", model, err)
			if i == len(models)-1 {
				return zero, resp, lastErr
			}
			continue
		}
		return out, resp, nil
	}
	return zero, lastResp, lastErr
}

// chatJSONOnce tries the model with req, then retries without response_format
// if the model rejects it with HTTP 400 (typical for unsupported json_schema).
func chatJSONOnce(ctx context.Context, c *Client, req ChatRequest, model string) (*ChatResponse, error) {
	resp, err := c.chatOnce(ctx, req, model)
	if err == nil || req.ResponseFormat == nil || !isBadRequest(err) {
		return resp, err
	}
	if ctx.Err() != nil {
		return nil, err
	}
	retry := req
	retry.ResponseFormat = nil
	return c.chatOnce(ctx, retry, model)
}

func isChatJSONFallbackErr(err error) bool {
	return isRetryableErr(err) || isBadRequest(err)
}

func isBadRequest(err error) bool {
	var ae *APIError
	return errors.As(err, &ae) && ae.StatusCode == http.StatusBadRequest
}

func stripJSONFences(s string) string {
	s = strings.TrimSpace(s)
	if !strings.HasPrefix(s, "```") {
		return s
	}
	s = s[3:]
	if nl := strings.IndexByte(s, '\n'); nl >= 0 {
		s = s[nl+1:]
	} else {
		s = strings.TrimSpace(s)
		if len(s) >= 4 && strings.EqualFold(s[:4], "json") {
			s = s[4:]
		}
	}
	if end := strings.LastIndex(s, "```"); end >= 0 {
		s = s[:end]
	}
	return strings.TrimSpace(s)
}
