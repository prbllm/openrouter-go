package openrouter

import (
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
)

// APIError is returned for non-2xx OpenRouter responses.
type APIError struct {
	StatusCode int
	Code       string
	Message    string
	Model      string
}

func (e *APIError) Error() string {
	if e.Code != "" {
		return fmt.Sprintf("openrouter: HTTP %d (%s): %s", e.StatusCode, e.Code, e.Message)
	}
	return fmt.Sprintf("openrouter: HTTP %d: %s", e.StatusCode, e.Message)
}

// Retryable reports whether the failure is worth trying the next model for.
func (e *APIError) Retryable() bool {
	return isRetryableStatus(e.StatusCode)
}

func isRetryableStatus(code int) bool {
	switch code {
	case http.StatusRequestTimeout, http.StatusTooManyRequests:
		return true
	default:
		return code >= 500 && code <= 599
	}
}

// isRetryableErr reports whether err should trigger a model fallback.
// Caller's context cancellation/deadline is not retryable.
func isRetryableErr(err error) bool {
	if err == nil {
		return false
	}
	var ae *APIError
	if errors.As(err, &ae) {
		return ae.Retryable()
	}
	if errors.Is(err, os.ErrDeadlineExceeded) || os.IsTimeout(err) {
		return true
	}
	var ne net.Error
	if errors.As(err, &ne) && ne.Timeout() {
		return true
	}
	// Bare transport failures without a typed timeout.
	var op *net.OpError
	return errors.As(err, &op)
}
