package openrouter

import (
	"net/http"
	"strings"
	"time"
)

// Option configures a Client.
type Option func(*Client)

func WithHTTPClient(hc *http.Client) Option {
	return func(c *Client) {
		if hc != nil {
			c.httpClient = hc
		}
	}
}

func WithBaseURL(baseURL string) Option {
	return func(c *Client) {
		c.baseURL = strings.TrimRight(baseURL, "/")
	}
}

func WithReferer(referer string) Option {
	return func(c *Client) {
		c.referer = referer
	}
}

func WithTitle(title string) Option {
	return func(c *Client) {
		c.title = title
	}
}

func WithDefaultModels(models ...string) Option {
	return func(c *Client) {
		c.defaultModels = append([]string(nil), models...)
	}
}

func WithTimeout(d time.Duration) Option {
	return func(c *Client) {
		c.timeout = d
	}
}
