# openrouter-go

A small Go client for the [OpenRouter](https://openrouter.ai) chat completions API. Stdlib only; no third-party dependencies.

```bash
go get github.com/prbllm/openrouter-go
```

Environment variables: `OPENROUTER_API_KEY` (required), `OPENROUTER_BASE_URL`, `OPENROUTER_HTTP_REFERER`, `OPENROUTER_APP_TITLE`, `OPENROUTER_MODELS` (comma-separated fallbacks).

```go
client, err := openrouter.NewFromEnv()
if err != nil {
    log.Fatal(err)
}
resp, err := client.Chat(ctx, openrouter.ChatRequest{
    Model: "openai/gpt-4o-mini",
    Messages: []openrouter.Message{
        openrouter.TextMessage("user", "Say hello in one word."),
    },
})
fmt.Println(resp.Text())
```

Vision + structured JSON:

```go
type Out struct {
    Caption string `json:"caption"`
}
out, resp, err := openrouter.ChatJSON[Out](ctx, client, openrouter.ChatRequest{
    Models: []string{"openai/gpt-4o-mini", "google/gemini-flash-1.5"},
    Messages: []openrouter.Message{{
        Role: "user",
        ContentParts: []openrouter.ContentPart{
            openrouter.TextPart("Describe this image."),
            openrouter.ImageDataPart("image/png", pngBytes),
        },
    }},
})
```

MIT License.
