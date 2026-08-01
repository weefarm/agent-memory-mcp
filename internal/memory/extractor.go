package memory

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"

	"go.uber.org/zap"
)

// TripleExtractor turns a stored memory into a small set of knowledge-graph
// triples. Implementations must be safe for concurrent use across goroutines
// because the Store fires extraction in fan-out goroutines, one per write.
//
// Implementations must NOT panic and must respect ctx cancellation: a slow
// LLM call must abort cleanly when the caller's context expires.
type TripleExtractor interface {
	Extract(ctx context.Context, mem *Memory) ([]*Triple, error)
}

// SetTripleExtractor wires the optional LLM-backed extractor used by Store
// and Update to populate memory_triples asynchronously. Pass nil to disable
// extraction. Safe to call at any time, including from goroutines other than
// the constructor.
func (ms *Store) SetTripleExtractor(e TripleExtractor) {
	ms.tripleExtractorMu.Lock()
	defer ms.tripleExtractorMu.Unlock()
	ms.tripleExtractor = e
}

// activeTripleExtractor returns the currently-installed extractor under a
// read lock. The pointer is stable for the duration of the call site since
// callers immediately use it; we don't hold the lock through Extract because
// extraction is an external HTTP call that can take seconds.
func (ms *Store) activeTripleExtractor() TripleExtractor {
	ms.tripleExtractorMu.RLock()
	defer ms.tripleExtractorMu.RUnlock()
	return ms.tripleExtractor
}

// fanoutTripleExtraction launches the extractor in a goroutine when one is
// configured. It is fire-and-forget by design: a successful Store/Update
// must NEVER fail because the LLM was slow or unreachable. Errors are logged
// and swallowed. Memory IDs are looked up at extract time (the caller passes
// a copy) so concurrent Update on the same memory is fine.
func (ms *Store) fanoutTripleExtraction(mem *Memory) {
	extractor := ms.activeTripleExtractor()
	if extractor == nil || mem == nil || strings.TrimSpace(mem.Content) == "" {
		return
	}

	memCopy := copyMemory(mem)
	ms.extractionWG.Add(1)
	go func() {
		defer ms.extractionWG.Done()
		defer func() {
			if r := recover(); r != nil {
				ms.logger.Error("triple extraction panic recovered",
					zap.String("memory_id", memCopy.ID),
					zap.Any("panic", r),
				)
			}
		}()
		// Bound the per-memory extraction so a hung provider cannot leak
		// goroutines indefinitely. The http.Client enforces its own per-request
		// timeout; this outer deadline is a backstop that covers retries plus
		// a slow cold-loaded local model.
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
		defer cancel()

		triples, err := extractor.Extract(ctx, memCopy)
		if err != nil {
			ms.logger.Warn("triple extraction failed",
				zap.String("memory_id", memCopy.ID), zap.Error(err))
			return
		}
		if len(triples) == 0 {
			return
		}
		// Replace-all on update: drop any prior triples for this memory
		// before inserting the fresh batch. Slice 1 confirmed cascade
		// works on Delete; here we take the same approach explicitly so
		// repeat extractions don't pile up duplicates.
		if _, err := ms.DeleteTriplesForMemory(ctx, memCopy.ID); err != nil {
			ms.logger.Warn("triple replace failed at delete step",
				zap.String("memory_id", memCopy.ID), zap.Error(err))
			return
		}
		if err := ms.AddTriples(ctx, triples); err != nil {
			ms.logger.Warn("triple persist failed",
				zap.String("memory_id", memCopy.ID), zap.Error(err))
			return
		}
		ms.logger.Debug("triples extracted",
			zap.String("memory_id", memCopy.ID), zap.Int("count", len(triples)))
	}()
}

// OpenAIExtractorConfig is the runtime configuration for an
// OpenAI-compatible chat-completions extractor (DeepSeek, Together, Groq,
// any /v1/chat/completions endpoint).
type OpenAIExtractorConfig struct {
	BaseURL    string        // e.g. https://api.deepseek.com/v1
	APIKey     string        // bearer token
	Model      string        // e.g. deepseek-chat / qwen2.5-72b-instruct
	Timeout    time.Duration // per-request timeout, default 120s
	MaxRetries int           // number of retries after the first attempt; 0 means no retries
	MaxTokens  int           // max completion tokens; 0 means use the package default
}

// NewOpenAIExtractor builds a TripleExtractor that calls an
// OpenAI-compatible /chat/completions endpoint. Returns an error when
// required fields are missing — the caller should treat a nil-extractor
// case as "extraction disabled" and proceed without it.
func NewOpenAIExtractor(cfg OpenAIExtractorConfig, logger *zap.Logger) (TripleExtractor, error) {
	cfg.BaseURL = strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/")
	cfg.APIKey = strings.TrimSpace(cfg.APIKey)
	cfg.Model = strings.TrimSpace(cfg.Model)
	if cfg.BaseURL == "" {
		return nil, fmt.Errorf("triple extractor: base_url required")
	}
	if cfg.APIKey == "" {
		return nil, fmt.Errorf("triple extractor: api_key required")
	}
	if cfg.Model == "" {
		return nil, fmt.Errorf("triple extractor: model required")
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 120 * time.Second
	}
	if cfg.MaxTokens <= 0 {
		cfg.MaxTokens = 1024
	}
	if cfg.MaxRetries < 0 {
		cfg.MaxRetries = 0
	}
	if logger == nil {
		logger = zap.NewNop()
	}
	return &openaiTripleExtractor{
		cfg:    cfg,
		client: &http.Client{Timeout: cfg.Timeout},
		logger: logger,
	}, nil
}

type openaiTripleExtractor struct {
	cfg    OpenAIExtractorConfig
	client *http.Client
	logger *zap.Logger
}

// extractorPrompt is the system prompt sent to the LLM. Kept minimal because
// chat-completion providers charge per token: every word beyond the contract
// shows up in monthly invoices over thousands of memories. We ask for a
// JSON array directly so json_object response_format is enough to enforce
// the shape.
const extractorPrompt = `You extract knowledge graph triples from technical engineering memories (decisions, runbooks, postmortems, code-change rationale).

Output rules:
- Return ONLY a JSON object {"triples": [{"subj": "...", "rel": "...", "obj": "..."}, ...]}.
- Emit 3-7 triples per memory. Skip noisy or trivial ones.
- subj/obj should be specific identifiers (service names, modules, files, commit shas, decision slugs). Prefer snake_case.
- rel is a short verb phrase (e.g. depends_on, blocks, supersedes, mitigates, owns, affects).
- Never invent facts not stated in the memory.`

type chatRequest struct {
	Model          string            `json:"model"`
	Messages       []chatMessage     `json:"messages"`
	ResponseFormat *responseFormat   `json:"response_format,omitempty"`
	Temperature    float64           `json:"temperature"`
	MaxTokens      int               `json:"max_tokens,omitempty"`
	Metadata       map[string]string `json:"metadata,omitempty"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type responseFormat struct {
	Type string `json:"type"`
}

type chatResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

// flexibleField accepts a JSON string, number, bool, null, array, or object
// and normalizes it into a single string. This defends against LLMs that
// occasionally return arrays (e.g. ["x","y"]) or nested values for subj/rel/obj
// instead of the scalar strings the prompt asks for.
type flexibleField string

func (f *flexibleField) UnmarshalJSON(data []byte) error {
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		*f = flexibleField(s)
		return nil
	}

	var arr []flexibleField
	if err := json.Unmarshal(data, &arr); err == nil {
		parts := make([]string, 0, len(arr))
		for _, v := range arr {
			v = flexibleField(strings.TrimSpace(string(v)))
			if v != "" {
				parts = append(parts, string(v))
			}
		}
		*f = flexibleField(strings.Join(parts, ", "))
		return nil
	}

	var raw interface{}
	if err := json.Unmarshal(data, &raw); err == nil {
		if raw == nil {
			*f = ""
			return nil
		}
		switch v := raw.(type) {
		case float64:
			if v == float64(int64(v)) {
				*f = flexibleField(fmt.Sprintf("%d", int64(v)))
			} else {
				*f = flexibleField(fmt.Sprintf("%g", v))
			}
		case bool:
			*f = flexibleField(fmt.Sprintf("%t", v))
		default:
			b, err := json.Marshal(v)
			if err != nil {
				return err
			}
			*f = flexibleField(string(b))
		}
		return nil
	}

	return fmt.Errorf("cannot unmarshal %q into flexibleField", string(data))
}

type extractedTriple struct {
	Subj flexibleField `json:"subj"`
	Rel  flexibleField `json:"rel"`
	Obj  flexibleField `json:"obj"`
}

type extractedPayload struct {
	Triples []extractedTriple `json:"triples"`
}

func (e *openaiTripleExtractor) Extract(ctx context.Context, mem *Memory) ([]*Triple, error) {
	if mem == nil || strings.TrimSpace(mem.Content) == "" {
		return nil, nil
	}

	body := chatRequest{
		Model: e.cfg.Model,
		Messages: []chatMessage{
			{Role: "system", Content: extractorPrompt},
			{Role: "user", Content: buildExtractorUserMessage(mem)},
		},
		ResponseFormat: &responseFormat{Type: "json_object"},
		Temperature:    0,
		MaxTokens:      e.cfg.MaxTokens,
	}
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, fmt.Errorf("marshal request: %w", err)
	}

	var lastErr error
	for attempt := 0; attempt <= e.cfg.MaxRetries; attempt++ {
		if attempt > 0 {
			delay := time.Duration(attempt*2) * time.Second
			e.logger.Warn("triple extraction retry after failure",
				zap.String("memory_id", mem.ID),
				zap.Int("attempt", attempt+1),
				zap.Duration("delay", delay),
				zap.Error(lastErr),
			)
			timer := time.NewTimer(delay)
			select {
			case <-timer.C:
			case <-ctx.Done():
				timer.Stop()
				return nil, ctx.Err()
			}
		}

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.cfg.BaseURL+"/chat/completions", bytes.NewReader(payload))
		if err != nil {
			return nil, fmt.Errorf("build request: %w", err)
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer "+e.cfg.APIKey)

		resp, err := e.client.Do(req)
		if err != nil {
			lastErr = fmt.Errorf("call extractor: %w", err)
			if e.isRetryableError(err) && attempt < e.cfg.MaxRetries {
				continue
			}
			return nil, lastErr
		}

		respBody, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		_ = resp.Body.Close()
		if err != nil {
			lastErr = fmt.Errorf("read response: %w", err)
			if e.isRetryableError(err) && attempt < e.cfg.MaxRetries {
				continue
			}
			return nil, lastErr
		}
		if resp.StatusCode/100 != 2 {
			lastErr = fmt.Errorf("extractor http %d: %s", resp.StatusCode, truncateError(string(respBody)))
			if e.isRetryableStatus(resp.StatusCode) && attempt < e.cfg.MaxRetries {
				continue
			}
			return nil, lastErr
		}

		var chat chatResponse
		if err := json.Unmarshal(respBody, &chat); err != nil {
			return nil, fmt.Errorf("decode response: %w", err)
		}
		if chat.Error != nil && chat.Error.Message != "" {
			return nil, fmt.Errorf("extractor error: %s", chat.Error.Message)
		}
		if len(chat.Choices) == 0 || chat.Choices[0].Message.Content == "" {
			return nil, fmt.Errorf("extractor: empty completion")
		}

		var parsed extractedPayload
		if err := json.Unmarshal([]byte(chat.Choices[0].Message.Content), &parsed); err != nil {
			return nil, fmt.Errorf("decode triples: %w", err)
		}
		if len(parsed.Triples) == 0 {
			return nil, nil
		}

		out := make([]*Triple, 0, len(parsed.Triples))
		for _, raw := range parsed.Triples {
			t := &Triple{
				Subject:  strings.TrimSpace(string(raw.Subj)),
				Relation: strings.TrimSpace(string(raw.Rel)),
				Object:   strings.TrimSpace(string(raw.Obj)),
				MemoryID: mem.ID,
				LinkType: LinkTypeExtracted,
				Weight:   1,
			}
			// Reuse Triple.validate() so partial/empty rows from the LLM are
			// skipped silently rather than failing the whole batch — the
			// model occasionally drops a field, and one bad triple should
			// not invalidate the rest of the response.
			if err := t.validate(); err != nil {
				continue
			}
			out = append(out, t)
		}
		return out, nil
	}

	return nil, lastErr
}

func (e *openaiTripleExtractor) isRetryableError(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return true
	}
	return false
}

func (e *openaiTripleExtractor) isRetryableStatus(status int) bool {
	return status >= 500 || status == 429 || status == 408
}

func buildExtractorUserMessage(mem *Memory) string {
	var b strings.Builder
	if mem.Title != "" {
		b.WriteString("Title: ")
		b.WriteString(mem.Title)
		b.WriteByte('\n')
	}
	if mem.Type != "" {
		b.WriteString("Type: ")
		b.WriteString(string(mem.Type))
		b.WriteByte('\n')
	}
	if mem.Context != "" {
		b.WriteString("Context: ")
		b.WriteString(mem.Context)
		b.WriteByte('\n')
	}
	if len(mem.Tags) > 0 {
		b.WriteString("Tags: ")
		b.WriteString(strings.Join(mem.Tags, ", "))
		b.WriteByte('\n')
	}
	b.WriteString("Content:\n")
	b.WriteString(mem.Content)
	return b.String()
}

func truncateError(s string) string {
	const maxLen = 200
	if len(s) <= maxLen {
		return s
	}
	return s[:maxLen] + "..."
}
