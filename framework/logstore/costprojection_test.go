package logstore

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/maximhq/bifrost/core/schemas"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The cost projection serves callers that only stamp spend onto their own records. On
// SQLite the list projection still returns the last message of every row's history, and
// on Postgres the whole history; a page of image-bearing chat rows is then hundreds of
// MB, which killed a 1 GiB replica every time a cost reader polled. The cost projection
// must carry no message content at all.

func TestCostProjectionReturnsCostWithoutMessageContent(t *testing.T) {
	store := newProjectionTestStore(t)
	ctx := context.Background()

	image := "data:image/png;base64," + strings.Repeat("A", 256*1024)
	text := "what is in this picture?"
	vkID, vkName := "vk-1", "tenant:app:user"
	cost := 0.0123
	entry := &Log{
		ID:             "chat-1",
		Timestamp:      time.Now().UTC(),
		Object:         "chat_completion",
		Provider:       "anthropic",
		Model:          "claude-sonnet-5",
		Status:         "success",
		VirtualKeyID:   &vkID,
		VirtualKeyName: &vkName,
		Cost:           &cost,
		ContentSummary: text,
		InputHistoryParsed: []schemas.ChatMessage{{
			Role: schemas.ChatMessageRoleUser,
			Content: &schemas.ChatMessageContent{ContentBlocks: []schemas.ChatContentBlock{
				{Type: schemas.ChatContentBlockTypeText, Text: &text},
				{Type: schemas.ChatContentBlockTypeImage, ImageURLStruct: &schemas.ChatInputImage{URL: image}},
			}},
		}},
	}
	require.NoError(t, entry.SerializeFields())
	require.NoError(t, store.Create(ctx, entry))

	result, err := store.SearchLogCosts(ctx, SearchFilters{VirtualKeyIDs: []string{vkID}}, PaginationOptions{Limit: 10})
	require.NoError(t, err)
	require.Len(t, result.Logs, 1)
	assert.EqualValues(t, 1, result.Pagination.TotalCount)

	got := result.Logs[0]
	assert.Equal(t, "chat-1", got.ID)
	assert.Equal(t, "success", got.Status)
	require.NotNil(t, got.VirtualKeyID)
	assert.Equal(t, vkID, *got.VirtualKeyID)
	require.NotNil(t, got.Cost)
	assert.InDelta(t, cost, *got.Cost, 1e-9)
	assert.False(t, got.Timestamp.IsZero())

	assert.Empty(t, got.InputHistory, "the cost projection must not read the message history")
	assert.Nil(t, got.InputHistoryParsed)
	assert.Empty(t, got.ResponsesInputHistory)
	assert.Empty(t, got.ContentSummary)
}

func TestCostProjectionSelectsNoPayloadColumns(t *testing.T) {
	cols := newProjectionTestStore(t).costSelectColumns()
	for _, payload := range []string{"input_history", "output_message", "content_summary", "raw_request", "raw_response"} {
		assert.NotContainsf(t, cols, payload, "costSelectColumns must not read %q", payload)
	}
	for blob := range billingPayloadColumns {
		assert.Falsef(t, containsColumn(cols, blob), "costSelectColumns must not select %q", blob)
	}
}
