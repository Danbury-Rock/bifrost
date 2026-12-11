package anthropic

import (
	"testing"
	"time"

	"github.com/bytedance/sonic"
	schemas "github.com/maximhq/bifrost/core/schemas"
	"github.com/tidwall/gjson"
)

// The turn after a pending code-execution call: Anthropic runs the call and its
// result arrives at the top of the next response, whose content holds no
// server_tool_use for it. The result must survive the round trip, or the next
// request is refused ("bash_code_execution tool use with id ... was found
// without a corresponding bash_code_execution_tool_result block").
const codeExecLateResultAssistantContent = `[
  { "type": "bash_code_execution_tool_result", "tool_use_id": "srvtoolu_pending1",
    "content": { "type": "bash_code_execution_result", "stdout": "50 rows\n", "stderr": "", "return_code": 0, "content": [] } },
  { "type": "tool_use", "id": "toolu_rows2", "name": "add_rows", "input": { "rows": [] } }
]`

func TestCodeExecution_LateResultSurvives_Response(t *testing.T) {
	raw := `{
  "model": "claude-opus-5-5", "id": "msg_late1", "type": "message", "role": "assistant",
  "content": ` + codeExecLateResultAssistantContent + `,
  "container": { "id": "container_pending1", "expires_at": "2026-12-09T16:34:35Z" },
  "stop_reason": "tool_use",
  "usage": { "input_tokens": 10, "output_tokens": 5 }
}`
	var resp AnthropicMessageResponse
	if err := sonic.Unmarshal([]byte(raw), &resp); err != nil {
		t.Fatalf("unmarshal response: %v", err)
	}
	ctx := schemas.NewBifrostContext(nil, time.Time{})

	back := ToAnthropicResponsesResponse(ctx, resp.ToBifrostResponsesResponse(ctx))
	out, err := sonic.Marshal(back)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	assertLateResultShape(t, gjson.GetBytes(out, "content"), out)
}

func TestCodeExecution_LateResultSurvives_Request(t *testing.T) {
	raw := `{
  "model": "claude-opus-5-5",
  "max_tokens": 1000,
  "tools": [ { "type": "code_execution_20260521", "name": "code_execution" },
             { "name": "get_builder_items", "input_schema": { "type": "object" } },
             { "name": "list_units", "input_schema": { "type": "object" } },
             { "name": "add_rows", "input_schema": { "type": "object" } } ],
  "messages": [
    { "role": "user", "content": [ { "type": "text", "text": "Read it." } ] },
    { "role": "assistant", "content": ` + codeExecPendingCallAssistantContent + ` },
    { "role": "user", "content": [ { "type": "tool_result", "tool_use_id": "toolu_items1", "content": "[]" },
                                   { "type": "tool_result", "tool_use_id": "toolu_units1", "content": "[]" } ] },
    { "role": "assistant", "content": ` + codeExecLateResultAssistantContent + ` },
    { "role": "user", "content": [ { "type": "tool_result", "tool_use_id": "toolu_rows2", "content": "kept 0" } ] }
  ]
}`
	var req AnthropicMessageRequest
	if err := sonic.Unmarshal([]byte(raw), &req); err != nil {
		t.Fatalf("unmarshal request: %v", err)
	}
	ctx := schemas.NewBifrostContext(nil, time.Time{})

	back, err := ToAnthropicResponsesRequest(ctx, req.ToBifrostResponsesRequest(ctx))
	if err != nil {
		t.Fatalf("ToAnthropicResponsesRequest: %v", err)
	}
	out, err := sonic.Marshal(back)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	msgs := gjson.GetBytes(out, "messages").Array()
	var lateTurn *gjson.Result
	for i := range msgs {
		for _, b := range msgs[i].Get("content").Array() {
			if b.Get("id").String() == "toolu_rows2" {
				lateTurn = &msgs[i]
			}
		}
	}
	if lateTurn == nil {
		t.Fatalf("assistant turn with toolu_rows2 missing after round trip: %s", out)
	}
	assertLateResultShape(t, lateTurn.Get("content"), out)

	pending := 0
	for _, m := range msgs {
		for _, b := range m.Get("content").Array() {
			if b.Get("type").String() == "server_tool_use" && b.Get("id").String() == "srvtoolu_pending1" {
				pending++
			}
		}
	}
	if pending != 1 {
		t.Fatalf("want the pending call once in the history, got %d: %s", pending, out)
	}
}

func assertLateResultShape(t *testing.T, content gjson.Result, out []byte) {
	t.Helper()
	var results, calls int
	for _, b := range content.Array() {
		switch b.Get("type").String() {
		case "bash_code_execution_tool_result":
			if b.Get("tool_use_id").String() != "srvtoolu_pending1" {
				t.Fatalf("result for the wrong call: %s", b.Raw)
			}
			if got := b.Get("content.stdout").String(); got != "50 rows\n" {
				t.Fatalf("result stdout = %q, want %q: %s", got, "50 rows\n", b.Raw)
			}
			results++
		case "server_tool_use":
			calls++
		}
	}
	if results != 1 {
		t.Fatalf("want 1 bash_code_execution_tool_result in the late turn, got %d: %s", results, out)
	}
	if calls != 0 {
		t.Fatalf("the late turn must not gain a server_tool_use, got %d: %s", calls, out)
	}
	if first := content.Array()[0].Get("type").String(); first != "bash_code_execution_tool_result" {
		t.Fatalf("result must stay first in the turn, first block is %q: %s", first, out)
	}
}
