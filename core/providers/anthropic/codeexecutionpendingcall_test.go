package anthropic

import (
	"testing"
	"time"

	"github.com/bytedance/sonic"
	schemas "github.com/maximhq/bifrost/core/schemas"
	"github.com/tidwall/gjson"
)

// A turn that stops for client tools while a code-execution call is still
// pending: Anthropic returns the bash server_tool_use with no result block next
// to the tool_use blocks, and runs the call once the tool results come back.
// Sending a result block for it is refused on the next turn
// ("bash_code_execution_tool_result.content.RequestBashCodeExecutionToolResultError.type:
// Input should be 'bash_code_execution_tool_result_error'"), so the round trip
// must leave the pending call without one.
const codeExecPendingCallAssistantContent = `[
  { "type": "server_tool_use", "id": "srvtoolu_done1", "name": "bash_code_execution",
    "input": { "command": "ls" }, "caller": { "type": "direct" } },
  { "type": "bash_code_execution_tool_result", "tool_use_id": "srvtoolu_done1",
    "content": { "type": "bash_code_execution_result", "stdout": "a.pdf\n", "stderr": "", "return_code": 0, "content": [] } },
  { "type": "server_tool_use", "id": "srvtoolu_pending1", "name": "bash_code_execution",
    "input": { "command": "python3 read.py" }, "caller": { "type": "direct" } },
  { "type": "tool_use", "id": "toolu_items1", "name": "get_builder_items", "input": {} },
  { "type": "tool_use", "id": "toolu_units1", "name": "list_units", "input": {} }
]`

func TestCodeExecution_PendingCallGetsNoResultBlock_Response(t *testing.T) {
	raw := `{
  "model": "claude-opus-5-5", "id": "msg_pending1", "type": "message", "role": "assistant",
  "content": ` + codeExecPendingCallAssistantContent + `,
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

	assertPendingCallShape(t, gjson.GetBytes(out, "content"), out)
}

func TestCodeExecution_PendingCallGetsNoResultBlock_Request(t *testing.T) {
	raw := `{
  "model": "claude-opus-5-5",
  "max_tokens": 1000,
  "tools": [ { "type": "code_execution_20260521", "name": "code_execution" },
             { "name": "get_builder_items", "input_schema": { "type": "object" } },
             { "name": "list_units", "input_schema": { "type": "object" } } ],
  "messages": [
    { "role": "user", "content": [ { "type": "text", "text": "Read it." } ] },
    { "role": "assistant", "content": ` + codeExecPendingCallAssistantContent + ` },
    { "role": "user", "content": [ { "type": "tool_result", "tool_use_id": "toolu_items1", "content": "[]" },
                                   { "type": "tool_result", "tool_use_id": "toolu_units1", "content": "[]" } ] }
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

	assertPendingCallShape(t, gjson.GetBytes(out, "messages.#.content|@flatten"), out)
}

func assertPendingCallShape(t *testing.T, blocks gjson.Result, out []byte) {
	t.Helper()
	var sawPendingCall bool
	results := map[string]int{}
	for _, b := range blocks.Array() {
		switch b.Get("type").String() {
		case "server_tool_use":
			if b.Get("id").String() == "srvtoolu_pending1" {
				sawPendingCall = true
			}
		case "bash_code_execution_tool_result":
			results[b.Get("tool_use_id").String()]++
		}
	}
	if !sawPendingCall {
		t.Fatalf("pending server_tool_use was dropped\n%s", out)
	}
	if results["srvtoolu_pending1"] != 0 {
		t.Errorf("pending call got %d result block(s), want none\n%s", results["srvtoolu_pending1"], out)
	}
	if results["srvtoolu_done1"] != 1 {
		t.Errorf("finished call has %d result block(s), want 1\n%s", results["srvtoolu_done1"], out)
	}
}
