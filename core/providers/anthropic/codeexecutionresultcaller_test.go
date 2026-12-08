package anthropic

import (
	"testing"
	"time"

	"github.com/bytedance/sonic"
	schemas "github.com/maximhq/bifrost/core/schemas"
	"github.com/tidwall/gjson"
)

// A code_execution_20260521 turn as Anthropic returns it: each code-execution
// server_tool_use carries caller {"type":"direct"}; its *_tool_result does not.
// Anthropic refuses "caller" on a code-execution result block when the turn is
// sent back ("messages.N.content.M.bash_code_execution_tool_result.caller: Extra
// inputs are not permitted"), so the round trip must not move the call's caller
// onto the result.
const codeExecDirectCallerAssistantContent = `[
  { "type": "server_tool_use", "id": "srvtoolu_bash1", "name": "bash_code_execution",
    "input": { "command": "ls /mnt/user-data/uploads" }, "caller": { "type": "direct" } },
  { "type": "bash_code_execution_tool_result", "tool_use_id": "srvtoolu_bash1",
    "content": { "type": "bash_code_execution_result", "stdout": "sheet.xlsx\n", "stderr": "", "return_code": 0, "content": [] } },
  { "type": "server_tool_use", "id": "srvtoolu_edit1", "name": "text_editor_code_execution",
    "input": { "command": "view", "path": "/tmp/a.txt" }, "caller": { "type": "direct" } },
  { "type": "text_editor_code_execution_tool_result", "tool_use_id": "srvtoolu_edit1",
    "content": { "type": "text_editor_code_execution_view_result", "file_type": "text", "content": "hello", "num_lines": 1, "start_line": 1, "total_lines": 1 } },
  { "type": "tool_use", "id": "toolu_submit1", "name": "submit_layout", "input": {} }
]`

func TestCodeExecution_DirectCallerStaysOffResultBlocks_Request(t *testing.T) {
	raw := `{
  "model": "claude-opus-5-5",
  "max_tokens": 1000,
  "tools": [ { "type": "code_execution_20260521", "name": "code_execution" }, { "name": "submit_layout", "input_schema": { "type": "object" } } ],
  "messages": [
    { "role": "user", "content": [ { "type": "text", "text": "Read it." } ] },
    { "role": "assistant", "content": ` + codeExecDirectCallerAssistantContent + ` },
    { "role": "user", "content": [ { "type": "tool_result", "tool_use_id": "toolu_submit1", "content": "ok" } ] }
  ]
}`
	var req AnthropicMessageRequest
	if err := sonic.Unmarshal([]byte(raw), &req); err != nil {
		t.Fatalf("unmarshal request: %v", err)
	}
	ctx := schemas.NewBifrostContext(nil, time.Time{})

	bif := req.ToBifrostResponsesRequest(ctx)
	if bif == nil {
		t.Fatal("ToBifrostResponsesRequest returned nil")
	}
	back, err := ToAnthropicResponsesRequest(ctx, bif)
	if err != nil {
		t.Fatalf("ToAnthropicResponsesRequest: %v", err)
	}
	out, err := sonic.Marshal(back)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	assertCodeExecCallers(t, gjson.GetBytes(out, "messages.#.content|@flatten"), out)
}

func TestCodeExecution_DirectCallerStaysOffResultBlocks_Response(t *testing.T) {
	raw := `{
  "model": "claude-opus-5-5", "id": "msg_direct1", "type": "message", "role": "assistant",
  "content": ` + codeExecDirectCallerAssistantContent + `,
  "container": { "id": "container_direct1", "expires_at": "2026-12-08T22:00:00Z" },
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

	assertCodeExecCallers(t, gjson.GetBytes(out, "content"), out)
}

func assertCodeExecCallers(t *testing.T, blocks gjson.Result, out []byte) {
	t.Helper()
	var results, uses int
	blocks.ForEach(func(_, b gjson.Result) bool {
		switch b.Get("type").String() {
		case "bash_code_execution_tool_result", "text_editor_code_execution_tool_result", "code_execution_tool_result":
			results++
			if b.Get("caller").Exists() {
				t.Errorf("%s for %s carries caller %s; Anthropic refuses it there\n%s",
					b.Get("type").String(), b.Get("tool_use_id").String(), b.Get("caller").Raw, out)
			}
		case "server_tool_use":
			uses++
			if b.Get("caller.type").String() != "direct" {
				t.Errorf("server_tool_use %s lost its caller (got %q)\n%s", b.Get("id").String(), b.Get("caller").Raw, out)
			}
		}
		return true
	})
	if results != 2 || uses != 2 {
		t.Fatalf("want 2 server_tool_use and 2 code-execution results after the round trip, got %d and %d\n%s", uses, results, out)
	}
}
