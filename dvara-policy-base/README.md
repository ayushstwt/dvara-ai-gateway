# dvara-policy-base

The module adds the policy conditions `mcp_server`, `mcp_tool` and `mcp_arg`, which check MCP calls by
server, tool and argument. `McpPolicyConditionsAutoConfiguration` registers `McpConditionCompiler`, which
compiles them, when no other `ConditionCompiler` bean is present.

## Classes

| Class | What it does |
| --- | --- |
| `McpConditionCompiler` | Turns the three conditions of a policy rule into the rule classes below. |
| `McpPolicyConditionsAutoConfiguration` | Registers `McpConditionCompiler` when no other `ConditionCompiler` bean is present. |
| `McpServerAllowlistRule` | Matches a call to a server that is not on the list. |
| `McpServerDenylistRule` | Matches a call to a server that is on the list. |
| `McpToolAllowlistRule` | Matches a call to a tool that is not on the list. |
| `McpToolDenylistRule` | Matches a call to a tool that is on the list. |
| `McpArgRule` | Matches a call with an argument that is missing or breaks its `pattern`, `denylist` or `allowlist`. |

## Conditions

A rule with `action: DENY` refuses the calls it matches. When a rule has several conditions, or a condition
has both an `allowlist` and a `denylist`, all of them must match. To refuse calls for either reason, write
two rules. The rest of the policy format is in [POLICY-DSL.md](../dvara-gateway-policy/POLICY-DSL.md).

### `mcp_server`

Takes an `allowlist` or a `denylist` of server IDs.

```yaml
version: "1"
rules:
  - id: approved-servers
    action: DENY
    deny_message: "This MCP server is not approved"
    conditions:
      mcp_server:
        allowlist: [github, filesystem]
```

This refuses a call to any server other than `github` and `filesystem`.

### `mcp_tool`

Takes an `allowlist` or a `denylist` of tool names. A name applies on every server unless the rule also has
an `mcp_server` condition.

```yaml
version: "1"
rules:
  - id: no-deletes
    action: DENY
    deny_message: "Deleting is not allowed"
    conditions:
      mcp_tool:
        denylist: [delete_file, delete_repository]
```

This refuses a call to `delete_file` or `delete_repository` on any server.

### `mcp_arg`

Takes `rules`, a list of argument checks. Each has the argument's `name` and any of:

- `pattern`: a regular expression the whole value must match;
- `denylist`: values the argument must not have;
- `allowlist`: the only values the argument may have.

The condition matches as soon as one check fails. It does not pick out a tool by itself, so name the tool
with `mcp_tool`:

```yaml
version: "1"
rules:
  - id: write-inside-workspace
    action: DENY
    deny_message: "Files can only be written as text under /workspace"
    conditions:
      mcp_tool:
        denylist: [write_file]
      mcp_arg:
        rules:
          - name: path
            pattern: "/workspace/.*"
            denylist: [/workspace/.env]
          - name: encoding
            allowlist: [utf-8, ascii]
```

This refuses a `write_file` call when `path` is not under `/workspace/`, when `path` is `/workspace/.env`, or
when `encoding` is not `utf-8` or `ascii`. Other tools are not affected. The pattern compares text and does
not resolve `..`, so `/workspace/../etc/passwd` passes it.

An `mcp_arg` rule also refuses a call when a named argument is missing: here, a `write_file` call with no
`encoding` is refused.

The condition does not apply to a tool that a server offers a model in sampling, before the model calls it,
because its arguments are not known yet. The gateway marks that check with the policy context attribute
`McpArgRule.ARGUMENTS_NOT_YET_KNOWN`. The condition applies when the model calls the tool.
