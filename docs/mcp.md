# Use from an AI assistant

QhubSim-lite includes a [Model Context Protocol](https://modelcontextprotocol.io) (MCP)
server. Once a client such as Claude Code, Claude Desktop or Cursor knows about it, the
assistant can write an OpenQASM 3 circuit, run it and read the counts on its own.

## Set up

Install the package with the `mcp` extra:

```bash
pip install "qhubsim-lite[mcp] @ git+https://github.com/qhub-cn/QhubSim-lite.git"
```

This adds the command `qhubsim-mcp`, which serves over stdio, and version 2 or later of
the `mcp` package. Register it with your client:

::::{tab-set}

:::{tab-item} Claude Code
```bash
claude mcp add qhubsim -- qhubsim-mcp
```
:::

:::{tab-item} JSON configuration
Claude Desktop (`claude_desktop_config.json`), Cursor (`.cursor/mcp.json`) and a
project's `.mcp.json` take the same entry:

```jsonc
{
  "mcpServers": {
    "qhubsim": { "command": "qhubsim-mcp" }
  }
}
```
:::

:::{tab-item} Without installing
With [uv](https://docs.astral.sh/uv/), the client can fetch and start the server itself:

```jsonc
{
  "mcpServers": {
    "qhubsim": {
      "command": "uvx",
      "args": ["--from",
               "qhubsim-lite[mcp] @ git+https://github.com/qhub-cn/QhubSim-lite.git",
               "qhubsim-mcp"]
    }
  }
}
```
:::

::::

If the client starts the server in a virtual environment other than its own, give the full
path of `qhubsim-mcp` as the command. The `mcp/` directory of the repository holds both
JSON files ready to copy.

## What the assistant gets

| Tool | Purpose |
|---|---|
| `guide` | The dialect on one page: workflow, how to read counts, methods and sizes, syntax, what is not supported, and example circuits. The server asks the assistant to read it first. |
| `simulate` | Runs circuit text and returns `counts`, `shots`, `seed` and `metadata`. Takes `shots`, `seed`, `method`, `device`, `precision`, `trajectories`, `sampling_mode` and `max_outcomes`. |
| `check_circuit` | Parses without running: qubits, clbits, whether the circuit is noisy or dynamic, the method that would run and the bytes of one state. |
| `capabilities` | Version, the backend in use, every built-in gate with its parameter and qubit counts, the noise channels and their arguments, limits, and the examples. |
| `explain_error` | The meaning of an error code and the general advice for it. |

The guide is also the resource `qhubsim://guide`, and `write_circuit` is a prompt that
turns a task into "write it, check it, run it, report the counts".

Two choices keep an assistant on track:

- **A failed circuit is an answer.** A tool never raises for a bad circuit. It returns
  `"status": "error"` with the error's `code`, `reason`, `hint` and `location` (line and
  column in the text the assistant sent), so the assistant can fix the line and try again.
- **Answers stay small.** `simulate` returns the 64 most frequent outcomes by default and
  says how many there were (`distinct_outcomes`, `truncated`); `max_outcomes=0` returns all.

`simulate` takes circuit text only and never opens a file. Every tool is declared
read-only, so a client can let the assistant call them without asking each time, and
runs go one at a time: a second `simulate` waits for the first.

## Try it by hand

The tools are plain functions, so you can see exactly what an assistant sees:

```python
# doctest
from qhubsim.mcp_server import EXAMPLES, check_circuit, simulate

answer = simulate(EXAMPLES["bell"], shots=1000, seed=7, device="cpu")
assert answer["status"] == "ok" and set(answer["counts"]) == {"00", "11"}

plan = check_circuit(EXAMPLES["teleport"])
assert plan["is_dynamic"] and plan["num_qubits"] == 3

bad = simulate("qubit[2] q;\nbit[2] c;\nfoo q[0];\nc = measure q;\n")
assert bad["status"] == "error" and bad["error"]["location"]["line"] == 3
print(bad["error"]["code"], "-", bad["error"]["reason"])
```

To watch the protocol itself, run the server under the MCP Inspector:

```bash
npx @modelcontextprotocol/inspector qhubsim-mcp
```
