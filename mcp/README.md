# MCP server

QhubSim-lite ships a [Model Context Protocol](https://modelcontextprotocol.io) server, so
an AI assistant can write a circuit, run it and read the counts without any glue code.

| File | Use |
|---|---|
| [mcp.json](mcp.json) | client configuration when `qhubsim-lite[mcp]` is installed in the environment the client starts |
| [mcp.uvx.json](mcp.uvx.json) | the same with nothing installed: [uv](https://docs.astral.sh/uv/) fetches and runs the server |

Copy one of them to where your client reads its servers (`.mcp.json` in a project for Claude
Code, `claude_desktop_config.json` for Claude Desktop, `.cursor/mcp.json` for Cursor).
VS Code's `.vscode/mcp.json` takes the same entry under the key `servers` instead of
`mcpServers`.
[docs/mcp.md](../docs/mcp.md) has the details: the tools, what they return, and how to try
the server by hand.
