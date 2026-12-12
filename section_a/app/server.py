"""Launch one named server over stdio."""
import sys
from mcp.server import MCPServer
from app.tools import SERVERS

if __name__ == "__main__":
    name = sys.argv[1]
    server = MCPServer(name)
    for tool in SERVERS[name]:
        server.tool()(tool)
    server.run(transport="stdio")
