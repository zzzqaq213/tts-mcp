# -*- coding: utf-8 -*-
import asyncio
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


async def main():
    async with streamablehttp_client("http://127.0.0.1:8765/mcp") as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("TOOLS:", [t.name for t in tools.tools])
            # 调用 speak 工具
            res = await session.call_tool("speak", {"text": "你好，这是一条 MCP 工具调用测试。", "speed": 1.0})
            for c in res.content:
                if getattr(c, "type", "") == "text":
                    print("SPEAK RESULT:", c.text[:400])


asyncio.run(main())
