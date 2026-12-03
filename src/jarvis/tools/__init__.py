from jarvis.tools.registry import Risk, ToolContext, ToolError, ToolRegistry, ToolSpec


def default_registry() -> ToolRegistry:
    from jarvis.tools.builtin import register_builtin_tools

    return register_builtin_tools(ToolRegistry())


__all__ = ["Risk", "ToolContext", "ToolError", "ToolRegistry", "ToolSpec", "default_registry"]
