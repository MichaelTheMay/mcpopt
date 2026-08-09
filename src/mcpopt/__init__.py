"""mcpopt: verifier-gated eval synthesis and description optimization for MCP servers."""

from .models import (
    Classification,
    ParamSpec,
    TaskRecord,
    ToolSpec,
    ToolSpecNoDesc,
    strip_descriptions,
)

__version__ = "0.1.0"

__all__ = [
    "Classification",
    "ParamSpec",
    "TaskRecord",
    "ToolSpec",
    "ToolSpecNoDesc",
    "__version__",
    "strip_descriptions",
]
