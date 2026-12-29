"""The configurable built-in hierarchy shared by Settings and Access."""

from mira.settings import CORE_READ_ONLY_TOOLS, INBUILT_DANGEROUS_TOOLS


def builtin_tool_groups(
    metadata: list[dict[str, str]],
) -> list[tuple[str, list[tuple[str, tuple[str, ...]]]]]:
    """Core follows policy order; bundled features opt in with TOOL_GROUP."""
    core_names = {*CORE_READ_ONLY_TOOLS, *INBUILT_DANGEROUS_TOOLS}
    additional = {
        item["name"] for item in metadata
        if item.get("group") and item.get("name") and item.get("source") in {"default", "project"}
    }
    additional.add("validate_skill")
    return [
        ("Core Tools", [("Read-only", CORE_READ_ONLY_TOOLS), ("Actions", INBUILT_DANGEROUS_TOOLS)]),
        ("Additional Tools", [("", tuple(sorted(additional - core_names, key=str.casefold)))]),
    ]
