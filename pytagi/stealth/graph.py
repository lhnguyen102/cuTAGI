"""Renders the graph that cutagi_stealth.Net.graph returns."""


def add_fan_out(graph: dict) -> dict:
    """graph plus "fan_out": the edges that are read more than once, a net
    output counting as a read. "readers" lists the nodes only."""
    readers = {node["id"]: [] for node in graph["nodes"]}
    for node in graph["nodes"]:
        for edge in node["reads"]:
            readers[edge].append(node["id"])
    fan_out = [
        {"id": edge, "readers": nodes}
        for edge, nodes in readers.items()
        if len(nodes) + graph["outputs"].count(edge) > 1
    ]
    return {**graph, "fan_out": fan_out}


def graph_text(graph: dict) -> str:
    """A table with one row per node, then one line per fan-out."""
    rows = [("id", "name", "layer", "reads", "shape", "kernel", "params")]
    for node in graph["nodes"]:
        rows.append(
            (
                f"#{node['id']}",
                node["name"],
                node["layer"],
                _edges(node["reads"]),
                ",".join(map(str, node["shape"])),
                node["kernel"],
                f"{node['params']:,}",
            )
        )
    widths = [max(map(len, column)) for column in zip(*rows)]
    lines = [
        "  ".join(
            cell.ljust(width) for cell, width in zip(row, widths)
        ).rstrip()
        for row in rows
    ]
    for edge in graph["fan_out"]:
        readers = [f"#{node}" for node in edge["readers"]]
        readers += ["output"] * graph["outputs"].count(edge["id"])
        lines.append(f"fan-out: #{edge['id']} -> {', '.join(readers)}")
    return "\n".join(lines)


def _edges(ids) -> str:
    return ", ".join(f"#{i}" for i in ids)
