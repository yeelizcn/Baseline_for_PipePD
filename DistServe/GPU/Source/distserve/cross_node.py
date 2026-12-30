"""Stage-isolated placement for the disaggregated KV-transfer path.

The original adaptation assumed two physical hosts.  Ray can also run the
Prefill and Decode stages as two separate Ray nodes on one host.  In that
case NodeID is still different for each Ray process, while the two processes
share the host and may use different physical GPU pairs.  Custom resources
are used when available so that a placement group cannot accidentally land
on the other Ray node when both nodes have the same IP address.
"""
import math
import re
from urllib.parse import urlparse

def validate_config(config, context, decoding):
    for p in (context, decoding):
        if (p.tensor_parallel_size, p.pipeline_parallel_size) != (2, 1):
            raise ValueError("Cross-node mode requires TP=2, PP=1 on both stages")
    if not config.get("prefill_node_id") or not config.get("decode_node_id"):
        raise ValueError("Explicit Ray node IDs are required")
    if config["prefill_node_id"] == config["decode_node_id"]:
        raise ValueError(
            "Prefill and Decode need different Ray node IDs; start two Ray "
            "node processes when both stages share one host"
        )
    address = urlparse(config.get("init_method", ""))
    if address.scheme != "tcp" or not address.hostname or not address.port:
        raise ValueError("init_method must be tcp://<prefill address>:<free port>")
    if not math.isfinite(config.get("timeout_s", 0)) or config["timeout_s"] <= 0:
        raise ValueError("timeout_s must be positive")

    resource_labels = []
    for role in ("prefill", "decode"):
        label = config.get(f"{role}_resource")
        if label is not None:
            if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]+", label):
                raise ValueError(f"{role}_resource must be a valid Ray resource name")
            resource_labels.append(label)
    if len(resource_labels) == 2 and resource_labels[0] == resource_labels[1]:
        raise ValueError("Prefill and Decode must use different Ray resource labels")

    gpu_model = config.get("gpu_model")
    if gpu_model is not None and (not isinstance(gpu_model, str) or not gpu_model.strip()):
        raise ValueError("gpu_model must be a non-empty string when provided")

def create_placement_groups(config):
    import ray
    from ray.util.placement_group import placement_group
    if not ray.is_initialized():
        raise RuntimeError("Connect explicitly to the dedicated Ray cluster first")
    nodes = {n["NodeID"]: n for n in ray.nodes() if n["Alive"]}
    groups = []
    try:
        for role in ("prefill", "decode"):
            node_id = config[role + "_node_id"]
            if node_id not in nodes:
                raise ValueError(f"Configured {role} Ray node is not alive: {node_id}")
            node = nodes[node_id]
            if node["Resources"].get("GPU") != 2:
                raise ValueError(
                    f"The {role} Ray node must expose exactly two assigned GPUs"
                )

            # A role resource is required for co-located Ray nodes.  Without
            # it, node:<IP> is ambiguous because both processes have the same
            # NodeManagerAddress.
            role_resource = config.get(f"{role}_resource")
            if role_resource:
                if node["Resources"].get(role_resource, 0) < 1:
                    raise ValueError(
                        f"{role} Ray node does not expose resource {role_resource!r}"
                    )
                bundle = {"GPU": 1, role_resource: 0.001}
            else:
                same_address = any(
                    other_id != node_id
                    and other["NodeManagerAddress"] == node["NodeManagerAddress"]
                    for other_id, other in nodes.items()
                )
                if same_address:
                    raise ValueError(
                        f"{role} placement needs {role}_resource when Ray nodes "
                        "share one host"
                    )
                bundle = {"GPU": 1, "node:" + node["NodeManagerAddress"]: 0.001}

            group = placement_group([bundle] * 2,
                                    strategy="STRICT_PACK")
            groups.append(group)
            ray.get(group.ready(), timeout=config["timeout_s"])
    except BaseException:
        for group in groups:
            ray.util.remove_placement_group(group)
        raise
    return [groups[0]], [groups[1]]
