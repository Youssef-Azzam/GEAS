from __future__ import annotations


def focal_loss(logits, target, gamma: float = 2.0, weight=None):
    import torch
    import torch.nn.functional as F

    ce = F.cross_entropy(logits, target, weight=weight, reduction="none")
    pt = torch.exp(-ce)
    return ((1 - pt) ** gamma * ce).mean()


def multitask_pf_loss(outputs, data, weights: dict[str, float] | None = None):
    import torch
    import torch.nn.functional as F

    weights = weights or {}
    loss = torch.tensor(0.0, device=data.x.device)
    parts = {}
    if hasattr(data, "y_node") and outputs["node_vm_pu"].shape == data.y_node.shape:
        node_loss = F.smooth_l1_loss(outputs["node_vm_pu"], data.y_node)
        parts["node_voltage_smooth_l1"] = node_loss
        loss = loss + weights.get("node", 1.0) * node_loss
    if hasattr(data, "y_edge") and outputs["edge_loading_percent"].shape == data.y_edge.shape:
        edge_loss = F.smooth_l1_loss(torch.log1p(outputs["edge_loading_percent"].clamp_min(0)), torch.log1p(data.y_edge.clamp_min(0)))
        parts["edge_loading_log_smooth_l1"] = edge_loss
        loss = loss + weights.get("edge", 1.0) * edge_loss
    if hasattr(data, "y_graph"):
        pred_graph = outputs["graph_regression"]
        true_graph = data.y_graph
        if pred_graph.shape[-1] >= 3 and true_graph.shape[-1] >= 3:
            voltage_loss = F.smooth_l1_loss(pred_graph[:, 0:1], true_graph[:, 0:1])
            thermal_loss = F.smooth_l1_loss(
                torch.log1p(pred_graph[:, 1:3].clamp_min(0)),
                torch.log1p(true_graph[:, 1:3].clamp_min(0)),
            )
            graph_loss = voltage_loss + thermal_loss
            parts["graph_voltage_raw_smooth_l1"] = voltage_loss
            parts["graph_thermal_log_smooth_l1"] = thermal_loss
        else:
            graph_loss = F.smooth_l1_loss(pred_graph, true_graph)
        parts["graph_regression_smooth_l1"] = graph_loss
        loss = loss + weights.get("graph", 1.0) * graph_loss
    if hasattr(data, "y_class"):
        class_loss = focal_loss(outputs["graph_class_logits"], data.y_class.view(-1))
        parts["graph_class_focal"] = class_loss
        loss = loss + weights.get("class", 1.0) * class_loss
    false_safe_penalty = _false_safe_penalty(outputs, data)
    parts["false_safe_penalty"] = false_safe_penalty
    loss = loss + weights.get("false_safe", 0.25) * false_safe_penalty
    return loss, {name: float(value.detach().cpu()) for name, value in parts.items()}


def _false_safe_penalty(outputs, data):
    import torch
    import torch.nn.functional as F

    if not hasattr(data, "y_class"):
        return torch.tensor(0.0, device=data.x.device)
    logits = outputs["graph_class_logits"]
    probs = F.softmax(logits, dim=-1)
    safe_prob = probs[:, 0]
    non_safe_true = data.y_class.view(-1) != 0
    if not bool(non_safe_true.any()):
        return torch.tensor(0.0, device=data.x.device)
    return safe_prob[non_safe_true].mean()


def voltage_hinge_loss(pred_vm_pu, low: float = 0.95, high: float = 1.05):
    import torch

    return torch.relu(low - pred_vm_pu).pow(2).mean() + torch.relu(pred_vm_pu - high).pow(2).mean()


def thermal_hinge_loss(pred_loading_percent, limit: float = 100.0):
    import torch

    return torch.relu(pred_loading_percent - limit).pow(2).mean() / (limit * limit)


def opf_proxy_loss(outputs, data, weights: dict[str, float] | None = None):
    import torch
    import torch.nn.functional as F

    weights = weights or {}
    loss = torch.tensor(0.0, device=data.x.device)
    parts = {}
    if hasattr(data, "y_opf_graph"):
        pred = outputs["graph_regression"]
        true = data.y_opf_graph
        fraction_loss = F.smooth_l1_loss(pred[:, 0:2], true[:, 0:2])
        curtailed_kw_loss = F.smooth_l1_loss(
            torch.log1p(pred[:, 2:3].clamp_min(0)),
            torch.log1p(true[:, 2:3].clamp_min(0)),
        )
        over_serve_penalty = torch.relu(pred[:, 0:1] - true[:, 0:1]).mean()
        graph_loss = fraction_loss + curtailed_kw_loss + weights.get("over_serve", 0.25) * over_serve_penalty
        parts["opf_fraction_smooth_l1"] = fraction_loss
        parts["opf_curtailed_kw_log_smooth_l1"] = curtailed_kw_loss
        parts["opf_over_serve_penalty"] = over_serve_penalty
        loss = loss + weights.get("graph", 1.0) * graph_loss
    if hasattr(data, "y_opf_status"):
        status_loss = F.cross_entropy(outputs["status_logits"], data.y_opf_status.view(-1))
        parts["opf_status_cross_entropy"] = status_loss
        loss = loss + weights.get("status", 0.5) * status_loss
    if hasattr(data, "y_opf_constraints"):
        constraint_loss = F.binary_cross_entropy_with_logits(outputs["constraint_logits"], data.y_opf_constraints)
        parts["opf_constraint_bce"] = constraint_loss
        loss = loss + weights.get("constraints", 0.75) * constraint_loss
    if hasattr(data, "y_opf_node_served_fraction") and hasattr(data, "y_opf_node_mask"):
        mask = data.y_opf_node_mask.view(-1).bool()
        if bool(mask.any()):
            node_loss = F.smooth_l1_loss(outputs["node_served_fraction"][mask], data.y_opf_node_served_fraction[mask])
            parts["opf_node_control_smooth_l1"] = node_loss
            loss = loss + weights.get("node", 0.5) * node_loss
    return loss, {name: float(value.detach().cpu()) for name, value in parts.items()}
