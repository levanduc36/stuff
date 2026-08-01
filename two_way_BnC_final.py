"""Two-way parking-lot design with Gurobi Branch-and-Cut.

Paper-aligned components:
- x0/x90 parking orientations and y driveway variables;
- disaggregated single-purpose and parking-accessibility constraints;
- forward/reverse hop valid inequalities;
- MIPSOL separation with minimum-cardinality vertex cuts;
- strengthened lazy feasibility cuts corresponding to paper constraint (33).

No flow variables and no big-M flow formulation are used.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
import gurobipy as gp
from gurobipy import GRB

from BnC_utils import (
    build_graph,
    connected_component,
    exact_hop_ring,
    minimum_vertex_cut,
    reverse_hop_partitions,
    vertex_partition_from_separator,
)
from map_two_way import *

# R2 resolution used in the paper's main experiments.
w = 1
ell = 2
delta = 2

# Adjustable valid-inequality controls.
MAX_HOP_DISTANCE = 3
HOP_REGULAR_THRESHOLD = 2
CUT_SIZE_THRESHOLD = 8


def in_grid(cell):
    i, j = cell
    return 0 <= i < ROWS and 0 <= j < COLS


def parking0_cells(anchor):
    i, j = anchor
    return {(i + di, j + dj) for di in range(w) for dj in range(ell)}


def parking90_cells(anchor):
    i, j = anchor
    return {(i + di, j + dj) for di in range(ell) for dj in range(w)}


def drive_cells(anchor):
    i, j = anchor
    return {
        (i + di, j + dj)
        for di in range(delta)
        for dj in range(delta)
    }


def valid_field(cells):
    return all(in_grid(cell) and cell not in B for cell in cells)


# ---------------------------------------------------------------------------
# Geometry and valid anchors
# ---------------------------------------------------------------------------
P0 = {anchor for anchor in L if valid_field(parking0_cells(anchor))}
P90 = {anchor for anchor in L if valid_field(parking90_cells(anchor))}
D_all = {anchor for anchor in L if valid_field(drive_cells(anchor))}

P0_sets = {cell: [] for cell in L if cell not in B}
P90_sets = {cell: [] for cell in L if cell not in B}
D_sets_all = {cell: [] for cell in L if cell not in B}

for anchor in P0:
    for cell in parking0_cells(anchor):
        P0_sets[cell].append(anchor)

for anchor in P90:
    for cell in parking90_cells(anchor):
        P90_sets[cell].append(anchor)

for anchor in D_all:
    for cell in drive_cells(anchor):
        D_sets_all[cell].append(anchor)


def resolve_drive_anchor(point, candidates, containing_map):
    """Use the map point directly, or a valid drive field containing it."""
    if point in candidates:
        return point
    containing = containing_map.get(point, [])
    if not containing:
        raise ValueError(f"No valid driving field contains map point {point}.")
    return min(
        containing,
        key=lambda anchor: (
            abs(anchor[0] - point[0]) + abs(anchor[1] - point[1]),
            anchor,
        ),
    )


entry_anchor = resolve_drive_anchor(entrance, D_all, D_sets_all)
exit_anchor = resolve_drive_anchor(exit, D_all, D_sets_all)

# As in the reference code, remove structurally disconnected valid-drive
# components that cannot be connected to the entrance at all.
G_all = build_graph(D_all, directed=False)
D = connected_component(G_all, entry_anchor)
if exit_anchor not in D:
    raise ValueError("Entrance and exit are in different structural components.")
G = G_all.subgraph(D).copy()

D_sets = {cell: [] for cell in L if cell not in B}
for anchor in D:
    for cell in drive_cells(anchor):
        D_sets[cell].append(anchor)

succ = {node: sorted(G.neighbors(node)) for node in D}

N0 = {}
for anchor in P0:
    i, j = anchor
    access = set()
    for di in range(w):
        access.add((i + di, j - delta))
        access.add((i + di, j + ell))
    N0[anchor] = sorted(access & D)

N90 = {}
for anchor in P90:
    i, j = anchor
    access = set()
    for dj in range(w):
        access.add((i - delta, j + dj))
        access.add((i + ell, j + dj))
    N90[anchor] = sorted(access & D)


def augmented_vertex_parking(cell, far_side, separator):
    """Parking terms used on the strengthened LHS of (31)/(33)."""
    permitted = set(far_side) | set(separator)
    p0_terms = [
        anchor
        for anchor in P0_sets.get(cell, [])
        if N0[anchor] and set(N0[anchor]).issubset(permitted)
    ]
    p90_terms = [
        anchor
        for anchor in P90_sets.get(cell, [])
        if N90[anchor] and set(N90[anchor]).issubset(permitted)
    ]
    return p0_terms, p90_terms


# ---------------------------------------------------------------------------
# Gurobi model
# ---------------------------------------------------------------------------
model = gp.Model("two_way_BnC_final")

x0 = model.addVars(sorted(P0), vtype=GRB.BINARY, name="x0")
x90 = model.addVars(sorted(P90), vtype=GRB.BINARY, name="x90")
y = model.addVars(sorted(D), vtype=GRB.BINARY, name="y")

model.setObjective(
    gp.quicksum(x0[a] for a in P0) + gp.quicksum(x90[a] for a in P90),
    GRB.MAXIMIZE,
)

# Disaggregated single-purpose constraints, paper constraint (3).
for cell in L:
    if cell in B:
        continue
    parking_use = (
        gp.quicksum(x0[a] for a in P0_sets[cell])
        + gp.quicksum(x90[a] for a in P90_sets[cell])
    )
    if D_sets[cell]:
        for drive_anchor in D_sets[cell]:
            model.addConstr(
                y[drive_anchor] + parking_use <= 1,
                name=f"single_{cell[0]}_{cell[1]}_{drive_anchor[0]}_{drive_anchor[1]}",
            )
    else:
        model.addConstr(
            parking_use <= 1,
            name=f"single_{cell[0]}_{cell[1]}_nodrive",
        )

# Parking accessibility, paper constraints (4) and (5).
model.addConstrs(
    (x0[a] <= gp.quicksum(y[d] for d in N0[a]) for a in P0),
    name="access0",
)
model.addConstrs(
    (x90[a] <= gp.quicksum(y[d] for d in N90[a]) for a in P90),
    name="access90",
)

# Entrance, exit, and existing drive fields are mandatory.
model.addConstr(y[entry_anchor] == 1, name="fixed_entrance")
model.addConstr(y[exit_anchor] == 1, name="fixed_exit")
for drive_anchor in Q:
    if drive_anchor in D:
        model.addConstr(y[drive_anchor] == 1, name=f"fixed_drive_{drive_anchor}")



# Forward hop inequalities, strengthened form of paper constraint (32).
for node in sorted(D):
    if node == entry_anchor or not nx.has_path(G, node, entry_anchor):
        continue
    distance_to_entry = nx.shortest_path_length(G, node, entry_anchor)
    max_distance = min(MAX_HOP_DISTANCE, max(0, distance_to_entry - 1))
    for hop_distance in range(1, max_distance + 1):
        initial_separator = exact_hop_ring(G, node, hop_distance)
        far_side, separator = vertex_partition_from_separator(
            G, entry_anchor, initial_separator
        )
        if node not in far_side or not separator:
            continue
        p0_aug, p90_aug = augmented_vertex_parking(node, far_side, separator)
        lhs = (
            y[node]
            + gp.quicksum(x0[a] for a in p0_aug)
            + gp.quicksum(x90[a] for a in p90_aug)
        )
        rhs_nodes = sorted(separator)
        rhs = gp.quicksum(y[d] for d in rhs_nodes)
        constraint = model.addConstr(
            lhs <= rhs,
            name=f"forward_hop_{node[0]}_{node[1]}_{hop_distance}",
        )
        if (
            hop_distance > HOP_REGULAR_THRESHOLD
            and len(rhs_nodes) > CUT_SIZE_THRESHOLD
        ):
            constraint.Lazy = 1

# Reverse hop inequalities generated from rings around the entrance.
entry_distances = nx.single_source_shortest_path_length(G, entry_anchor)
max_entry_distance = max(entry_distances.values(), default=0)
for hop_distance in range(1, min(MAX_HOP_DISTANCE, max_entry_distance - 1) + 1):
    initial_separator = {
        node for node, distance in entry_distances.items() if distance == hop_distance
    }
    for far_side, separator in reverse_hop_partitions(
        G, entry_anchor, initial_separator
    ):
        if not far_side or not separator:
            continue
        rhs_nodes = sorted(separator)
        rhs = gp.quicksum(y[d] for d in rhs_nodes)
        for node in sorted(far_side):
            p0_aug, p90_aug = augmented_vertex_parking(node, far_side, separator)
            lhs = (
                y[node]
                + gp.quicksum(x0[a] for a in p0_aug)
                + gp.quicksum(x90[a] for a in p90_aug)
            )
            constraint = model.addConstr(
                lhs <= rhs,
                name=f"reverse_hop_{hop_distance}_{node[0]}_{node[1]}",
            )
            if (
                hop_distance > HOP_REGULAR_THRESHOLD
                and len(rhs_nodes) > CUT_SIZE_THRESHOLD
            ):
                constraint.Lazy = 1


# ---------------------------------------------------------------------------
# Branch-and-Cut callback: minimum vertex-cut separation (paper constraint 33)
# ---------------------------------------------------------------------------
def lazy_two_way_connectivity(cb_model, where):
    if where != GRB.Callback.MIPSOL:
        return

    active = {
        node for node in cb_model._D if cb_model.cbGetSolution(cb_model._y[node]) > 0.5
    }
    if cb_model._entry_anchor not in active:
        return

    incumbent_graph = cb_model._G.subgraph(active).copy()
    components = [set(component) for component in nx.connected_components(incumbent_graph)]
    entry_component = next(
        component for component in components if cb_model._entry_anchor in component
    )

    # Explicitly check that the exit is in the entrance component.  Since the
    # exit is fixed active, it will otherwise appear among the target components.
    exit_connected = cb_model._exit_anchor in entry_component
    target_components = [component for component in components if component != entry_component]
    if exit_connected and not target_components:
        return

    for target_component in target_components:
        # Paper contraction: all active components except the target form the
        # source terminal set, and the target component forms the sink set.
        source_nodes = active - target_component
        separator, _, far_side = minimum_vertex_cut(
            cb_model._G, source_nodes, target_component
        )

        if not far_side:
            reduced = cb_model._G.copy()
            reduced.remove_nodes_from(separator)
            representative = next(iter(target_component))
            far_side = connected_component(reduced, representative)

        for node in sorted(target_component):
            p0_aug, p90_aug = augmented_vertex_parking(node, far_side, separator)
            signature = (
                "two_way_vertex",
                node,
                frozenset(separator),
                frozenset(p0_aug),
                frozenset(p90_aug),
            )
            if signature in cb_model._cut_signatures:
                continue
            cb_model._cut_signatures.add(signature)

            lhs = (
                cb_model._y[node]
                + gp.quicksum(cb_model._x0[a] for a in p0_aug)
                + gp.quicksum(cb_model._x90[a] for a in p90_aug)
            )
            rhs = gp.quicksum(cb_model._y[d] for d in separator)
            cb_model.cbLazy(lhs <= rhs)
            cb_model._cut_count += 1


model._x0 = x0
model._x90 = x90
model._y = y
model._D = D
model._G = G
model._entry_anchor = entry_anchor
model._exit_anchor = exit_anchor
model._cut_signatures = set()
model._cut_count = 0

model.Params.LazyConstraints = 1
model.optimize(lazy_two_way_connectivity)


# ---------------------------------------------------------------------------
# Output and visualization
# ---------------------------------------------------------------------------
if model.SolCount:
    selected_x0 = sorted(a for a in P0 if x0[a].X > 0.5)
    selected_x90 = sorted(a for a in P90 if x90[a].X > 0.5)
    selected_y = sorted(d for d in D if y[d].X > 0.5)

    print("Objective =", model.ObjVal)
    print("x0 =", selected_x0)
    print("x90 =", selected_x90)
    print("y =", selected_y)
    print("Lazy vertex cuts =", model._cut_count)
else:
    selected_x0 = []
    selected_x90 = []
    selected_y = []
    print("Model status:", model.Status)


def plot_two_way_solution():
    if not model.SolCount:
        return

    fig, ax = plt.subplots(figsize=(10, 10))
    rows = max(i for i, _ in L) + 1
    cols = max(j for _, j in L) + 1

    selected_drive_cells = set().union(
        *(drive_cells(anchor) for anchor in selected_y)
    ) if selected_y else set()

    for i, j in L:
        color = "white"
        if (i, j) in B:
            color = "black"
        elif (i, j) in selected_drive_cells:
            color = "lightgray"

        for anchor in selected_x0:
            if (i, j) in parking0_cells(anchor):
                color = "lightgreen"
        for anchor in selected_x90:
            if (i, j) in parking90_cells(anchor):
                color = "lightblue"

        ax.add_patch(
            plt.Rectangle(
                (j, rows - i - 1),
                1,
                1,
                facecolor=color,
                edgecolor="gray",
                linewidth=0.8,
            )
        )

    for i, j in selected_x0 + selected_x90:
        ax.scatter(j + 0.5, rows - i - 0.5, s=55, color="black", zorder=5)

    ei, ej = entrance
    ax.text(
        ej + 0.5,
        rows - ei - 0.5,
        "IN",
        color="green",
        fontsize=13,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=6,
    )
    oi, oj = exit
    ax.text(
        oj + 0.5,
        rows - oi - 0.5,
        "OUT",
        color="blue",
        fontsize=13,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=6,
    )

    ax.text(
        0,
        -0.5,
        f"Cars = {len(selected_x0) + len(selected_x90)} "
        f"(horizontal={len(selected_x0)}, vertical={len(selected_x90)})",
        fontsize=12,
    )
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    plt.axis("off")
    plt.show()


plot_two_way_solution()
