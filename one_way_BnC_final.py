"""One-way parking-lot design with Gurobi Branch-and-Cut.

Paper-aligned components:
- x0/x90 parking, y driveway, and z directed-lane variables;
- no f/g flow variables and no big-M flow constraints;
- disaggregated single-purpose and parking-accessibility constraints;
- bidirectional hop and dead-end valid inequalities;
- MIPSOL separation with minimum weighted directed edge cuts;
- strengthened lazy feasibility cuts corresponding to paper constraints
  (44) and (45), using entrance-to-drive and drive-to-exit reachability.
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
    minimum_directed_edge_cut,
    reachability_check,
    reverse_hop_partitions,
    vertex_partition_from_separator,
)
from map_one_way import *

w = 1
ell = 2
delta = 1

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

# Keep only the structural component containing the entrance, as in the
# reference implementation.  The directed model later chooses arc directions.
G_all_undirected = build_graph(D_all, directed=False)
D = connected_component(G_all_undirected, entry_anchor)
if exit_anchor not in D:
    raise ValueError("Entrance and exit are in different structural components.")
G_undirected = G_all_undirected.subgraph(D).copy()

# The paper removes a direct entrance/exit shortcut for the one-way model.
removed_direct_arcs = {(entry_anchor, exit_anchor), (exit_anchor, entry_anchor)}
G_directed = build_graph(
    D,
    directed=True,
    remove_edges=removed_direct_arcs,
)
ARC_PAIRS = sorted(G_directed.edges())
A = [(u[0], u[1], v[0], v[1]) for u, v in ARC_PAIRS]

D_sets = {cell: [] for cell in L if cell not in B}
for anchor in D:
    for cell in drive_cells(anchor):
        D_sets[cell].append(anchor)

succ = {node: sorted(G_directed.successors(node)) for node in D}
pred = {node: sorted(G_directed.predecessors(node)) for node in D}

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


def augmented_edge_parking(cell, disconnected_side):
    """Parking terms on the strengthened LHS of paper constraints (44)/(45)."""
    side = set(disconnected_side)
    p0_terms = [
        anchor
        for anchor in P0_sets.get(cell, [])
        if N0[anchor] and set(N0[anchor]).issubset(side)
    ]
    p90_terms = [
        anchor
        for anchor in P90_sets.get(cell, [])
        if N90[anchor] and set(N90[anchor]).issubset(side)
    ]
    return p0_terms, p90_terms


# ---------------------------------------------------------------------------
# Gurobi model
# ---------------------------------------------------------------------------
model = gp.Model("one_way_BnC_final")

x0 = model.addVars(sorted(P0), vtype=GRB.BINARY, name="x0")
x90 = model.addVars(sorted(P90), vtype=GRB.BINARY, name="x90")
y = model.addVars(sorted(D), vtype=GRB.BINARY, name="y")
z = model.addVars(A, vtype=GRB.BINARY, name="z")


def z_var(u, v):
    return z[u[0], u[1], v[0], v[1]]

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

# Direction variables can only connect active drive fields, constraints (24),(25).
model.addConstrs((z_var(u, v) <= y[u] for u, v in ARC_PAIRS), name="z_tail_active")
model.addConstrs((z_var(u, v) <= y[v] for u, v in ARC_PAIRS), name="z_head_active")

# At most one direction on each undirected grid link, constraint (26).
seen_pairs = set()
for u, v in ARC_PAIRS:
    pair = frozenset((u, v))
    reverse_key = (v[0], v[1], u[0], u[1])
    if pair in seen_pairs or reverse_key not in z:
        continue
    seen_pairs.add(pair)
    model.addConstr(z_var(u, v) + z_var(v, u) <= 1, name=f"oneway_{u}_{v}")

# Mandatory entrance, exit, and existing drive fields.
model.addConstr(y[entry_anchor] == 1, name="fixed_entrance")
model.addConstr(y[exit_anchor] == 1, name="fixed_exit")
for drive_anchor in Q:
    if drive_anchor in D:
        model.addConstr(y[drive_anchor] == 1, name=f"fixed_drive_{drive_anchor}")

# Dead-end prevention using y variables, paper constraints (40),(41).
for node in sorted(D):
    if node in {entry_anchor, exit_anchor}:
        continue
    neighbours = sorted(G_undirected.neighbors(node))
    if len(neighbours) == 1:
        model.addConstr(y[node] == 0, name=f"dead_end_single_{node}")
    elif len(neighbours) > 1:
        model.addConstr(
            gp.quicksum(y[n] for n in neighbours) >= 2 * y[node],
            name=f"dead_end_drive_{node}",
        )

# Incoming/outgoing directed valid inequalities, paper constraints (42),(43)
# written in the natural travel direction: entrance -> drives -> exit.
for node in sorted(D):
    if node != entry_anchor:
        model.addConstr(
            gp.quicksum(z_var(p, node) for p in pred[node]) >= y[node],
            name=f"incoming_{node}",
        )
    if node != exit_anchor:
        model.addConstr(
            gp.quicksum(z_var(node, s) for s in succ[node]) >= y[node],
            name=f"outgoing_{node}",
        )

# Bidirectional hop inequalities with respect to the entrance, as used by the
# paper for the one-way Branch-and-Cut model.
for node in sorted(D):
    if node == entry_anchor or not nx.has_path(G_undirected, node, entry_anchor):
        continue
    distance_to_entry = nx.shortest_path_length(G_undirected, node, entry_anchor)
    max_distance = min(MAX_HOP_DISTANCE, max(0, distance_to_entry - 1))
    for hop_distance in range(1, max_distance + 1):
        initial_separator = exact_hop_ring(G_undirected, node, hop_distance)
        far_side, separator = vertex_partition_from_separator(
            G_undirected, entry_anchor, initial_separator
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

entry_distances = nx.single_source_shortest_path_length(G_undirected, entry_anchor)
max_entry_distance = max(entry_distances.values(), default=0)
for hop_distance in range(1, min(MAX_HOP_DISTANCE, max_entry_distance - 1) + 1):
    initial_separator = {
        node for node, distance in entry_distances.items() if distance == hop_distance
    }
    for far_side, separator in reverse_hop_partitions(
        G_undirected, entry_anchor, initial_separator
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
# Branch-and-Cut callback: minimum directed edge-cut separation (44),(45)
# ---------------------------------------------------------------------------
def lazy_one_way_connectivity(cb_model, where):
    if where != GRB.Callback.MIPSOL:
        return

    active = {
        node for node in cb_model._D if cb_model.cbGetSolution(cb_model._y[node]) > 0.5
    }
    selected_arcs = {
        (u, v)
        for u, v in cb_model._ARC_PAIRS
        if cb_model.cbGetSolution(
            cb_model._z[u[0], u[1], v[0], v[1]]
        ) > 0.5
    }

    incumbent = nx.DiGraph()
    incumbent.add_nodes_from(active)
    incumbent.add_edges_from(
        (u, v) for u, v in selected_arcs if u in active and v in active
    )

    reachable, can_reach_exit, bad_from_entry, bad_to_exit = reachability_check(
        incumbent,
        cb_model._entry_anchor,
        cb_model._exit_anchor,
        active,
    )

    # Entrance -> all active drive fields.  The cut arcs point from the
    # entrance-side partition to the disconnected partition.
    if bad_from_entry:
        cut_arcs, _, disconnected_side = minimum_directed_edge_cut(
            cb_model._G_directed,
            reachable,
            bad_from_entry,
            selected_arcs,
        )
        for node in sorted(bad_from_entry):
            p0_aug, p90_aug = augmented_edge_parking(node, disconnected_side)
            signature = (
                "entry_edge",
                node,
                frozenset(cut_arcs),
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
            rhs = gp.quicksum(
                cb_model._z[u[0], u[1], v[0], v[1]] for u, v in cut_arcs
            )
            cb_model.cbLazy(lhs <= rhs)
            cb_model._entry_cut_count += 1

    # Every active drive field -> exit.  Here the disconnected partition is the
    # source side, and the separating arcs point toward the exit-side partition.
    if bad_to_exit:
        cut_arcs, disconnected_side, _ = minimum_directed_edge_cut(
            cb_model._G_directed,
            bad_to_exit,
            can_reach_exit,
            selected_arcs,
        )
        for node in sorted(bad_to_exit):
            p0_aug, p90_aug = augmented_edge_parking(node, disconnected_side)
            signature = (
                "exit_edge",
                node,
                frozenset(cut_arcs),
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
            rhs = gp.quicksum(
                cb_model._z[u[0], u[1], v[0], v[1]] for u, v in cut_arcs
            )
            cb_model.cbLazy(lhs <= rhs)
            cb_model._exit_cut_count += 1


model._x0 = x0
model._x90 = x90
model._y = y
model._z = z
model._D = D
model._ARC_PAIRS = ARC_PAIRS
model._G_directed = G_directed
model._entry_anchor = entry_anchor
model._exit_anchor = exit_anchor
model._cut_signatures = set()
model._entry_cut_count = 0
model._exit_cut_count = 0

model.Params.LazyConstraints = 1
model.optimize(lazy_one_way_connectivity)


# ---------------------------------------------------------------------------
# Output and visualization
# ---------------------------------------------------------------------------
if model.SolCount:
    selected_x0 = sorted(a for a in P0 if x0[a].X > 0.5)
    selected_x90 = sorted(a for a in P90 if x90[a].X > 0.5)
    selected_y = sorted(d for d in D if y[d].X > 0.5)
    selected_z = sorted(
        (u, v) for u, v in ARC_PAIRS if z_var(u, v).X > 0.5
    )

    print("Objective =", model.ObjVal)
    print("x0 =", selected_x0)
    print("x90 =", selected_x90)
    print("y =", selected_y)
    print("z =", selected_z)
    print("Lazy entrance cuts =", model._entry_cut_count)
    print("Lazy exit cuts =", model._exit_cut_count)
else:
    selected_x0 = []
    selected_x90 = []
    selected_y = []
    selected_z = []
    print("Model status:", model.Status)


def plot_one_way_solution():
    if not model.SolCount:
        return

    fig, ax = plt.subplots(figsize=(8, 8))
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
        ax.scatter(j + 0.5, rows - i - 0.5, s=50, color="black", zorder=5)

    for (i, j), (k, l) in selected_z:
        ax.arrow(
            j + 0.5,
            rows - i - 0.5,
            l - j,
            -(k - i),
            head_width=0.15,
            length_includes_head=True,
            color="red",
            zorder=4,
        )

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
        fontsize=11,
    )
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    plt.axis("off")
    plt.show()


plot_one_way_solution()
