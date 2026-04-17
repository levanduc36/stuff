import gurobipy as gp
from gurobipy import GRB

#sets
L = [(i, j) for i in range(14) for j in range(14)]

ob1 = [(i,j) for i in range(12) for j in range(1)]
ob2 = [(i,j) for i in range(10) for j in range(1,2)]
ob3 = [(i,j) for i in range(8) for j in range(2,3)]
ob4 = [(i,j) for i in range(4) for j in range(3,7)]
ob5 = [(9,3)]

B = ob1 + ob2 + ob3 + ob4 + ob5

Q = set()

P0 = set()
for i in range(14):
    for j in range(14):
        cells = [(i, j), (i, j + 1)]
        if j + 1 < 14 and all(c not in B for c in cells):
            P0.add((i, j))

P90 = set()
for i in range(14):
    for j in range(14):
        cells = [(i, j), (i + 1, j)]
        if i + 1 < 14 and all(c not in B for c in cells):
            P90.add((i, j))

D = set()
for i in range(14):
    for j in range(14):
        cells = [(i, j), (i, j + 1), (i + 1, j), (i + 1, j + 1)]
        if i + 1 < 14 and j + 1 < 14 and all(c not in B for c in cells):
            D.add((i, j))

#parameters
entrance = (0,12)
w = 1
l = 2
delta = 2

def parking0_cells(a):
    i, j = a
    return {(i, j), (i, j + 1)}

def parking90_cells(a):
    i, j = a
    return {(i, j), (i + 1, j)}

def drive_cells(a):
    i, j = a
    return {(i, j), (i, j + 1), (i + 1, j), (i + 1, j + 1)}


P0_sets = {(i, j): [] for (i, j) in L if (i, j) not in B}
P90_sets = {(i, j): [] for (i, j) in L if (i, j) not in B}
D_sets = {(i, j): [] for (i, j) in L if (i, j) not in B}

for a in P0:
    for cell in parking0_cells(a):
        if cell in P0_sets:
            P0_sets[cell].append(a)

for a in P90:
    for cell in parking90_cells(a):
        if cell in P90_sets:
            P90_sets[cell].append(a)

for a in D:
    for cell in drive_cells(a):
        if cell in D_sets:
            D_sets[cell].append(a)

def in_grid(cell):
    i, j = cell
    return 0 <= i < 14 and 0 <= j < 14

N0 = {}
for a in P0:
    i, j = a

    access_cells = set()

    # phía trên stall ngang
    for c in [(i - 1, j), (i - 1, j + 1)]:
        if in_grid(c) and c not in B:
            access_cells.add(c)

    # phía dưới stall ngang
    for c in [(i + 1, j), (i + 1, j + 1)]:
        if in_grid(c) and c not in B:
            access_cells.add(c)

    nbrs = []
    for d in D:
        if len(drive_cells(d) & access_cells) > 0:
            nbrs.append(d)

    N0[a] = nbrs


N90 = {}
for a in P90:
    i, j = a

    access_cells = set()

    # bên trái stall dọc
    for c in [(i, j - 1), (i + 1, j - 1)]:
        if in_grid(c) and c not in B:
            access_cells.add(c)

    # bên phải stall dọc
    for c in [(i, j + 1), (i + 1, j + 1)]:
        if in_grid(c) and c not in B:
            access_cells.add(c)

    nbrs = []
    for d in D:
        if len(drive_cells(d) & access_cells) > 0:
            nbrs.append(d)

    N90[a] = nbrs


succ = {}
for d in D:
    i, j = d
    nbrs = []
    for nd in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]:
        if nd in D:
            nbrs.append(nd)
    succ[d] = nbrs

pred = {d: [] for d in D}
for d in D:
    for nd in succ[d]:
        pred[nd].append(d)

A = [(i, j, k, l) for (i, j) in D for (k, l) in succ[(i, j)]]

M = len(D) - 1

#model
test = gp.Model("test")

x0 = test.addVars(P0, vtype = GRB.BINARY, name = "x0")
x90 = test.addVars(P90, vtype = GRB.BINARY, name = "x90")
y = test.addVars(D, vtype = GRB.BINARY, name = "y")
f = test.addVars(A, vtype = GRB.CONTINUOUS, name = "f")

test.setObjective(gp.quicksum(x0[a] for a in P0) + gp.quicksum(x90[a] for a in P90), GRB.MAXIMIZE)

for cell in L:
    if cell in B:
        continue
    for d in D_sets[cell]:
        test.addConstr(
            y[d]
            + gp.quicksum(x0[a] for a in P0_sets[cell])
            + gp.quicksum(x90[a] for a in P90_sets[cell])
            <= 1
        )

test.addConstrs(
    (x0[a] <= gp.quicksum(y[d] for d in N0[a]) for a in P0),
    name="access0"
)

test.addConstrs(
    (x90[a] <= gp.quicksum(y[d] for d in N90[a]) for a in P90),
    name="access90"
)

for d in D:
    if d == entrance:
        continue
    i, j = d
    test.addConstr(
        gp.quicksum(f[i, j, k, l] for (k, l) in succ[d])
        - gp.quicksum(f[k, l, i, j] for (k, l) in pred[d])
        == y[d]
    )

p, q = entrance
test.addConstr(
    gp.quicksum(f[i, j, p, q] for (i, j) in pred[entrance])
    == gp.quicksum(y[d] for d in D) - 1
)

test.addConstrs(
    (f[i, j, k, l] <= M * y[i, j] for (i, j, k, l) in A),
    name="flow_tail"
)

test.addConstrs(
    (f[i, j, k, l] <= M * y[k, l] for (i, j, k, l) in A),
    name="flow_head"
)

for d in Q | {entrance}:
    test.addConstr(y[d] == 1)

test.write("debug_model.lp")

test.optimize()

if test.Status == GRB.OPTIMAL:
    print("Objective =", test.ObjVal)
    print("x0 =", sorted([a for a in P0 if x0[a].X > 0.5]))
    print("x90 =", sorted([a for a in P90 if x90[a].X > 0.5]))
    print("y =", sorted([d for d in D if y[d].X > 0.5]))
else:
    print("Model status:", test.Status)