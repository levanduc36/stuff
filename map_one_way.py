ROWS = 7
COLS = 7


L = [
    (i,j)
    for i in range(ROWS)
    for j in range(COLS)
]


# ==========================
# OBSTACLE (RED CELLS)
# ==========================

ob1 = [

    # row 0
    (0,0),
    (0,1),
    (0,2),
    (0,3),

    # row 1
    (1,0),
    (1,1),
    (1,2),
    (1,3),

    # row 2
    (2,0),
    (2,1),

    # row 3
    (3,0),
    (3,1),

    # row 4
    (4,0),
    (4,1),

    # row 5
    (5,0),

]


B = set(
    ob1
)


# ==========================
# ENTRANCE / EXIT
# ==========================

# purple cell
entrance = (0,6)

# white exit cell bottom-left
exit = (6,2)


# ==========================
# FIXED DRIVE CELLS (optional)
# ==========================

Q = set()