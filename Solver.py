import copy
import numpy as np
import os

assignment_ctr = 0  # for backtracking

# Examples for multiple Sudoku

def clear():
    os.system("cls" if os.name == "nt" else "clear")

def clear_console():
    print("\033[H\033[J", end="")

def print_sudoku(sudoku):
    for i in range(9):
        if i % 3 == 0 and i != 0:
            print("-" * 21)
        for j in range(9):
            if j % 3 == 0 and j != 0:
                print("|", end=" ")
            print(sudoku[i][j] if sudoku[i][j] != 0 else ".", end=" ")
        print()

def constraints(sudoku, row, col, value):
    """
    The function enforces the standard Sudoku constraints:
    - the value must not already appear in the same row
    - the value must not already appear in the same column
    - the value must not already appear in the corresponding 3x3 subgrid

    Parameters:
        sudoku (list[list[int]]): 9x9 Sudoku grid, where 0 represents an empty cell
        row (int): row index (0–8)
        col (int): column index (0–8)
        value (int): value to test (1–9)

    Returns:
        bool: True if the value can be legally placed at (row, col), False otherwise
    """
    # check that `value` does not already appear in the given row
    if value in sudoku[row]:
        return False
    # check that `value` does not already appear in the given column
    if value in [sudoku[i][col] for i in range(9)]:
        return False
    # compute the top-left coordinates of the corresponding 3x3 subgrid
    top = row - (row % 3)
    left = col - (col % 3)
    # check that `value` does not already appear in the 3x3 subgrid
    for i in range(3):
        if value in sudoku[top+i][left:left+3]:
            return False
    # return True if all checks pass, otherwise False
    return True

def check_if_full(sudoku):
    complete = True
    for i in range(9):
        if 0 in sudoku[i]:
            complete = False
    return complete

def compute_next_cell(row, col):
    next_cell = (row, col)
    if next_cell[0] <= 8 and next_cell[1] < 8:
        next_cell = (next_cell[0], next_cell[1]+1)
    elif next_cell[0] <= 8 and next_cell[1] == 8:
        next_cell = (next_cell[0]+1, 0)
    return next_cell

def solve_sudoko_bt(sudoku, constraints, row=0, col=0):
    """
    Depth-first backtracking Sudoku solver.

    - Mutates `sudoku` in-place.
    - Uses `constraints(sudoku, row, col, value)` only for *empty* cells.
    - Returns True if solved, otherwise False.

    Required by tests:
    - global variable `assignment_ctr` exists and is incremented on each assignment.
    """
    global assignment_ctr

    # check termination condition (all rows processed -> solved)
    if check_if_full(sudoku):
        return True

    if assignment_ctr == 0:
        col = -1

    # compute coordinates of the next cell (row, col order)
    row, col = compute_next_cell(row, col)
    # if current cell is already filled
    if sudoku[row][col] != 0:
        return solve_sudoko_bt(sudoku, constraints, row, col)
    else:
        # check constraints for the current empty cell
        for num in range(1,10):
            if constraints(sudoku, row, col, num):
                sudoku[row][col] = num
                assignment_ctr += 1
                if solve_sudoko_bt(sudoku, constraints, row, col):
                    return True
                else:
                    sudoku[row][col] = 0
                    assignment_ctr -= 1
                    continue

    # if no value fits, return False (dead end)
    return False

def init_domains(sudoku):
    """
    Initializes the domain for each Sudoku cell.

    - Returns a 9x9 array `domains`, where each entry is a list of possible values.
    - For empty cells (value 0), the domain contains all values 1–9 that satisfy
      `constraints(sudoku, row, col, value)` in the current state.
    - For filled cells, the domain is a singleton list containing the fixed value.
    - Does NOT mutate `sudoku`.
    """
    domains = np.empty((9, 9), dtype=object)
    for r in range(9):
        for c in range(9):
            if sudoku[r][c] == 0:
                domains[r][c] = [
                    n for n in range(1, 10)
                    if constraints(sudoku, r, c, n)
                ]
            else:
                domains[r][c] = [sudoku[r][c]]
    return domains

def select_unassigned_variable(sudoku, domains):
    """
    Selects the next unassigned cell using the MRV heuristic
    (Minimum Remaining Values).

    - Scans all empty cells (sudoku[r][c] == 0).
    - Chooses the cell with the smallest domain size.
    - Returns a tuple (row, col).
    - Returns None if all cells are assigned (Sudoku solved).
    """
    # initialize variables to track the best cell and smallest domain
    best_cell = None
    possible_domains = {}
    # iterate over all cells
    for i in range(9):
        for j in range(9):
            if sudoku[i][j] == 0:
                possible_domains[(i, j)] = domains[i][j]
    # consider only unassigned cells (value 0 in sudoku)
    # update the best cell if a smaller domain is found
    if possible_domains:
        best_cell = min(possible_domains, key=lambda x: len(possible_domains[x]))
    # return the selected cell (row, col) or None
    return best_cell

def remove_from_row(domains, value, row, col):
    for i in range(9):
        if value in domains[row][i] and i != col:
            domains[row][i].remove(value)

def remove_from_col(domains, value, row, col):
    for i in range(9):
        if value in domains[i][col] and i != row:
            domains[i][col].remove(value)

def remove_from_grid(domains, value, row, col):
    top = row - (row % 3)
    left = col - (col % 3)
    for i in range(3):
        for j in range(3):
            if value in domains[top+i][left+j] and top+i != row and left+j != col:
                domains[top+i][left+j].remove(value)

def check_domain_empty(domains):
    for i in range(9):
        for j in range(9):
            if len(domains[i][j]) == 0:
                return True
    return False

def forward_checking(sudoku, domains, row, col, value):
    """
    Forward Checking propagation step.

    - Works on a deep copy of `domains` (no global side effects).
    - Assumes that `value` is assigned to cell (row, col).
    - Removes `value` from the domains of all neighboring cells
      (same row, same column, same 3x3 block).
    - If any neighbor domain becomes empty, returns None (dead end).
    - Otherwise returns the reduced domains.
    """
    # create a deep copy of the domains
    c_domains = copy.deepcopy(domains)
    # fix the domain of (row, col) to [value]
    c_domains[row][col] = list([value])
    # remove value from domains of all cells in the same row
    remove_from_row(c_domains, value, row, col)
    # remove value from domains of all cells in the same column
    remove_from_col(c_domains, value, row, col)
    # remove value from domains of all cells in the same 3x3 block
    remove_from_grid(c_domains, value, row, col)
    # if any domain becomes empty, return None
    if check_domain_empty(c_domains):
        return None
    # otherwise return the updated domains
    return c_domains

def solve_sudoku_fc(sudoku, domains):
    """
    Depth-first backtracking Sudoku solver with Forward Checking.

    - Mutates `sudoku` in-place.
    - Uses MRV to select the next unassigned variable.
    - Uses `constraints(sudoku, row, col, value)` for local consistency checks.
    - Applies Forward Checking after each assignment to detect dead ends early.
    - Returns True if the Sudoku is solved, otherwise False.
    """

    global assignment_ctr

    pos = select_unassigned_variable(sudoku, domains)
    if pos is None:
        print_sudoku(sudoku)
        return True  # done

    row, col = pos

    for value in domains[row][col]:
        if constraints(sudoku, row, col, value):
            sudoku[row][col] = value
            assignment_ctr += 1
            new_domains = forward_checking(
                sudoku, domains, row, col, value
            )

            if new_domains is not None:
                if solve_sudoku_fc(sudoku, new_domains):
                    return True
            sudoku[row][col] = 0  # Backtracking

    return False

