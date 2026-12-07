# ==============================================================================
# INTEGRATED REVISED CHATTERJEE SOLVER — DYNAMIC INPUTS (GOOGLE COLAB READY)
# ==============================================================================
# - Zero hardcoded payoff matrices: supports BOTH
#     1) Dynamic Colonel Blotto payoff matrix from (guerrillas, police, battlefields)
#     2) Dynamic user-entered payoff matrix (row-by-row OR copy-pasted m x n)
# - Performs IEDS (Iterated Elimination of Weakly Dominated Strategies)
# - Solves Row strategy via Revised Chatterjee Simplex Kernel (skips final
#   tableau B^{-1} update, final dual multipliers, and final column pricing loop)
# - Assigns uniform probability (1/n) to undominated Column strategies (EPA)
# - Warms up Numba JIT at definition time so timing reflects ONLY pure
#   real-time solve execution (via time.perf_counter)
# - Compares side-by-side against debtoru_solver on the exact same payoff matrix
#   when OpenSpiel & CVXOPT are installed
# ==============================================================================

import ast
import time
import textwrap
from itertools import product
import numpy as np

# ------------------------------------------------------------------------------
# 0. DEPENDENCY HANDLING & JIT ACCELERATION
# ------------------------------------------------------------------------------
try:
    from numba import njit
    NUMBA_AVAILABLE = True
except Exception:
    def njit(*args, **kwargs):
        def dec(fn):
            return fn
        return dec
    NUMBA_AVAILABLE = False

# Optional: import OpenSpiel & CVXOPT if installed for side-by-side verification
OPENSPIEL_AVAILABLE = False
try:
    import pyspiel
    from open_spiel.python.algorithms import lp_solver
    from open_spiel.python.algorithms.lp_solver import LinearProgram
    import cvxopt
    cvxopt.solvers.options["show_progress"] = False
    OPENSPIEL_AVAILABLE = True
except Exception:
    pass


# ------------------------------------------------------------------------------
# 1. DYNAMIC PAYOFF MATRIX BUILDERS (COLONEL BLOTTO & CUSTOM USER INPUT)
# ------------------------------------------------------------------------------
def generate_strategies(num_agents, num_arsenals):
    """
    Generate all unique descending allocations (canonical form) of num_agents
    across num_arsenals. Sorted in reverse lexicographical order.
    """
    strategies = set()
    for combo in product(range(num_agents + 1), repeat=num_arsenals):
        if sum(combo) == num_agents:
            strategies.add(tuple(sorted(combo, reverse=True)))
    return sorted(strategies, reverse=True)


def compute_payoff_matrix(num_guerrillas, num_police, num_arsenals):
    g_strategies = generate_strategies(num_guerrillas, num_arsenals)
    p_strategies = generate_strategies(num_police, num_arsenals)
    print("\nRow Player (Guerrilla) Allocation:\n", textwrap.fill(str(g_strategies), width=100))
    print("\nColumn Player (Police) Allocation:\n", textwrap.fill(str(p_strategies), width=100))

    num_g = len(g_strategies)
    num_p = len(p_strategies)
    payoff_matrix = np.zeros((num_g, num_p), dtype=np.float64)

    for i, g_strat in enumerate(g_strategies):
        for j, p_strat in enumerate(p_strategies):
            comparisons = [(g, p) for g in g_strat for p in p_strat]
            win_count = sum(1 for g, p in comparisons if g > p)
            payoff = round(win_count / num_arsenals, 2)
            if payoff > 1.0:
                payoff = 1.0
            payoff_matrix[i, j] = payoff

    return payoff_matrix


def read_custom_payoff_matrix():
    """
    Dynamically reads an arbitrary m x n payoff matrix row-by-row from user input.
    """
    num_rows = int(input("Enter number of row strategies (m): "))
    num_cols = int(input("Enter number of column strategies (n): "))
    matrix = np.zeros((num_rows, num_cols), dtype=np.float64)
    print(f"Enter each of the {num_rows} rows ({num_cols} space- or comma-separated numbers per row):")
    for r in range(num_rows):
        while True:
            raw = input(f"  Row {r + 1}: ").replace(",", " ").split()
            if len(raw) == num_cols:
                matrix[r, :] = [float(val) for val in raw]
                break
            print(f"    Please enter exactly {num_cols} numbers.")
    return matrix


def _parse_pasted_matrix(text):
    """
    Parses a copy-pasted payoff matrix from Python/NumPy lists, semicolon-separated
    rows, or multi-line tabular text (space/comma/tab separated).
    """
    s = text.strip()
    if not s:
        raise ValueError("Empty matrix input.")

    # Handle pasted np.array([[...]], ...) wrapper by extracting outer [...]
    if "array(" in s and "[" in s and "]" in s:
        s = s[s.index("["):s.rindex("]") + 1]

    # Try Python nested list literal first (e.g., [[0.74, 0.42], [0.48, 0.66]])
    if s.startswith("["):
        parsed = ast.literal_eval(s)
        arr = np.array(parsed, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("Pasted list must be a non-empty 2D matrix.")
        return arr

    # Normalize semicolon-separated rows or multi-line rows
    if ";" in s:
        raw_rows = [row.strip() for row in s.split(";") if row.strip()]
    else:
        raw_rows = [row.strip() for row in s.splitlines() if row.strip()]

    rows = []
    for row in raw_rows:
        cleaned = row.replace("[", " ").replace("]", " ").replace(",", " ")
        vals = [float(tok) for tok in cleaned.split()]
        if vals:
            rows.append(vals)

    if not rows:
        raise ValueError("Could not parse any numeric rows from pasted matrix.")

    num_cols = len(rows[0])
    if any(len(r) != num_cols for r in rows):
        raise ValueError("All pasted rows must have the exact same number of columns.")

    return np.array(rows, dtype=np.float64)


def paste_custom_payoff_matrix():
    """
    Reads a copy-pasted payoff matrix in one of several convenient formats:
      1. Single-line Python/NumPy list: [[0.74, 0.42], [0.48, 0.66], [0.52, 0.78]]
      2. Semicolon-separated rows:      0.74 0.42; 0.48 0.66; 0.52 0.78
      3. Multi-line paste (rows on separate lines, then blank Enter to finish)
    """
    print("\nCopy-paste your payoff matrix below.")
    print("Supported formats:")
    print("  - Single-line list      : [[0.74, 0.42], [0.48, 0.66], [0.52, 0.78]]")
    print("  - Semicolon rows        : 0.74 0.42; 0.48 0.66; 0.52 0.78")
    print("  - Multi-line table/list : paste rows, then press Enter on a blank line")

    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break

        stripped = line.strip()
        if not stripped:
            if lines:
                break
            continue

        lines.append(line)
        joined = "\n".join(lines).strip()

        # Auto-complete immediately on single-line semicolon or balanced bracket paste
        if ";" in stripped and not stripped.startswith("["):
            break
        if "[" in joined and joined.count("[") == joined.count("]") and joined.count("]") >= 2:
            break

    return _parse_pasted_matrix("\n".join(lines))


# ------------------------------------------------------------------------------
# 2. ITERATED ELIMINATION OF WEAKLY DOMINATED STRATEGIES (IEDS)
# ------------------------------------------------------------------------------
def extract_row_payoff_matrix(game):
    return np.array(game.row_utilities())


def weakly_dominated_rows(matrix):
    keep = [1] * matrix.shape[0]
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[0]):
            if i == j:
                continue
            if np.all(matrix[i, :] <= matrix[j, :]) and np.any(matrix[i, :] < matrix[j, :]):
                keep[i] = 0
                break
    return keep


def weakly_dominated_columns(matrix):
    keep = [1] * matrix.shape[1]
    for j in range(matrix.shape[1]):
        for k in range(matrix.shape[1]):
            if j == k:
                continue
            if np.all(matrix[:, j] >= matrix[:, k]) and np.any(matrix[:, j] > matrix[:, k]):
                keep[j] = 0
                break
    return keep


def ieds_zero_sum_weak_flags(matrix):
    """
    Iterated Elimination of Weakly Dominated Strategies (IEDS) for 2-player zero-sum games.
    Returns reduced_matrix, row_flag, col_flag.
    """
    A = matrix.copy()
    orig_rows, orig_cols = matrix.shape
    row_flag = [1] * orig_rows
    col_flag = [1] * orig_cols

    active_rows = list(range(orig_rows))
    active_cols = list(range(orig_cols))

    changed = True
    while changed:
        changed = False

        # Eliminate weakly dominated rows
        current_matrix = A[np.ix_(active_rows, active_cols)]
        row_keep = weakly_dominated_rows(current_matrix)
        if sum(row_keep) < len(row_keep):
            new_active_rows = [r for r, keep in zip(active_rows, row_keep) if keep == 1]
            for r in active_rows:
                if r not in new_active_rows:
                    row_flag[r] = 0
            active_rows = new_active_rows
            changed = True

        # Eliminate weakly dominated columns
        current_matrix = A[np.ix_(active_rows, active_cols)]
        col_keep = weakly_dominated_columns(current_matrix)
        if sum(col_keep) < len(col_keep):
            new_active_cols = [c for c, keep in zip(active_cols, col_keep) if keep == 1]
            for c in active_cols:
                if c not in new_active_cols:
                    col_flag[c] = 0
            active_cols = new_active_cols
            changed = True

    reduced_matrix = A[np.ix_(active_rows, active_cols)]
    return reduced_matrix, row_flag, col_flag


def compute_column_player_value(p0_sol, p1_sol, payoff_matrix):
    p0 = np.array(p0_sol).reshape(-1, 1)
    p1 = np.array(p1_sol).reshape(1, -1)
    return float(np.sum(p0 * payoff_matrix * p1))


def expand_strategy(short_strategy, flag):
    full_strategy = np.zeros(len(flag), dtype=np.float64)
    idx = 0
    for i, keep in enumerate(flag):
        if keep == 1:
            full_strategy[i] = short_strategy[idx]
            idx += 1
    return full_strategy


# ------------------------------------------------------------------------------
# 3. NUMBA JIT REVISED CHATTERJEE SIMPLEX KERNEL
# ------------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _chatterjee_simplex_kernel(A_work, tol=1e-8, max_iter=25000):
    m, n = A_work.shape
    A_T = np.empty((n, m), dtype=np.float64)
    for r in range(n):
        for c in range(m):
            A_T[r, c] = A_work[c, r]

    B_inv = np.eye(n, dtype=np.float64)
    x_B = np.ones(n, dtype=np.float64)

    basis = np.empty(n, dtype=np.int64)
    for r in range(n):
        basis[r] = m + n + r

    c_obj = np.zeros(m + n, dtype=np.float64)
    for i in range(m):
        c_obj[i] = -1.0

    c_B_M = np.full(n, -1.0, dtype=np.float64)
    c_B_const = np.zeros(n, dtype=np.float64)

    pi_M = np.empty(n, dtype=np.float64)
    pi_const = np.empty(n, dtype=np.float64)
    pi_cand = np.empty(n, dtype=np.float64)
    d_col = np.empty(n, dtype=np.float64)

    iterations = 0
    while iterations < max_iter:
        iterations += 1

        # Dual pricing vector: pi = c_B * B_inv
        for c in range(n):
            sm = 0.0
            sc = 0.0
            for r in range(n):
                b_val = B_inv[r, c]
                sm += c_B_M[r] * b_val
                sc += c_B_const[r] * b_val
            pi_M[c] = sm
            pi_const[c] = sc

        # Find entering variable
        entering_col = -1
        best_m = 0.0
        best_surplus = 2
        best_c = 0.0
        entering_c_raw = 0.0

        for j in range(m):
            m_val = 0.0
            c_val = -c_obj[j]
            for r in range(n):
                a_rj = A_T[r, j]
                m_val += pi_M[r] * a_rj
                c_val += pi_const[r] * a_rj

            if m_val < -tol or (abs(m_val) <= tol and c_val < -tol):
                m_round = round(m_val * 1e8) / 1e8
                c_round = round(c_val * 1e8) / 1e8
                if entering_col == -1 or (
                    (m_round < best_m)
                    or (m_round == best_m and 0 < best_surplus)
                    or (m_round == best_m and best_surplus == 0 and c_round < best_c)
                ):
                    entering_col = j
                    best_m = m_round
                    best_surplus = 0
                    best_c = c_round
                    entering_c_raw = c_val

        for r in range(n):
            m_val = -pi_M[r]
            c_val = -pi_const[r]
            if m_val < -tol or (abs(m_val) <= tol and c_val < -tol):
                m_round = round(m_val * 1e8) / 1e8
                c_round = round(c_val * 1e8) / 1e8
                if entering_col == -1 or (
                    (m_round < best_m)
                    or (m_round == best_m and 1 < best_surplus)
                    or (m_round == best_m and best_surplus == 1 and c_round < best_c)
                ):
                    entering_col = m + r
                    best_m = m_round
                    best_surplus = 1
                    best_c = c_round
                    entering_c_raw = c_val

        if entering_col == -1:
            break

        # Compute direction column: d = B_inv * a_j
        if entering_col < m:
            for r in range(n):
                s = 0.0
                for k in range(n):
                    s += B_inv[r, k] * A_T[k, entering_col]
                d_col[r] = s
        else:
            s_idx = entering_col - m
            for r in range(n):
                d_col[r] = -B_inv[r, s_idx]

        # Minimum ratio test
        pivot_row = -1
        min_ratio = 1e300
        for r in range(n):
            if d_col[r] > tol:
                ratio = x_B[r] / d_col[r]
                if ratio < min_ratio:
                    min_ratio = ratio
                    pivot_row = r

        if pivot_row == -1:
            break

        # Update basis tracker
        basis[pivot_row] = entering_col
        c_B_M[pivot_row] = 0.0
        c_B_const[pivot_row] = c_obj[entering_col]

        # Check if all artificial variables are eliminated
        all_art_gone = True
        for r in range(n):
            if basis[r] >= m + n:
                all_art_gone = False
                break

        # ======================================================================
        # CHATTERJEE SHORTCUT: EARLY EXIT ON CANDIDATE PRIMAL + DUAL OPTIMALITY
        # Evaluates candidate x_cand and rank-1 dual vector pi_cand in O(n)
        # without updating B^{-1}, x_B, or running the final simplex iteration:
        # 1. Skips rank-1 basis inverse update B^{-1} for the final tableau
        # 2. Skips final iteration's full c_B^T B^{-1} matrix-vector product
        # 3. Ensures non-basic rows in tall matrices (m > n) cannot beat V
        # ======================================================================
        if all_art_gone:
            piv_val = d_col[pivot_row]
            step = x_B[pivot_row] / piv_val
            x_cand = np.empty(n, dtype=np.float64)
            feasible = True
            for r in range(n):
                val = step if r == pivot_row else (x_B[r] - d_col[r] * step)
                if val < -tol:
                    feasible = False
                    break
                x_cand[r] = val

            if feasible:
                delta = entering_c_raw / piv_val
                for c in range(n):
                    pi_cand[c] = pi_const[c] - delta * B_inv[pivot_row, c]

                dual_opt = True
                for j in range(m):
                    rc = -c_obj[j]
                    for r in range(n):
                        rc += pi_cand[r] * A_T[r, j]
                    if rc < -tol:
                        dual_opt = False
                        break

                if dual_opt:
                    for r in range(n):
                        if -pi_cand[r] < -tol:
                            dual_opt = False
                            break

                if dual_opt:
                    z_val = 0.0
                    for r in range(n):
                        z_val -= c_B_const[r] * x_cand[r]

                    if z_val > tol:
                        x_sol = np.zeros(m, dtype=np.float64)
                        for r in range(n):
                            v_idx = basis[r]
                            if v_idx < m:
                                x_sol[v_idx] = max(0.0, x_cand[r])

                        v_shifted = 1.0 / z_val
                        p_row = v_shifted * x_sol
                        p_sum = np.sum(p_row)
                        if p_sum > tol:
                            for i in range(m):
                                p_row[i] /= p_sum
                        return v_shifted, p_row, iterations

        # Pivot update (only performed if early exit condition was not met)
        piv_val = d_col[pivot_row]
        inv_piv = 1.0 / piv_val
        x_B[pivot_row] *= inv_piv
        for c in range(n):
            B_inv[pivot_row, c] *= inv_piv

        for r in range(n):
            if r != pivot_row:
                factor = d_col[r]
                if abs(factor) > 0.0:
                    x_B[r] -= factor * x_B[pivot_row]
                    for c in range(n):
                        B_inv[r, c] -= factor * B_inv[pivot_row, c]

    # Fallback if standard convergence reached
    z_val = 0.0
    for r in range(n):
        z_val -= c_B_const[r] * x_B[r]

    x_sol = np.zeros(m, dtype=np.float64)
    for r in range(n):
        v_idx = basis[r]
        if v_idx < m:
            x_sol[v_idx] = max(0.0, x_B[r])

    v_shifted = 1.0 / z_val
    p_row = v_shifted * x_sol
    p_sum = np.sum(p_row)
    if p_sum > tol:
        p_row /= p_sum
    return v_shifted, p_row, iterations


# ------------------------------------------------------------------------------
# 4. JIT WARMUP: EXCLUDE COMPILATION OVERHEAD FROM REALTIME EXECUTION
# ------------------------------------------------------------------------------
if NUMBA_AVAILABLE:
    _warmup_matrix = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    _ = _chatterjee_simplex_kernel(_warmup_matrix)


# ------------------------------------------------------------------------------
# 5. REVISED CHATTERJEE SOLVER WRAPPER
# ------------------------------------------------------------------------------
def solve_with_chatterjee_solver(reduced_matrix, row_flag, dominance_mask):
    """
    Solves the zero-sum matrix using Chatterjee's algorithm:
    - Deduplicates identical payoff rows so Simplex solves minimal unique rows
      and distributes probability equally across equivalent rows
    - Primal simplex shortcut for row player (skips final tableau update)
    - Direct uniform probability 1/n for undominated columns (EPA)
    """
    num_undom_rows = sum(row_flag)
    num_undom_cols = sum(dominance_mask)

    if num_undom_cols == 0 or num_undom_rows == 0:
        raise ValueError("All strategies were eliminated in IEDS.")

    # Pure real-time execution timing with high-resolution perf_counter
    start_time = time.perf_counter()

    # Group identical rows in reduced_matrix
    row_groups = {}
    unique_indices = []
    for i in range(reduced_matrix.shape[0]):
        key = tuple(np.round(reduced_matrix[i], 12))
        if key not in row_groups:
            row_groups[key] = [i]
            unique_indices.append(i)
        else:
            row_groups[key].append(i)

    U = reduced_matrix[unique_indices]
    min_val = np.min(U)
    shift = abs(min_val) + 1.0 if min_val <= 0.0 else 0.0
    A_work = U + shift

    v_shifted, p_unique, iters = _chatterjee_simplex_kernel(A_work)
    v_row_exact = v_shifted - shift

    # Split probability equally across identical rows (matches symmetric LP interior)
    p_row_short = np.zeros(reduced_matrix.shape[0], dtype=np.float64)
    for g_idx, u_idx in enumerate(unique_indices):
        key = tuple(np.round(reduced_matrix[u_idx], 12))
        indices = row_groups[key]
        share = p_unique[g_idx] / len(indices)
        for idx in indices:
            p_row_short[idx] = share

    # Column equal probability assignment (EPA)
    p_col_short = np.full(num_undom_cols, 1.0 / num_undom_cols, dtype=np.float64)
    v_col_exact = compute_column_player_value(p_row_short, p_col_short, reduced_matrix)

    p_row_full = expand_strategy(p_row_short, row_flag)
    p_col_full = expand_strategy(p_col_short, dominance_mask)
    elapsed = time.perf_counter() - start_time

    return p_row_full, p_col_full, v_row_exact, v_col_exact, iters, elapsed


# ------------------------------------------------------------------------------
# 6. OPTIONAL BASELINE: DEBTORU SOLVER (OPENSPIEL / CVXOPT) FOR VERIFICATION
# ------------------------------------------------------------------------------
def solve_with_debtoru_solver(game, row_flag, dominance_mask):
    if not OPENSPIEL_AVAILABLE:
        return None, None, None, None, None

    num_rows = game.num_rows()
    num_cols = game.num_cols()

    OBJ_MAX = getattr(lp_solver, 'OBJ_MAX', getattr(lp_solver.ObjectiveType, 'OBJ_MAX', None))
    CONS_TYPE_GEQ = getattr(lp_solver, 'CONS_TYPE_GEQ', getattr(lp_solver.ConstraintType, 'CONS_TYPE_GEQ', None))
    CONS_TYPE_EQ = getattr(lp_solver, 'CONS_TYPE_EQ', getattr(lp_solver.ConstraintType, 'CONS_TYPE_EQ', None))

    start_time = time.perf_counter()
    lp0 = LinearProgram(OBJ_MAX)
    for r in range(num_rows):
        lp0.add_or_reuse_variable(r, lb=0)
    lp0.add_or_reuse_variable(num_rows)
    lp0.set_obj_coeff(num_rows, 1.0)

    for c in range(num_cols):
        lp0.add_or_reuse_constraint(c, CONS_TYPE_GEQ)
        for r in range(num_rows):
            lp0.set_cons_coeff(c, r, game.player_utility(0, r, c))
        lp0.set_cons_coeff(c, num_rows, -1.0)

    lp0.add_or_reuse_constraint(num_cols + 1, CONS_TYPE_EQ)
    lp0.set_cons_rhs(num_cols + 1, 1.0)
    for r in range(num_rows):
        lp0.set_cons_coeff(num_cols + 1, r, 1.0)

    try:
        sol = lp0.solve(solver='CVXOPT')
    except Exception:
        sol = lp0.solve()
    p0_sol = sol[:-1]
    p0_sol_val = sol[-1]

    matrix = extract_row_payoff_matrix(game)
    num_undominated = sum(dominance_mask)
    p1_sol = np.full(num_cols, 1.0 / num_undominated, dtype=np.float64)

    p1_sol_val = compute_column_player_value(p0_sol, p1_sol, matrix)
    p0_sol_full = expand_strategy(p0_sol, row_flag)
    p1_sol_full = expand_strategy(p1_sol, dominance_mask)
    elapsed = time.perf_counter() - start_time

    return p0_sol_full, p1_sol_full, p0_sol_val, p1_sol_val, elapsed


# ------------------------------------------------------------------------------
# 7. UNIFIED ZERO-SUM & COLONEL BLOTTO SOLVER DRIVER
# ------------------------------------------------------------------------------
def solve_and_display(payoff_matrix, label="Zero-Sum Game"):
    """
    Runs IEDS and solves the given payoff_matrix with both the Revised
    Chatterjee Solver and (if installed) debtoru_solver on the exact same matrix.
    """
    print(f"\nPayoff Matrix for {label} (shape {payoff_matrix.shape}):")
    print(payoff_matrix)

    reduced_matrix, row_flag, dominance_mask = ieds_zero_sum_weak_flags(payoff_matrix)
    print(f"\nReduced Matrix Shape after IEDS: {reduced_matrix.shape}")
    print("Row Mask   :", row_flag)
    print("Column Mask:", dominance_mask)

    # Solve using Revised Chatterjee Solver
    row_strategy, col_strategy, game_value_r, game_value_c, iters, elapsed_chat = (
        solve_with_chatterjee_solver(reduced_matrix, row_flag, dominance_mask)
    )

    print("\n" + "=" * 70)
    print("NASH EQUILIBRIUM — REVISED CHATTERJEE SOLVER")
    print("=" * 70)
    formatted_row_strategy = [f"{float(x):.3f}" for x in row_strategy]
    print("\nRow Player Strategy:\n", textwrap.fill(str(formatted_row_strategy), width=100))

    formatted_col_strategy = [f"{float(x):.3f}" for x in col_strategy]
    print("\nColumn Player Strategy:\n", textwrap.fill(str(formatted_col_strategy), width=100))

    print(f"\nValue of the Game (Row Player Maximin): {game_value_r:.6f} (rounded: {round(game_value_r, 3)})")
    print(f"Value of the Game (With Uniform Col)  : {game_value_c:.6f} (rounded: {round(game_value_c, 3)})")
    print(f"Simplex Iterations                    : {iters}")
    print(f"Execution time of chatterjee_solver   : {elapsed_chat:.6f} seconds ({elapsed_chat*1000:.4f} ms)")

    # Side-by-side comparison with debtoru_solver if OpenSpiel is installed
    if OPENSPIEL_AVAILABLE:
        row_utilities = reduced_matrix.tolist()
        col_utilities = [[-cell for cell in row] for row in row_utilities]
        game = pyspiel.create_matrix_game(row_utilities, col_utilities)
        r_d, c_d, vr_d, vc_d, elapsed_debtoru = solve_with_debtoru_solver(
            game, row_flag, dominance_mask
        )

        print("\n" + "=" * 70)
        print("NASH EQUILIBRIUM — DEBTORU SOLVER (SAME PAYOFF MATRIX)")
        print("=" * 70)
        formatted_r_d = [f"{float(x):.3f}" for x in r_d]
        print("\nRow Player Strategy:\n", textwrap.fill(str(formatted_r_d), width=100))

        formatted_c_d = [f"{float(x):.3f}" for x in c_d]
        print("\nColumn Player Strategy:\n", textwrap.fill(str(formatted_c_d), width=100))

        print(f"\nValue of the Game (Row Player Maximin): {vr_d:.6f} (rounded: {round(vr_d, 3)})")
        print(f"Value of the Game (With Uniform Col)  : {vc_d:.6f} (rounded: {round(vc_d, 3)})")
        print(f"Execution time of debtoru_solver      : {elapsed_debtoru:.6f} seconds ({elapsed_debtoru*1000:.4f} ms)")

        print("\n" + "-" * 70)
        print("VERIFICATION SUMMARY")
        print("-" * 70)
        print(f"Game Values Match        : {np.isclose(vr_d, game_value_r, atol=1e-5) and np.isclose(vc_d, game_value_c, atol=1e-5)}")
        print(f"Row Strategies Match     : {np.allclose(r_d, row_strategy, atol=1e-3)}")
        print(f"Column Strategies Match  : {np.allclose(c_d, col_strategy, atol=1e-5)}")
        print(f"Speedup Factor           : {elapsed_debtoru / max(elapsed_chat, 1e-9):.1f}x FASTER")


if __name__ == "__main__":
    print("Select input mode:")
    print("  1 - Colonel Blotto Game (enter guerrillas, policemen, battlefields)")
    print("  2 - Zero-Sum Payoff Matrix — Enter each row individually")
    print("  3 - Zero-Sum Payoff Matrix — Copy-paste entire payoff matrix")
    mode = input("Enter choice (1, 2, or 3): ").strip()

    if mode == "1":
        num_guerrillas = int(input("Enter the number of guerrillas (row): "))
        num_police = int(input("Enter the number of police (column): "))
        num_arsenals = int(input("Enter the number of arsenals (battlefield): "))
        payoff_matrix = compute_payoff_matrix(num_guerrillas, num_police, num_arsenals)
        solve_and_display(payoff_matrix, label=f"{num_guerrillas} Guerrillas vs {num_police} Police ({num_arsenals} Battlefields)")
    elif mode == "2":
        payoff_matrix = read_custom_payoff_matrix()
        solve_and_display(payoff_matrix, label="Custom User Payoff Matrix (Row-by-Row)")
    elif mode == "3":
        payoff_matrix = paste_custom_payoff_matrix()
        solve_and_display(payoff_matrix, label="Custom User Payoff Matrix (Copy-Pasted)")
    else:
        raise ValueError("Invalid selection. Please enter 1, 2, or 3.")