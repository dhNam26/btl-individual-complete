"""Giao diện chơi Tic-Tac-Toe / Gomoku 9x9 (5 quân thẳng hàng thì thắng)
dùng ĐÚNG code thuật toán trong thư mục `src/`.

Không viết lại thuật toán nào: mọi nước đi của máy đều gọi trực tiếp
    - src.algorithms.minimax.minimax_search      (Minimax thuần)
    - src.algorithms.minimax.alphabeta_search    (Alpha-Beta, có/không Transposition Table)
    - src.algorithms.mcts.mcts_search            (MCTS-UCT, UCB1-Tuned, PUCT)
trên trạng thái bàn cờ src.games.gomoku.GomokuState(size=9, win_length=5).

Chạy:
    python -m demo.tictactoe_9x9_gui
"""

from __future__ import annotations

import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algorithms.mcts import mcts_search
from src.algorithms.minimax import alphabeta_search, minimax_search
from src.games.gomoku import DIRECTIONS, GomokuState

# ---------------------------------------------------------------------------
# Cấu hình bàn cờ 9x9 (5 quân thẳng hàng)
# ---------------------------------------------------------------------------

BOARD_SIZE = 9
WIN_LENGTH = 5

ALGORITHMS = [
    "Minimax (thuần)",
    "Alpha-Beta",
    "Alpha-Beta + Transposition Table",
    "MCTS-UCT",
    "MCTS-UCB1-Tuned",
    "MCTS-PUCT",
]

MODES = [
    "Người (X) vs Máy (O)",
    "Máy (X) vs Người (O)",
    "Máy vs Máy",
    "Người vs Người",
]

ROLLOUTS = ["value_cutoff", "heuristic", "random"]

CELL = 56
MARGIN = 34
BOARD_PX = CELL * BOARD_SIZE + MARGIN * 2

COLOR_BG = "#1e222a"
COLOR_PANEL = "#282c34"
COLOR_BOARD = "#232730"
COLOR_TEXT = "#dcdfe4"
COLOR_X = "#e06c75"
COLOR_O = "#61afef"
COLOR_WIN = "#98c379"
COLOR_LAST = "#e5c07b"
COLOR_GRID = "#4b5263"


def _compact_score(v: float) -> str:
    if v >= 500_000:
        return "Thắng"
    if v <= -500_000:
        return "Thua"
    av = abs(v)
    if av >= 1_000:
        return f"{v / 1_000:+.0f}k"
    return f"{v:+.0f}"


def compute_ai_move(
    state: GomokuState,
    algo: str,
    params: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """Gọi đúng thuật toán trong src/ và trả về (move_idx, thông tin phân tích)."""
    me = state.current_player
    info: dict[str, Any] = {"algo": algo, "labels": {}, "strength": {}, "lines": []}

    if algo in ("Minimax (thuần)", "Alpha-Beta", "Alpha-Beta + Transposition Table"):
        depth = int(params["depth"])
        if algo == "Minimax (thuần)":
            res = minimax_search(state, depth=depth, use_move_ordering=False)
        else:
            res = alphabeta_search(
                state,
                depth=depth,
                use_move_ordering=True,
                use_tt=(algo == "Alpha-Beta + Transposition Table"),
            )
        move = res.best_move
        info["lines"].append(
            f"[{algo}] d={depth} | nút duyệt={res.nodes_visited:,} | "
            f"cắt tỉa={res.cutoffs:,} | TT hits={res.tt_hits:,} | {res.elapsed_ms:.1f} ms"
        )
        info["lines"].append(
            f"  -> chọn {state.format_move(move)}, giá trị = {res.best_value:.1f}"
        )

        # Sắp xếp top nước ứng viên để hiển thị gọn trên bàn 9x9
        sorted_vals = sorted(res.root_values, key=lambda kv: kv[1], reverse=True)
        v_max = max((v for _, v in sorted_vals), default=1.0)
        v_min = min((v for _, v in sorted_vals), default=0.0)
        span = max(v_max - v_min, 1.0)

        for rank, (m, v) in enumerate(sorted_vals[:12]):
            info["labels"][m] = _compact_score(v)
            info["strength"][m] = max(0.0, min(1.0, (v - v_min) / span))
            if rank < 8:
                info["lines"].append(
                    f"     {state.format_move(m):<8} v = {v:11.1f}  ({_compact_score(v)})"
                )
    else:
        variant = {
            "MCTS-UCT": "uct",
            "MCTS-UCB1-Tuned": "ucb1_tuned",
            "MCTS-PUCT": "puct",
        }[algo]
        res = mcts_search(
            state,
            iterations=int(params["iterations"]),
            exploration=float(params["c"]),
            uct_variant=variant,
            rollout_policy=params["rollout"],
            final_selection="robust",
            seed=params.get("seed"),
            max_rollout_steps=60,
            cutoff_steps=4,
        )
        move = res.best_move
        info["lines"].append(
            f"[{algo}] it={int(params['iterations'])} | c={float(params['c']):.2f} | "
            f"rollout={params['rollout']} | nút cây={res.tree_nodes:,} | {res.elapsed_ms:.1f} ms"
        )
        info["lines"].append(
            f"  -> chọn {state.format_move(move)} (Robust Child: N lớn nhất)"
        )
        info["lines"].append(f"     {'Ô':<8}{'W':>8}{'N':>6}{'W/N':>8}{'Điểm chọn':>11}")
        max_n = max((st.visits for st in res.root_stats), default=1) or 1
        for rank, st in enumerate(res.root_stats[:12]):
            info["labels"][st.move] = f"N={st.visits}\n{st.win_rate * 100:.0f}%"
            info["strength"][st.move] = st.visits / max_n
            if rank < 8:
                info["lines"].append(
                    f"     {state.format_move(st.move):<8}"
                    f"{st.wins:8.1f}{st.visits:6d}{st.win_rate:8.3f}{st.uct_score:11.3f}"
                )

    info["player"] = me
    return move, info


def winning_line(state: GomokuState) -> Optional[list[int]]:
    """Trả về danh sách các ô tạo thành chuỗi >= 5 quân thắng để vẽ vạch xanh."""
    w = state.winner()
    if w not in (1, -1):
        return None
    n = state.size
    k = state.win_length
    b = state.board
    starts = [state.last_move] if state.last_move is not None else [
        i for i, v in enumerate(b) if v == w
    ]
    for idx in starts:
        if idx is None or b[idx] != w:
            continue
        r0, c0 = divmod(idx, n)
        for dr, dc in DIRECTIONS:
            cells = [idx]
            r, c = r0 + dr, c0 + dc
            while 0 <= r < n and 0 <= c < n and b[r * n + c] == w:
                cells.append(r * n + c)
                r += dr
                c += dc
            r, c = r0 - dr, c0 - dc
            while 0 <= r < n and 0 <= c < n and b[r * n + c] == w:
                cells.insert(0, r * n + c)
                r -= dr
                c -= dc
            if len(cells) >= k:
                return cells
    return None


# ---------------------------------------------------------------------------
# Ứng dụng Tkinter 9x9
# ---------------------------------------------------------------------------

class TicTacToe9x9App:
    def __init__(self, root: tk.Tk, synchronous: bool = False) -> None:
        self.root = root
        self.synchronous = synchronous
        self.root.title("Tic-Tac-Toe 9x9 (5 quân thẳng hàng) — Minimax / Alpha-Beta / MCTS-UCT")
        self.root.configure(bg=COLOR_BG)

        self.mode = tk.StringVar(value=MODES[0])
        self.algo_x = tk.StringVar(value="Alpha-Beta + Transposition Table")
        self.algo_o = tk.StringVar(value="MCTS-PUCT")
        self.depth = tk.IntVar(value=2)
        self.iterations = tk.IntVar(value=600)
        self.c_value = tk.DoubleVar(value=1.41)
        self.rollout = tk.StringVar(value="value_cutoff")
        self.radius = tk.IntVar(value=2)
        self.show_analysis = tk.BooleanVar(value=True)
        self.ai_delay_ms = 250

        self.state = self._make_initial_state()
        self.history: list[GomokuState] = []
        self.analysis: dict[str, Any] = {}
        self.thinking = False
        self.generation = 0
        self.score = {"X": 0, "O": 0, "Hòa": 0}

        self._build_ui()
        self.new_game()

    def _make_initial_state(self) -> GomokuState:
        return GomokuState(
            size=BOARD_SIZE,
            win_length=WIN_LENGTH,
            candidate_radius=max(1, int(self.radius.get())),
        )

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        left = tk.Frame(self.root, bg=COLOR_BG, padx=12, pady=12)
        left.pack(side=tk.LEFT, fill=tk.Y)

        self.status = tk.Label(
            left, text="", font=("Segoe UI", 13, "bold"), bg=COLOR_BG, fg=COLOR_TEXT
        )
        self.status.pack(anchor="w", pady=(0, 8))

        self.canvas = tk.Canvas(
            left,
            width=BOARD_PX,
            height=BOARD_PX,
            bg=COLOR_BOARD,
            highlightthickness=1,
            highlightbackground="#3e4451",
        )
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_click)

        self.score_label = tk.Label(
            left, text="", font=("Segoe UI", 11), bg=COLOR_BG, fg=COLOR_TEXT
        )
        self.score_label.pack(anchor="w", pady=(8, 0))

        btns = tk.Frame(left, bg=COLOR_BG)
        btns.pack(anchor="w", pady=8)
        for text, cmd in (
            ("Ván mới", self.new_game),
            ("Đi lại", self.undo),
            ("Xóa tỉ số", self.reset_score),
        ):
            tk.Button(
                btns,
                text=text,
                command=cmd,
                width=11,
                font=("Segoe UI", 10, "bold"),
                bg="#3e4451",
                fg=COLOR_TEXT,
                activebackground="#4b5263",
                relief=tk.FLAT,
            ).pack(side=tk.LEFT, padx=(0, 6))

        right = tk.Frame(self.root, bg=COLOR_PANEL, padx=12, pady=12)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        def row(label: str, widget_factory) -> None:
            fr = tk.Frame(right, bg=COLOR_PANEL)
            fr.pack(fill=tk.X, pady=3)
            tk.Label(
                fr,
                text=label,
                width=20,
                anchor="w",
                bg=COLOR_PANEL,
                fg=COLOR_TEXT,
                font=("Segoe UI", 10),
            ).pack(side=tk.LEFT)
            widget_factory(fr).pack(side=tk.LEFT, fill=tk.X, expand=True)

        row("Chế độ chơi:", lambda p: ttk.Combobox(p, textvariable=self.mode, values=MODES, state="readonly"))
        row("Thuật toán máy X:", lambda p: ttk.Combobox(p, textvariable=self.algo_x, values=ALGORITHMS, state="readonly"))
        row("Thuật toán máy O:", lambda p: ttk.Combobox(p, textvariable=self.algo_o, values=ALGORITHMS, state="readonly"))
        row("Độ sâu (Minimax/AB):", lambda p: tk.Spinbox(p, from_=1, to=4, textvariable=self.depth, width=6))
        row("Iterations (MCTS):", lambda p: tk.Spinbox(p, from_=50, to=5000, increment=100, textvariable=self.iterations, width=8))
        row("Hằng số c (MCTS):", lambda p: tk.Spinbox(p, from_=0.0, to=5.0, increment=0.1, format="%.2f", textvariable=self.c_value, width=6))
        row("Rollout (MCTS):", lambda p: ttk.Combobox(p, textvariable=self.rollout, values=ROLLOUTS, state="readonly"))
        row("Bán kính ứng viên r:", lambda p: tk.Spinbox(p, from_=1, to=3, textvariable=self.radius, width=6))

        tk.Checkbutton(
            right,
            text="Hiện phân tích top ô ứng viên trên bàn cờ (v hoặc N, W/N)",
            variable=self.show_analysis,
            command=self.draw,
            bg=COLOR_PANEL,
            fg=COLOR_TEXT,
            selectcolor=COLOR_BG,
            activebackground=COLOR_PANEL,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(6, 4))

        tk.Label(
            right,
            text="Nhật ký thuật toán (luật 9x9 — 5 quân liên tiếp thắng):",
            bg=COLOR_PANEL,
            fg="#e5c07b",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(6, 2))

        self.log = tk.Text(
            right,
            width=66,
            height=24,
            bg=COLOR_BG,
            fg=COLOR_TEXT,
            font=("Consolas", 9),
            relief=tk.FLAT,
            wrap=tk.NONE,
        )
        self.log.pack(fill=tk.BOTH, expand=True)

    def write_log(self, text: str) -> None:
        self.log.insert(tk.END, text + "\n")
        self.log.see(tk.END)

    # --------------------------------------------------------------- Logic
    def is_ai(self, player: int) -> bool:
        mode = self.mode.get()
        if mode == "Máy vs Máy":
            return True
        if mode == "Người vs Người":
            return False
        if mode == "Người (X) vs Máy (O)":
            return player == -1
        return player == 1

    def algo_for(self, player: int) -> str:
        return self.algo_x.get() if player == 1 else self.algo_o.get()

    def params(self) -> dict[str, Any]:
        return {
            "depth": self.depth.get(),
            "iterations": self.iterations.get(),
            "c": self.c_value.get(),
            "rollout": self.rollout.get(),
            "seed": None,
        }

    def new_game(self) -> None:
        self.generation += 1
        self.thinking = False
        self.state = self._make_initial_state()
        self.history = []
        self.analysis = {}
        self.log.delete("1.0", tk.END)
        self.write_log(
            f"=== Ván mới 9x9 (5 quân) | {self.mode.get()} | "
            f"X: {self.algo_x.get()} | O: {self.algo_o.get()} ==="
        )
        self.refresh()
        self.maybe_ai_turn()

    def reset_score(self) -> None:
        self.score = {"X": 0, "O": 0, "Hòa": 0}
        self.refresh()

    def undo(self) -> None:
        if self.thinking or not self.history:
            return
        self.generation += 1
        self.state = self.history.pop()
        while self.history and self.is_ai(self.state.current_player):
            self.state = self.history.pop()
        self.analysis = {}
        self.write_log("<< Đi lại")
        self.refresh()
        self.maybe_ai_turn()

    def play(self, move: int, who: str) -> None:
        self.history.append(self.state)
        name = "X" if self.state.current_player == 1 else "O"
        self.state = self.state.apply_move(move)
        self.write_log(f"{who} ({name}) đánh {self.state.format_move(move)}")
        if self.state.is_terminal():
            w = self.state.winner()
            key = "Hòa" if w == 0 else ("X" if w == 1 else "O")
            self.score[key] += 1
            self.write_log("*** KẾT QUẢ: " + ("HÒA ***" if w == 0 else f"{key} THẮNG (5 quân) ***"))
        self.refresh()
        self.maybe_ai_turn()

    def on_click(self, event: tk.Event) -> None:
        if self.thinking or self.state.is_terminal() or self.is_ai(self.state.current_player):
            return
        c = (event.x - MARGIN) // CELL
        r = (event.y - MARGIN) // CELL
        if not (0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE):
            return
        move = r * BOARD_SIZE + c
        # Cho phép người chơi đánh vào BẤT KỲ ô trống nào trên bàn 9x9
        if self.state.board[move] != 0:
            return
        self.analysis = {}
        self.play(move, "Người")

    def maybe_ai_turn(self) -> None:
        if self.state.is_terminal() or not self.is_ai(self.state.current_player):
            return
        self.thinking = True
        self.refresh()
        gen = self.generation
        state = self.state
        algo = self.algo_for(state.current_player)
        params = self.params()

        if self.synchronous:
            move, info = compute_ai_move(state, algo, params)
            self.apply_ai_result(gen, move, info)
            return

        def worker() -> None:
            move, info = compute_ai_move(state, algo, params)
            self.root.after(0, lambda: self.apply_ai_result(gen, move, info))

        delay = self.ai_delay_ms if self.mode.get() == "Máy vs Máy" else 40
        self.root.after(delay, lambda: threading.Thread(target=worker, daemon=True).start())

    def apply_ai_result(self, gen: int, move: int, info: dict[str, Any]) -> None:
        if gen != self.generation:
            return
        self.thinking = False
        self.analysis = info
        for line in info["lines"]:
            self.write_log(line)
        self.play(move, f"Máy[{info['algo']}]")

    # ------------------------------------------------------------- Drawing
    def refresh(self) -> None:
        self.draw()
        s = self.state
        if s.is_terminal():
            w = s.winner()
            text, color = ("Hòa!", "#e5c07b") if w == 0 else (f"{'X' if w == 1 else 'O'} thắng (5 quân)!", COLOR_WIN)
        else:
            name = "X" if s.current_player == 1 else "O"
            if self.thinking:
                text, color = f"Máy ({name}) đang suy nghĩ... [{self.algo_for(s.current_player)}]", "#e5c07b"
            elif self.is_ai(s.current_player):
                text, color = f"Lượt máy ({name})", COLOR_TEXT
            else:
                text, color = f"Lượt của bạn ({name}) — bấm vào ô trống (5 quân thắng)", COLOR_TEXT
        self.status.config(text=text, fg=color)
        self.score_label.config(
            text=f"Tỉ số —  X: {self.score['X']}   O: {self.score['O']}   Hòa: {self.score['Hòa']}   |   Nước đi: {s.moves_played}"
        )

    def draw(self) -> None:
        cv = self.canvas
        cv.delete("all")
        labels = self.analysis.get("labels", {}) if self.show_analysis.get() else {}
        strength = self.analysis.get("strength", {}) if self.show_analysis.get() else {}

        # Chỉ số hàng / cột (0..8)
        for i in range(BOARD_SIZE):
            p = MARGIN + i * CELL + CELL // 2
            cv.create_text(p, MARGIN // 2, text=str(i), fill="#7f848e", font=("Consolas", 9, "bold"))
            cv.create_text(MARGIN // 2, p, text=str(i), fill="#7f848e", font=("Consolas", 9, "bold"))

        # Nền từng ô + màu heatmap phân tích AI + đánh dấu nước vừa đi
        for idx in range(BOARD_SIZE * BOARD_SIZE):
            r, c = divmod(idx, BOARD_SIZE)
            x0, y0 = MARGIN + c * CELL, MARGIN + r * CELL
            if idx == self.state.last_move:
                cv.create_rectangle(
                    x0 + 2, y0 + 2, x0 + CELL - 2, y0 + CELL - 2,
                    fill="#383428", outline=COLOR_LAST, width=2,
                )
            elif idx in strength and self.state.board[idx] == 0:
                g = int(42 + 88 * strength[idx])
                cv.create_rectangle(
                    x0 + 2, y0 + 2, x0 + CELL - 2, y0 + CELL - 2,
                    fill=f"#{36:02x}{g:02x}{56:02x}", outline="",
                )

        # Lưới 9x9
        end = MARGIN + BOARD_SIZE * CELL
        for i in range(BOARD_SIZE + 1):
            p = MARGIN + i * CELL
            w = 2 if i in (0, BOARD_SIZE) else 1
            col = "#abb2bf" if i in (0, BOARD_SIZE) else COLOR_GRID
            cv.create_line(p, MARGIN, p, end, fill=col, width=w)
            cv.create_line(MARGIN, p, end, p, fill=col, width=w)

        # Chấm sao ở tâm bàn (4,4) khi còn trống
        center_idx = 4 * BOARD_SIZE + 4
        if self.state.board[center_idx] == 0 and center_idx not in labels:
            cx = MARGIN + 4 * CELL + CELL // 2
            cv.create_oval(cx - 3, cx - 3, cx + 3, cx + 3, fill="#5c6370", outline="")

        # Quân X, O và nhãn phân tích AI trên ô trống
        for idx, v in enumerate(self.state.board):
            r, c = divmod(idx, BOARD_SIZE)
            cx = MARGIN + c * CELL + CELL // 2
            cy = MARGIN + r * CELL + CELL // 2
            if v == 1:
                d = 16
                cv.create_line(cx - d, cy - d, cx + d, cy + d, fill=COLOR_X, width=4.5, capstyle=tk.ROUND)
                cv.create_line(cx + d, cy - d, cx - d, cy + d, fill=COLOR_X, width=4.5, capstyle=tk.ROUND)
            elif v == -1:
                d = 17
                cv.create_oval(cx - d, cy - d, cx + d, cy + d, outline=COLOR_O, width=4.5)
            elif idx in labels:
                cv.create_text(
                    cx, cy, text=labels[idx], fill="#e5e5e5",
                    font=("Consolas", 8, "bold"), justify=tk.CENTER,
                )

        # Vạch xanh nối chuỗi 5 quân thắng
        line = winning_line(self.state)
        if line:
            ra, ca = divmod(line[0], BOARD_SIZE)
            rb, cb = divmod(line[-1], BOARD_SIZE)
            cv.create_line(
                MARGIN + ca * CELL + CELL // 2,
                MARGIN + ra * CELL + CELL // 2,
                MARGIN + cb * CELL + CELL // 2,
                MARGIN + rb * CELL + CELL // 2,
                fill=COLOR_WIN,
                width=5,
                capstyle=tk.ROUND,
            )


def main() -> None:
    root = tk.Tk()
    TicTacToe9x9App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
