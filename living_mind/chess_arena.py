from __future__ import annotations

import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any, Optional

import chess
import chess.engine

from .brain import LivingBrain
from .config import BASE_DIR, DATA_DIR, LOBES_DIR
from .gpu_lease import OneModelGPULease

CHESS_FACTORY_DIR = BASE_DIR / "data_factory" / "chess"
STOCKFISH_BIN = shutil.which("stockfish") or "/opt/homebrew/bin/stockfish"


def cp_to_win_pct(cp: Optional[int], mate: Optional[int] = None) -> float:
    """Lichess empirical Win% logistic curve (0..100). Strictly better than uncapped raw centipawns!"""
    if mate is not None:
        return 100.0 if mate > 0 else 0.0
    if cp is None:
        return 50.0
    cp_clamped = max(-3000, min(3000, cp))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp_clamped)) - 1.0)


def win_delta_to_accuracy(delta_win: float) -> float:
    """Lichess exact Move Accuracy formula (0..100) from Win% drop."""
    acc = 103.1668 * math.exp(-0.04354 * max(0.0, delta_win)) - 3.1669
    return max(0.0, min(100.0, acc))


def render_labeled_ascii_board(board: chess.Board) -> str:
    rows = []
    for rank in range(7, -1, -1):
        cells = []
        for file_idx in range(8):
            sq = chess.square(file_idx, rank)
            piece = board.piece_at(sq)
            cells.append(piece.symbol() if piece else ".")
        rows.append(f"{rank + 1} | " + " ".join(cells))
    rows.append("    a b c d e f g h")
    return "\n".join(rows)


def material_summary(board: chess.Board) -> str:
    vals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    w = sum(len(board.pieces(pt, chess.WHITE)) * v for pt, v in vals.items())
    b = sum(len(board.pieces(pt, chess.BLACK)) * v for pt, v in vals.items())
    diff = w - b
    sign = "+" if diff > 0 else ""
    return f"White {w} vs Black {b} (balance {sign}{diff})"


def format_chess_prompt(board: chess.Board, last_moves_san: Optional[list[str]] = None) -> str:
    """
    2025-2026 Optimal 4-Part Hybrid Chess Representation:
      1. Labeled 8x8 ASCII board (2D file/rank/diagonal visibility)
      2. FEN + Side to Move + Castling + Material + Recent SAN moves
      3. Explicit Legal Moves list (UCI + SAN pairs -> ~0% illegal moves!)
      4. Structured CCT (Checks-Captures-Threats) Thinking-ON instruction -> <move>uci</move>
    """
    side = "White" if board.turn == chess.WHITE else "Black"
    legal_pairs = []
    for mv in board.legal_moves:
        legal_pairs.append(f"{mv.uci()} ({board.san(mv)})")
    recent = ", ".join(last_moves_san[-6:]) if last_moves_san else "opening / start"
    return (
        f"BOARD (uppercase=White, lowercase=Black):\n{render_labeled_ascii_board(board)}\n\n"
        f"FEN: {board.fen()}\n"
        f"Side to move: {side} | Material: {material_summary(board)} | Recent plies: {recent}\n"
        f"Legal moves (UCI (SAN)): {', '.join(legal_pairs)}\n\n"
        f"Use the Grandmaster CCT checklist concisely:\n"
        f"1) Check opponent's immediate threats / undefended pieces.\n"
        f"2) Compare top 2-3 forcing candidates (Checks, Captures, Threats, or best positional move).\n"
        f"3) Verify your chosen move does NOT hang a piece or allow a tactical refutation.\n"
        f"End your response with the exact UCI move inside <move>...</move> (e.g. <move>e2e4</move>)."
    )


CHESS_PLAYER_SYSTEM = (
    "You are a disciplined Grandmaster chess player. Think clearly and concisely using Checks-Captures-Threats, "
    "verify there are no 1-move blunders, and ALWAYS end with exactly one legal UCI move in <move>uci</move> tags."
)

CHESS_CRITIC_SYSTEM = (
    "You are an adversarial Grandmaster Chess Blunder Critic (Stockfish Mindset).\n"
    "Given a position and a candidate move, assume the opponent plays the sharpest refutation "
    "(check, capture, fork, pin, skewer, back-rank mate, or hanging piece).\n"
    "ALWAYS output strictly:\n"
    "<refutation>1-2 sentence concrete tactical check of opponent's sharpest reply</refutation>\n"
    "<verdict>APPROVE or VETO_BLUNDER</verdict>\n"
    "<alt_move>best_legal_uci_move</alt_move>"
)


def extract_uci_move(raw_text: str, board: chess.Board) -> Optional[chess.Move]:
    legal_ucis = {m.uci(): m for m in board.legal_moves}
    # 1) Explicit <move>uci</move>
    m = re.search(r"<move>\s*([a-h][1-8][a-h][1-8][qrbn]?)\s*</move>", raw_text, re.IGNORECASE)
    if m and m.group(1).lower() in legal_ucis:
        return legal_ucis[m.group(1).lower()]
    # 2) Last valid UCI token in text
    matches = re.findall(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b", raw_text.lower())
    for tok in reversed(matches):
        if tok in legal_ucis:
            return legal_ucis[tok]
    # 3) Fallback: try SAN inside <move>...</move>
    m2 = re.search(r"<move>\s*([^\s<]+)\s*</move>", raw_text)
    if m2:
        try:
            mv = board.parse_san(m2.group(1).strip())
            if mv in board.legal_moves:
                return mv
        except Exception:
            pass
    return None


def analyze_move_stockfish(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    played_move: Optional[chess.Move],
    depth: int = 12,
) -> dict[str, Any]:
    """Compute exact Stockfish optimal move, PV refutation, Lichess Win% drop, and Move Accuracy."""
    turn = board.turn
    info_best = engine.analyse(board, chess.engine.Limit(depth=depth))
    score_best = info_best["score"].pov(turn)
    best_pv = info_best.get("pv", [])
    best_move = best_pv[0] if best_pv else next(iter(board.legal_moves))
    best_win = cp_to_win_pct(score_best.score(), score_best.mate())

    if played_move is None or played_move not in board.legal_moves:
        return {
            "legal": False,
            "best_uci": best_move.uci(),
            "best_san": board.san(best_move),
            "best_win_pct": round(best_win, 2),
            "played_win_pct": 0.0,
            "delta_win": 100.0,
            "accuracy": 0.0,
            "is_blunder": True,
            "refutation_san": "",
        }

    if played_move == best_move:
        return {
            "legal": True,
            "best_uci": best_move.uci(),
            "best_san": board.san(best_move),
            "best_win_pct": round(best_win, 2),
            "played_win_pct": round(best_win, 2),
            "delta_win": 0.0,
            "accuracy": 100.0,
            "is_blunder": False,
            "refutation_san": "",
        }

    b2 = board.copy()
    b2.push(played_move)
    if b2.is_checkmate():
        played_win = 100.0
        ref_san = ""
    else:
        info_after = engine.analyse(b2, chess.engine.Limit(depth=depth))
        score_after = info_after["score"].pov(turn)
        played_win = cp_to_win_pct(score_after.score(), score_after.mate())
        ref_pv = info_after.get("pv", [])
        ref_san = b2.san(ref_pv[0]) if ref_pv else ""

    delta_w = max(0.0, best_win - played_win)
    acc = win_delta_to_accuracy(delta_w)
    return {
        "legal": True,
        "best_uci": best_move.uci(),
        "best_san": board.san(best_move),
        "best_win_pct": round(best_win, 2),
        "played_win_pct": round(played_win, 2),
        "delta_win": round(delta_w, 2),
        "accuracy": round(acc, 1),
        "is_blunder": delta_w > 18.0,
        "refutation_san": ref_san,
    }


class ChessArena:
    """
    Living Mind Critical Thinking Branch — Chess Mastery + Stockfish Blunder RLVR + 9ms Chess Critic Shield.
    """

    def __init__(self, brain: LivingBrain):
        self.brain = brain
        self.gpu_lease = OneModelGPULease()

    def _choose_move(
        self,
        board: chess.Board,
        last_moves_san: list[str],
        *,
        lobe_weights: dict[str, float],
        use_critic_shield: bool = False,
        critic_lobe: str = "chess_critic",
        enable_thinking: bool = True,
        max_tokens: int = 380,
    ) -> dict[str, Any]:
        prompt = format_chess_prompt(board, last_moves_san)
        out = self.brain.generate_text(
            messages=[
                {"role": "system", "content": CHESS_PLAYER_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            lobe_weights=lobe_weights,
            max_tokens=max_tokens,
            temp=0.15,
            enable_thinking=enable_thinking,
            strip_thinking=False,
            max_think_tokens=(200 if enable_thinking else None),
        )
        mv = extract_uci_move(out["text"], board)
        critic_used = False
        critic_vetoed = False

        if use_critic_shield and mv is not None and (LOBES_DIR / critic_lobe / "adapters" / "adapters.safetensors").exists():
            critic_used = True
            c_prompt = (
                f"{prompt}\n\nPROPOSED CANDIDATE MOVE: {mv.uci()} ({board.san(mv)})\n"
                f"Does {mv.uci()} blunder material or mate? Check opponent's sharpest reply."
            )
            c_out = self.brain.generate_text(
                messages=[
                    {"role": "system", "content": CHESS_CRITIC_SYSTEM},
                    {"role": "user", "content": c_prompt},
                ],
                lobe_weights={critic_lobe: 1.0},
                max_tokens=200,
                temp=0.05,
                enable_thinking=False,
                strip_thinking=False,
            )
            if "VETO_BLUNDER" in c_out["text"].upper():
                alt = re.search(r"<alt_move>\s*([a-h][1-8][a-h][1-8][qrbn]?)\s*</alt_move>", c_out["text"], re.IGNORECASE)
                if alt:
                    try:
                        alt_mv = chess.Move.from_uci(alt.group(1).lower())
                        if alt_mv in board.legal_moves and alt_mv != mv:
                            mv = alt_mv
                            critic_vetoed = True
                    except Exception:
                        pass

        return {
            "move": mv,
            "raw_text": out["text"],
            "tok_per_s": out["tok_per_s"],
            "critic_used": critic_used,
            "critic_vetoed": critic_vetoed,
        }

    def evaluate_puzzles(
        self,
        puzzles: list[dict[str, Any]],
        *,
        lobe_weights: dict[str, float],
        use_critic_shield: bool = False,
        enable_thinking: bool = True,
        harvest_blunders_to: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Evaluate on Lichess puzzles (1st tactical move after opponent's setup ply) with Stockfish Win% ground truth!"""
        engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_BIN)
        solved = 0
        legal = 0
        blunders = 0
        accs = []
        harvested = []
        try:
            with self.gpu_lease.acquire("chess_puzzle_eval", self.brain.model_id):
                for idx, pz in enumerate(puzzles):
                    b = chess.Board(pz["fen"])
                    setup_uci = pz["moves"][0]
                    target_uci = pz["moves"][1]
                    setup_mv = chess.Move.from_uci(setup_uci)
                    last_san = [b.san(setup_mv)]
                    b.push(setup_mv)

                    res = self._choose_move(
                        b, last_san,
                        lobe_weights=lobe_weights,
                        use_critic_shield=use_critic_shield,
                        enable_thinking=enable_thinking,
                    )
                    mv = res["move"]
                    sf = analyze_move_stockfish(engine, b, mv, depth=12)
                    if sf["legal"]:
                        legal += 1
                    is_exact = (mv is not None and mv.uci() == target_uci) or sf["delta_win"] <= 2.5
                    if is_exact:
                        solved += 1
                    if sf["is_blunder"]:
                        blunders += 1
                    accs.append(sf["accuracy"])

                    # Surprise-Gated Harvesting: ONLY save misses & blunders!
                    if harvest_blunders_to is not None and not is_exact:
                        target_mv = chess.Move.from_uci(target_uci)
                        target_san = b.san(target_mv) if target_mv in b.legal_moves else sf["best_san"]
                        best_uci = target_uci if target_mv in b.legal_moves else sf["best_uci"]
                        themes = ", ".join(pz.get("themes", [])[:3]) or "tactical win"
                        chosen_text = (
                            f"<think>\n"
                            f"1) Threats & motif check: look for {themes} and forcing moves.\n"
                            f"2) Comparing candidates: {best_uci} ({target_san}) wins decisively, whereas "
                            f"{mv.uci() if mv else 'an illegal move'} drops {sf['delta_win']:.1f}% win chance"
                            f"{(' allowing ' + sf['refutation_san']) if sf['refutation_san'] else ''}.\n"
                            f"3) {best_uci} ({target_san}) is sound and tactical.\n"
                            f"</think>\n<move>{best_uci}</move>"
                        )
                        harvested.append(
                            {
                                "puzzle_id": pz["id"],
                                "rating": pz["rating"],
                                "themes": pz.get("themes", []),
                                "prompt": format_chess_prompt(b, last_san),
                                "chosen": chosen_text,
                                "rejected": res["raw_text"],
                                "best_uci": best_uci,
                                "played_uci": mv.uci() if mv else "ILLEGAL",
                                "delta_win": sf["delta_win"],
                                "refutation_san": sf["refutation_san"],
                            }
                        )
                    elif harvest_blunders_to is not None and is_exact and sf["delta_win"] <= 1.5:
                        # Also tag clean APPROVE examples for balanced Chess Critic calibration!
                        harvested.append(
                            {
                                "puzzle_id": pz["id"],
                                "rating": pz["rating"],
                                "clean_approve": True,
                                "prompt": format_chess_prompt(b, last_san),
                                "played_uci": mv.uci() if mv else "",
                                "played_san": b.san(mv) if mv else "",
                                "delta_win": sf["delta_win"],
                            }
                        )
        finally:
            engine.quit()

        if harvest_blunders_to is not None and harvested:
            harvest_blunders_to.parent.mkdir(parents=True, exist_ok=True)
            with harvest_blunders_to.open("w", encoding="utf-8") as f:
                for row in harvested:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        n = max(len(puzzles), 1)
        return {
            "count": len(puzzles),
            "solved": solved,
            "solve_pct": round(100.0 * solved / n, 1),
            "legal_pct": round(100.0 * legal / n, 1),
            "blunder_pct": round(100.0 * blunders / n, 1),
            "mean_accuracy": round(sum(accs) / n, 1),
            "harvested_rows": len(harvested),
        }

    def play_stockfish_match(
        self,
        *,
        num_games: int = 4,
        max_plies: int = 40,
        stockfish_nodes: int = 800,
        lobe_weights: dict[str, float],
        use_critic_shield: bool = False,
        enable_thinking: bool = True,
    ) -> dict[str, Any]:
        """Play calibrated live games against Stockfish CPU (Skill Level 0, nodes=800 ~950-1150 Elo) with full Win% telemetry!"""
        engine_opp = chess.engine.SimpleEngine.popen_uci(STOCKFISH_BIN)
        engine_opp.configure({"Skill Level": 0})
        engine_eval = chess.engine.SimpleEngine.popen_uci(STOCKFISH_BIN)

        wins = draws = losses = 0
        total_moves = legal_moves = blunders = vetoes = 0
        accs = []
        games_log = []
        try:
            with self.gpu_lease.acquire("chess_stockfish_match", self.brain.model_id):
                for g_idx in range(num_games):
                    model_is_white = (g_idx % 2 == 0)
                    b = chess.Board()
                    san_hist: list[str] = []
                    g_accs = []
                    g_blunders = 0

                    for _ in range(max_plies):
                        if b.is_game_over():
                            break
                        if b.turn == (chess.WHITE if model_is_white else chess.BLACK):
                            res = self._choose_move(
                                b, san_hist,
                                lobe_weights=lobe_weights,
                                use_critic_shield=use_critic_shield,
                                enable_thinking=enable_thinking,
                                max_tokens=320,
                            )
                            mv = res["move"]
                            if res["critic_vetoed"]:
                                vetoes += 1
                            sf = analyze_move_stockfish(engine_eval, b, mv, depth=10)
                            total_moves += 1
                            if sf["legal"] and mv is not None:
                                legal_moves += 1
                            else:
                                # Fallback to random legal move only after recording illegal penalty so game can continue
                                mv = next(iter(b.legal_moves))
                            if sf["is_blunder"]:
                                blunders += 1
                                g_blunders += 1
                            accs.append(sf["accuracy"])
                            g_accs.append(sf["accuracy"])
                            san_hist.append(b.san(mv))
                            b.push(mv)
                        else:
                            opp = engine_opp.play(b, chess.engine.Limit(nodes=stockfish_nodes))
                            san_hist.append(b.san(opp.move))
                            b.push(opp.move)

                    # Evaluate final board outcome (or material/Stockfish eval if max_plies reached)
                    if b.is_checkmate():
                        model_won = (b.turn != (chess.WHITE if model_is_white else chess.BLACK))
                        if model_won:
                            wins += 1
                            outcome = "WIN"
                        else:
                            losses += 1
                            outcome = "LOSS"
                    elif b.is_game_over():
                        draws += 1
                        outcome = "DRAW"
                    else:
                        info = engine_eval.analyse(b, chess.engine.Limit(depth=10))
                        sc = info["score"].pov(chess.WHITE if model_is_white else chess.BLACK)
                        wp = cp_to_win_pct(sc.score(), sc.mate())
                        if wp >= 65.0:
                            wins += 1
                            outcome = f"WIN_ADJUDICATED({wp:.0f}%)"
                        elif wp <= 35.0:
                            losses += 1
                            outcome = f"LOSS_ADJUDICATED({wp:.0f}%)"
                        else:
                            draws += 1
                            outcome = f"DRAW_ADJUDICATED({wp:.0f}%)"

                    games_log.append(
                        {
                            "game": g_idx + 1,
                            "side": "White" if model_is_white else "Black",
                            "plies": len(san_hist),
                            "outcome": outcome,
                            "mean_accuracy": round(sum(g_accs) / max(len(g_accs), 1), 1),
                            "blunders": g_blunders,
                        }
                    )
        finally:
            engine_opp.quit()
            engine_eval.quit()

        return {
            "games": num_games,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "total_model_moves": total_moves,
            "legal_pct": round(100.0 * legal_moves / max(total_moves, 1), 1),
            "blunder_pct": round(100.0 * blunders / max(total_moves, 1), 1),
            "mean_accuracy": round(sum(accs) / max(len(accs), 1), 1),
            "critic_vetoes": vetoes,
            "games_log": games_log,
        }
