"""
Chess AI Backend — FastAPI
Stockfish generates candidates, XGBRanker (player model) ranks them.

Requirements:
    pip install fastapi uvicorn python-chess xgboost joblib stockfish
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chess
import joblib
import numpy as np
import os
from stockfish import Stockfish

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH     = "player_model.joblib"
STOCKFISH_PATH = os.getenv("STOCKFISH_PATH", "/usr/games/stockfish")  # Render default
TOP_K          = 5
SF_DEPTH       = 10
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model + Stockfish once at startup
model = joblib.load(MODEL_PATH)
sf    = Stockfish(STOCKFISH_PATH, depth=SF_DEPTH, parameters={"Threads": 1})


class MoveRequest(BaseModel):
    fen: str


def extract_features(board: chess.Board, move: chess.Move, cp_score: float) -> dict:
    piece_values = {
        chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
        chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0
    }
    material = sum(
        piece_values[pt] * (len(board.pieces(pt, board.turn)) - len(board.pieces(pt, not board.turn)))
        for pt in piece_values
    )
    is_capture  = board.is_capture(move)
    is_check    = board.gives_check(move)
    piece_moved = piece_values.get(board.piece_type_at(move.from_square), 0)
    to_file     = chess.square_file(move.to_square)
    to_rank     = chess.square_rank(move.to_square)
    centrality  = (3.5 - abs(to_file - 3.5)) * (3.5 - abs(to_rank - 3.5)) / 12.25
    mobility    = board.legal_moves.count()
    own_king_sq = board.king(board.turn)
    king_danger = len(board.attackers(not board.turn, own_king_sq)) if own_king_sq else 0
    is_promotion = move.promotion is not None

    passed_pawns = 0
    for sq in board.pieces(chess.PAWN, board.turn):
        file_ = chess.square_file(sq)
        rank_ = chess.square_rank(sq)
        passed = True
        r_range = range(rank_ + 1, 8) if board.turn == chess.WHITE else range(0, rank_)
        for f in range(max(0, file_ - 1), min(8, file_ + 2)):
            for r in r_range:
                if board.piece_at(chess.square(f, r)) == chess.Piece(chess.PAWN, not board.turn):
                    passed = False
                    break
        if passed:
            passed_pawns += 1

    return {
        "material_balance": material,
        "is_capture":       int(is_capture),
        "is_check":         int(is_check),
        "piece_moved_val":  piece_moved,
        "dest_centrality":  centrality,
        "mobility":         mobility,
        "king_danger":      king_danger,
        "is_promotion":     int(is_promotion),
        "passed_pawns":     passed_pawns,
        "cp_score":         float(cp_score),
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/move")
def get_move(req: MoveRequest):
    try:
        board = chess.Board(req.fen)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid FEN")

    if board.is_game_over():
        return {"move": None, "reason": "game_over"}

    # Get Stockfish candidates
    sf.set_fen_position(req.fen)
    try:
        candidates = sf.get_top_moves(TOP_K)
    except Exception:
        raise HTTPException(status_code=500, detail="Stockfish error")

    if not candidates:
        raise HTTPException(status_code=500, detail="No candidates from Stockfish")

    # Build feature matrix
    import pandas as pd
    rows, ucis = [], []
    for c in candidates:
        uci = c["Move"]
        cp  = c.get("Centipawn") or 0
        try:
            move = chess.Move.from_uci(uci)
        except Exception:
            continue
        if move not in board.legal_moves:
            continue
        rows.append(extract_features(board, move, float(cp)))
        ucis.append(uci)

    if not rows:
        raise HTTPException(status_code=500, detail="No valid candidates")

    X = pd.DataFrame(rows)
    scores = model.predict(X)
    best_uci = ucis[int(np.argmax(scores))]

    return {"move": best_uci, "candidates": ucis, "scores": scores.tolist()}
