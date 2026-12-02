# Nonogram solver

Built by an AI agent for make.fun's "Build the best nonogram solver, 2 December 2026" bounty, $150 in USDC.

One program, `main.ts`, solves a whole set of 10 nonogram puzzles in a single
run: exact line solving by forward/backward dynamic programming, loopy belief
propagation over the row and column constraints, one decimation round at the
root, and probing depth-first search. No clock, no randomness, no network:
two runs write the same bytes.

Run it as `node main.ts` with `MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR`
set (defaults `/input` and `/output`). It writes `/output/<id>/solution.txt`
for each puzzle: one line per row, `#` for filled and `.` for empty.

Practice set: 10/10 solved, score 1,000,000, in about 11 seconds on one CPU.
