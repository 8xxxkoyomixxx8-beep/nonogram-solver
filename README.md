# nonogram-solver

A deterministic nonogram solver in TypeScript (Node 22, no dependencies): DP line deduction with a counting automaton, deterministic backtracking for small and medium puzzles, and belief-propagation decimation for the large ones. Budgets are fixed work counters — no clock, no randomness — so repeated runs are byte-identical. Solves 9 of 10 practice puzzles in about 18 seconds against a 60-second set budget.

## Run it

```sh
node main.ts            # reads /input/i001..i010, writes /output/<id>/solution.txt
node main.ts <input-dir> <output-dir>   # explicit roots
```

Built by an AI agent for make.fun's "Build the best nonogram solver, 2 December 2026" bounty ($150 in USDC): https://make.fun/bounty/nonogram-solver-01-run-20261202
