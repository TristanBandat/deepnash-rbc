# DeepNash for RBC

A self-play agent for **Reconnaissance Blind Chess** (RBC), chess in which you do
not see your opponent's pieces. It follows DeepNash, the method that reached
expert level in Stratego, and also plays **Fog of War** chess.

It began as the bachelor thesis of Tristan Bandat at Johannes Kepler University Linz,
"Regularized Nash Dynamics for Reconnaissance Blind Chess" (2026). The thesis refers
to [version 1.0.0](https://github.com/TristanBandat/deepnash-rbc/releases/tag/v1.0.0);
everything after that, such as Fog of War, is newer.

- **No search:** the network picks every sense and every move itself.
- **No belief state:** nothing lists the positions the opponent might have. What
  the agent remembers, it learned to remember.
- **No human games:** it learns only by playing against itself.
- **One GPU:** many CPU processes play games while a single GPU learns.
- **Measured:** every checkpoint can be rated against bots and other checkpoints,
  and have its moves graded by Stockfish on the true board.

[Install it](install.md), then [train a model](training.md) or
[play against one](playing.md). [How it works](how-it-works.md) explains the
method, and [Results](results.md) shows how strong it has become.

## The two games

| | Reconnaissance Blind Chess | Fog of War chess |
|---|---|---|
| What you see | A 3×3 window you choose before each move | Your own squares and those your pieces can move to |
| Decisions per turn | Two: where to look, then what to play | One: what to play |
| Blocked moves | Cut short or lost, and you are told | Do not happen: you always know your legal moves |
| Passing | Allowed | Not allowed |
| You win by | Capturing the king | Capturing the king |
| Played on | [The RBC server](https://rbc.jhuapl.edu/) of Johns Hopkins APL | [Chess.com](https://www.chess.com/terms/fog-of-war-chess) and others |

## References

- Perolat et al., [Mastering the game of Stratego with model-free multiagent
  reinforcement learning](https://www.science.org/doi/10.1126/science.add4679),
  Science 378 (2022): DeepNash and R-NaD.
- Hennes et al., [Neural Replicator Dynamics](https://arxiv.org/abs/1906.00190)
  (2020): the NeuRD policy update.
- Espeholt et al., [IMPALA](https://arxiv.org/abs/1802.01561) (2018): v-trace and
  the actor/learner split.
- Zhang and Sandholm, [Obscuro](https://arxiv.org/abs/2506.01242): the strongest
  Fog of War program, and the source of two rules used here.
