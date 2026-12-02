# 参考にした文献 (dc4_rl の設計判断ごと)

記録 2026-12-02。どの判断の根拠にしたかを併記する。書誌情報は記憶にもとづく記載なので、論文に引用する前に原文で確認すること (未確認の印: ※)。

## PPO 本体
- J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017.
  - クリップ付き目的関数 (ε = 0.2)、価値損失とエントロピー項を足した全体の損失。
  - エントロピー係数は Atari (離散) で 0.01、MuJoCo (連続) の実験では使っていない (係数 0)。※該当箇所を原文で確認
- J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. "High-Dimensional Continuous Control Using Generalized Advantage Estimation." ICLR 2016.
  - アドバンテージの計算 (GAE, λ = 0.95)。

## エントロピー項の扱い (離散だけにかけ、連続にはかけない: 2026-12-02 決定)
- V. Mnih et al. "Asynchronous Methods for Deep Reinforcement Learning." ICML 2016.
  - エントロピー項の導入。方策が早く 1 つの手に決め打ちするのを防ぐ目的 (離散の行動で効く理由)。
- M. Andrychowicz et al. "What Matters in On-Policy Reinforcement Learning? A Large-Scale Empirical Study." ICLR 2021.
  - 連続制御の大規模比較で、エントロピー項による改善は見られなかった。効いたのは連続値の標準偏差の初期値。※結論の文言を原文で確認
- S. Huang, R. F. J. Dossa, A. Raffin, A. Kanervisto, W. Wang. "The 37 Implementation Details of Proximal Policy Optimization." ICLR Blog Track 2022.
- S. Huang et al. "CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms." JMLR 23, 2022.
  - 連続版 PPO の既定のエントロピー係数 0、Atari 版 0.01。KL が目標を超えたら更新を打ち切る仕組み (target_kl)。clipfrac・approx_kl の記録の仕方。
- T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor." ICML 2018.
- T. Haarnoja et al. "Soft Actor-Critic Algorithms and Applications." arXiv:1812.05905, 2018.
  - 連続の行動でエントロピーを使う場合は係数を自動調整する (固定係数で足す使い方はしない) ことの例。

## 自己対戦の相手の選び方 (最新 80% + 過去の版 20%)
- C. Berner et al. (OpenAI). "Dota 2 with Large Scale Deep Reinforcement Learning." arXiv:1912.06680, 2019.
  - 最新の自分 80%、過去の自分 20% の割合。
- T. Bansal, J. Pachocki, S. Sidor, I. Sutskever, I. Mordatch. "Emergent Complexity via Multi-Agent Competition." ICLR 2018.
  - 過去の版から相手を一様に選ぶ。
- O. Vinyals et al. "Grandmaster level in StarCraft II using multi-agent reinforcement learning." Nature 575, 2019.
  - リーグ学習、苦手な相手を多めに選ぶ方法 (PFSP)。今は使っていない (うまく育たないときの候補)。

## カーリングでの強化学習 (比較・位置づけ)
- K. Lee, S.-A. Kim, J. Choi, S.-W. Lee. "Deep Reinforcement Learning in Continuous Action Spaces: a Case Study in the Game of Simulated Curling." ICML 2018.
  - 探索と方策・価値ネットを組み合わせる型 (PPO 単体ではない)。
