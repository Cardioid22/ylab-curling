# md_rl — ミックスダブルスの強化学習 (DigitalCurling4)

CoG 2027 投稿と GAT2027 出場に向けた新しいエージェントの土台。計画は `../docs/PLAN_COG2027_GAT2027.md`。

## 決めたこと (2026-11-30)
- 対象はミックスダブルス (2 人制、DC4)。4 人制は扱わない。
- PPO を白紙から学習する。`gpw_agent` のデータ・コードは使わない。
- 1 エンド = 1 エピソード。報酬 = 投げた側から見たエンドの得点。
- 行動: 回転と大まかな狙いは離散、速さ・角速度などは連続。離散の選択肢を結果盤面のクラスタにする版 (提案) と、行動空間の格子にする版 (基準) を比べる。
- 相手: 1 つの方策で両チームを打たせ、相手は最新 80% + 過去の版 20% から始める。

## 構成
| パス | 中身 |
|---|---|
| `cpp/mdsim.cpp` | 公式 DigitalCurling (DC4 世代) の FCV1 シミュレータを Python から呼ぶ (pybind11)。石の除外判定は公式 DigitalCurling3 の `ApplyMove()` と同じ |
| `mdrl/rules.py` | ミックスダブルスのルール (置き石、投げる順番、modified FGZ、得点、実行誤差)。出典は各関数のコメント |
| `mdrl/env.py` | 1 エンドの学習環境 (`EndEnv`) |
| `tests/test_env.py` | 置き石・得点・反則・1 エンド完走の確認 |
| `scripts/bench_sim.py` | ドローの精度と速度の確認 |

公式ライブラリは https://github.com/digitalcurling/DigitalCurling の `bc62fe3` に固定 (CMake の FetchContent)。

## ビルド
```bash
pip install pybind11 numpy
# Windows (VS 2022)
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
# Linux
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
python tests/test_env.py && python scripts/bench_sim.py
```
手元に公式ライブラリのクローンがあれば `-DFETCHCONTENT_SOURCE_DIR_DIGITALCURLING=../extern/DigitalCurling` で取得を省略できる。

## ルール (DC4 サーバー ec06aae から)
- 1 エンド 10 投 (各チーム 5 投)。先攻 (ハンマーでない側) から交互に投げる。
- 置き石: ハンマー側がハウスの石 (0, 38.870)、先攻側がガード (パターン 0〜7)。パワープレーでは左右に寄せる。
- 投球 = 速さ・角度・角速度。誤差は速さ + N(0, 0.0076)、角度 + N(0, 0.0018)、角速度は誤差なしで大きさを π/6〜π/2 に切る。速さの上限 4.0。
- modified FGZ: 最初の 3 投 (0〜2 投目) で、すでにある石をプレー外に出したら反則 (投げた石を除き、盤面を元に戻す)。
- 得点: ティーから (ハウス半径 + 石の半径) 以内で、相手の最も近い石より近い自分の石の数。

## 測定 (2026-11-30, ノート PC)
- ボタンへのドロー (公式の逆算 `CalculateShot`): 狙いから 5 mm 以内に停止。
- 角速度の大きさ (π/6〜π/2) の影響は停止位置で最大 2 cm。曲がりは回転の向きでほぼ決まる。
- 速度: 1 投 約 41 ms (1 スレッド)、8 スレッドで約 105 投/秒。1 ms 刻みで約 2.9 万ステップ回るため。

## 未確認・次の作業
1. DC4 サーバー同梱の `simulator.so` (Python 3.12 用) と同じ入力で同じ結果になるか照合する。特に modified FGZ の実装と、投げた石の番号の割り当て。
2. 高速化 (石が 1 個だけ動いている間は Box2D を通さない等)。結果が変わらないことを照合してから使う。
3. ランダム方策・簡単な手作り方策の基準線と、評価方法の固定。
4. PPO (方策ネット・価値ネット) の実装。
