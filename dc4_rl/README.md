# dc4_rl — デジタルカーリング (DC4, 4 人制) の強化学習

CoG 2027 投稿と GAT2027 出場に向けた新しいエージェントの土台。計画は `../docs/PLAN_COG2027_GAT2027.md`。

## 決めたこと (2026-11-30)
- 対象は DC4 の通常ルール (1 エンド 16 投、各チーム 8 投) の AI 同士の対戦。ミックスダブルスは扱わない。
- PPO を白紙から学習する。`gpw_agent` のデータ・コードは使わない。
- 1 エンド = 1 エピソード。報酬 = 投げた側から見たエンドの得点。
- 行動: 回転と大まかな狙いは離散、速さ・角速度などは連続。離散の選択肢を結果盤面のクラスタにする版 (提案) と、行動空間の格子にする版 (基準) を比べる。
- 相手: 1 つの方策で両チームを打たせ、相手は最新 80% + 過去の版 20% から始める。

## 構成
| パス | 中身 |
|---|---|
| `cpp/dcsim.cpp` | 公式 DigitalCurling (DC4 世代) の FCV1 シミュレータを Python から呼ぶ (pybind11)。石の除外判定は公式 DigitalCurling3 の `ApplyMove()` と同じ |
| `dcrl/rules.py` | ルール (投げる順番、フリーガードゾーン / ノーティック、得点、実行誤差)。出典は各関数のコメント |
| `dcrl/env.py` | 1 エンドの学習環境 (`EndEnv`) |
| `dcrl/gamelog.py` | 試合ログ (`dc4_rl.game/1`) の書き出し。ビューアが読む形式 |
| `viewer/index.html` | 試合ログのビューア (ブラウザで開くだけ。インターネット不要) |
| `tests/test_env.py` | 得点・反則・投げる順番・1 エンド完走の確認 |
| `tests/verify_server_sim.py` | DC4 サーバー同梱の `simulator.so` との照合 |
| `scripts/bench_sim.py` | ドローの精度と速度の確認 |
| `scripts/demo_game.py` | 簡単な手作り方策どうしの試合 (環境とビューアの動作確認用) |
| `scripts/view.py` | ログをビューアに埋め込んで開く |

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

## ルール (DC4 サーバー ec06aae と公式ライブラリ bc62fe3 から)
- 1 エンド 16 投 (各チーム 8 投)。ハンマーでない側から交互に投げる。第 1 エンドのハンマーは team1。
- 投球 = 速さ・角度・角速度。誤差は速さ + N(0, 0.0076)、角度 + N(0, 0.0018)、角速度は誤差なしで大きさを π/6〜π/2 に切る。速さの上限 4.0。選手ごとの違いは無い (既定の選手は全員同じ値)。
- 追加ルールは試合ごとにどちらか。どちらも 0〜4 投目にだけ効き、反則なら投げた石を除いて盤面を元に戻す。
  - フリーガードゾーン (`fgz`): 相手のフリーガードゾーンの石をプレー外に出したら反則 (ゾーンの外へ動かすだけなら反則ではない)。フリーガードゾーン = ハウスの外で、石の中心がティーラインより手前。
  - ノーティック (`no_tick`): 上のフリーガードゾーンに加えて、センターラインに触れている相手のガードをセンターラインから外したら反則。
- ホグライン: 止まった石がホグラインに少しでもかかっていれば残す (DC3 は完全に越えていないと除外だった)。
- 得点: ティーから (ハウス半径 + 石の半径) 以内で、相手の最も近い石より近い自分の石の数。

## DC4 サーバーとの照合 (2026-12-01〜02)
DC4 サーバー同梱の `simulator.so` と、同じ入力で結果を比べた (`tests/verify_server_sim.py`)。ランダムな盤面 (0〜14 個の石、0〜15 投目、ドローとヒット、両方の回転、角速度の大きさ π/6〜π/2、両ルール) 8000 件と、フリーガードゾーンの境界付近 (ハウスの横、ティーラインの前後 30 cm の相手の石を弾き出す) 1500 件 (`tests/verify_edge_cases.py`)。
- 9500 件すべてで、残る石・反則の判定が一致。石の位置の誤差は 99% 点で 0.008 mm、最大 0.38 mm。
- 照合で分かった DC4 の仕様 (公式ライブラリのヘッダー `free_guard_zone.hpp` や DC3 とは違うところがある):
  - フリーガードゾーンの反則は、相手のガードをプレー外に出したときだけ。
  - フリーガードゾーンの範囲は「ハウスの外で、石の中心がティーラインより手前」(ヘッダーは石の前端。境界付近 1500 件で中心だけが全件一致、`tests/verify_fgz_boundary.py`)。
  - ノーティックはフリーガードゾーンのルール込み。
  - ホグラインに少しでもかかった石は残る (DC3 は完全に越えないと除外)。
- `simulator.so` は CPython 3.12 + glibc 2.34 以上が必要。ローカルの Docker Desktop が不安定なため、2026-12-02 は bear (Python 3.12, Docker なし) で実行した。

手順:
```bash
python tests/verify_server_sim.py make --n 2000 --out runs/verify
docker run --rm -v <DigitalCurling4-Server>/src:/srv/src:ro -v <dc4_rl>:/work -w /work -e PYTHONPATH=/srv     digitalcurling4-server_app:latest python tests/verify_server_sim.py server --dir runs/verify
python tests/verify_server_sim.py compare --dir runs/verify
```

## 試合の可視化
```bash
python scripts/demo_game.py --ends 3 --out runs/demo/game.json --view   # 試しの試合を作って開く
python scripts/view.py runs/xxx/game.json                                # 既存のログを開く
```
`viewer/index.html` を直接ブラウザで開いて、ログをドラッグしてもよい。
操作: ←/→ 投、↑/↓ エンド、Space 再生、T 軌跡の表示、B 投げる前の盤面。得点表の列をクリックでエンド移動。
表示: ハウス付近の拡大図、シート全体の図、得点表 (ハンマーに印)、各投の狙いと実際の値 (速さ・角度・角速度・vx/vy)、反則、方策が記録した情報。
ログには 0.1 秒ごとの軌跡を入れられる (`EndEnv(record_every=100)`)。軌跡が無いログでも盤面は表示できる。

## 高速化 (2026-12-02)
投げた石が他の石から離れて 1 個だけ動いている間は衝突が起こりえないので、公式の摩擦・カールの式 (`SimulatorFCV1::Step`) と Box2D の位置の更新 (重力・外力・減衰が 0 なので `c += h*v`) を同じ式・同じ順で自前に計算し、他の石に近づく前 (隙間 < 速さ×0.8 s + 0.3 m) に公式シミュレータへ引き渡す (`simulate(..., fast=True)`、既定)。
- 元の版とビット単位で同じ結果になることを 3000 件で確認 (`tests/verify_fast_path.py`)。
- 1 投ごとに物理エンジン (Box2D の world) を作り直す。使い回すと前の投の接触・木構造の履歴が残り、結果が 1e-6 m の桁で入力以外に依存するため。DC4 サーバーは使い回しているので、サーバーとの差はこの桁で残る (9500 件中 9499 件が 1 mm 以内、1 件が連続衝突で 1.16 mm。残る石と反則は全件一致)。
- 速さ (ノート PC, 1 スレッド): ドロー (石なし) 23.3 → 1.4 ms、ドロー (ハウスに石 3 個) 20.0 → 5.0 ms、ヒット (石 3 個) 13.0 → 3.9 ms。8 スレッドでドロー 147 → 3020 投/秒。
- 残りの時間は、引き渡し後に Box2D で回している部分 (他の石の近くでの減速と、衝突後の動き)。

## 測定 (2026-11-30, ノート PC)
- ボタンへのドロー (公式の逆算 `CalculateShot`): 狙いから 5 mm 以内に停止。
- 角速度の大きさ (π/6〜π/2) の影響は停止位置で最大 2 cm。曲がりは回転の向きでほぼ決まる。
- 速度: 1 投 約 41 ms (1 スレッド)、8 スレッドで約 105 投/秒。1 ms 刻みで約 2.9 万ステップ回るため。

## 未確認・次の作業
3. ランダム方策・簡単な手作り方策の基準線と、評価方法の固定。
4. PPO (方策ネット・価値ネット) の実装。
