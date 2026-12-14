# ライブGaussian Splattingのカメラは何台，どこに置くか

[English](README.md) | 日本語

既知の範囲で動く人物を少数のカメラで撮影し，3D/4D Gaussian Splattingでライブ配信するときの，カメラの台数と配置についての研究のコード，生の結果，論文をまとめたリポジトリです．学習不要の幾何的な予測指標 *Q*（各視点から，表面点を見ている選択カメラのうち視聴方向に最も近いものまでの角度．2台以上で見えることを条件とします）は再構成の画質を予測し，配置を順位付けします．さらに *Q* を使った配置設計ツールは，会場と目標PSNRから，カメラの台数と配置をCPUで数分で出力します．

| 論文 | ファイル |
| --- | --- |
| フル論文（日本語，英語のタイトルと概要付き，18ページ）：*動的シーンのライブGaussian Splatting配信における最小カメラ台数と配置：学習不要の品質予測指標による検討*（*Minimum Number and Placement of Cameras for Live Gaussian Splatting Streaming of Dynamic Scenes: A Study with a Training-Free Quality Predictor*） | [`paper/paper.pdf`](paper/paper.pdf)，HTMLソース [`paper/paper.html`](paper/paper.html)，図 [`paper/figs/`](paper/figs)，数値 [`paper/tables.json`](paper/tables.json) |
| 会議版（IEEE形式の短縮版，英語・日本語）：*カメラ配置の最適化はいつ役に立つか：動く人物の少数カメラ Gaussian Splatting のための学習不要の品質指標*（*When Does Optimizing Camera Placement Pay Off? A Training-Free Quality Score for Sparse Multi-Camera Gaussian Splatting of Moving People*） | [`paper2/main_ja.pdf`](paper2/main_ja.pdf)（日本語），[`paper2/main_en.pdf`](paper2/main_en.pdf)（英語），ソースと数値の出所は [`paper2/README.md`](paper2/README.md) |

両論文のすべての数値と図は，このリポジトリの結果ファイルから `make_figures.py`（フル論文）と `paper2/make_tables.py`（会議版）で生成しています．

## 主な結果（フル論文）

| 結果 | 値 |
| --- | --- |
| *Q* と被写体PSNRの順位相関（合成シーンの363回） | 0.912（台数のみ：0.851） |
| 同じ台数の2配置の優劣の正答率（シードを平均，212組，`reanalysis.py`） | *Q* 0.88 [0.85, 0.91]；平均角度差のみ 0.87；均等配置の規則 0.66 |
| 最適化用の視点15か所で最適化した配置（全周型，8台） | 等間隔リングより −1.01 dB（過学習） |
| 密な視点で最適化した配置（全周型） | リングに収束（±0.05 dB以内） |
| 舞台型（客席が片側180°），26 dBに必要な台数 | 試した台数（4・6・8・12台）の中で，全周リングの12台 → カメラを客席側に集めると8台（客席側に等間隔に並べた前方180°リングも8台） |
| 舞台型でカメラを一直線に並べた場合（実験4，196回） | 直線が見込む範囲（±45°）の内側の視点は，前方の半円と同じ8台で26 dBに達します．外側の視点は6台以上では17.1〜17.9 dBでほぼ頭打ちです（試した直線は1通り）．直線上では等間隔が最良で，*Q* の最悪側を最大化すると，届かない視点を追ってカメラが両端に寄り，1.1〜3.3 dB劣化します |
| 別の条件で校正した *Q* による最小台数の予測 | 15件中11件が一致（外れは台数の刻みで1段） |
| 3倍の学習（15000反復） | 平均 −0.11 dB，最大 0.36 dB；結論は変わりません |
| 実データ・前方型（Neural 3D Video，1シーン・1フレーム，6〜8台） | 等間隔が最良（6台で24.0 dB）；*Q* で最適化した配置は劣ります |
| 実データ・全周型（CMU Panoptic，1人，評価4状態） | *Q* で最適化した配置は事前に決めた3つの規則を平均 +0.51〜+0.64 dB 上回ります（16組中12〜14組）が，結果を見てから選んだ最良の規則に対しては +0.15 dB にとどまります |
| 新しい動き状態での配置設計ツールの予測誤差 | 事前に決めた校正（15配置）で1.11 dB；客席の角度の項を加えると0.66 dB（18配置，事後の修正） |

## 配置設計ツール

```
python planner.py --arc 180 --target 26                # 舞台型：客席は前方180°
python planner.py --arc 360 --target 26 --people 2     # 全周型
python planner.py --arc 120 --arc-center 90 --metric p10 --target 23
```

オプションには `--arc`，`--arc-center`，`--people`，`--area-r`（人が動く範囲の半径，m），`--cam-r`（カメラを置く円の半径，m），`--metric mean|p10`，`--margin`，`--mbps-per-cam`，`--out` があります．出力は `<out>.json`（台数ごとのすべての候補と予測）と `<out>.png`（上面図）です．例：`plan_stage.*`，`plan_arena.*`．校正（`planner_calibration.json`）は本研究の再構成の設定（状態ごとの3DGS，5000反復，320 px）に合わせたものです．他の手法で使う場合は `calibrate_planner.py` で校正し直し，0.5〜1 dBの余裕を持たせてください．`python test_planner.py` で簡単な自己チェックを実行できます．

## リポジトリの構成

| ファイル | 内容 |
| --- | --- |
| `make_scene.py` | Blenderスクリプト：合成シーン（手続き的に作る人物），候補カメラ48台，視点カメラ30台，表面点の可視性 |
| `train.py` | カメラの部分集合での状態ごとの3DGS（gsplat）；評価（被写体PSNR，PSNR，SSIM，LPIPS） |
| `proxy.py`，`proxy2.py` | 学習不要の指標 *Q*（および半径の異なるカメラを含む構成のための *Q*_res），CVaR目的関数，焼きなまし法，配置 |
| `run.py`，`run_heldout.py` | 実験1：台数と画質の関係；貪欲法による配置の過学習の確認 |
| `exp2.py` | 実験2：全周型，焼きなまし法とリングの比較（最適化用の視点が少数／密） |
| `exp3.py`，`sa_from360.py` | 実験3：舞台型（客席が片側），前方の半円上のカメラ |
| `exp6.py`，`analyze_exp6.py` | フル論文の実験4：舞台型の客席，一直線のカメラ列（状態と視点は実験3と同じ） |
| `exp4.py`，`exp5.py` | 広い候補（3つの半径；会議版）と実際の360°ドーム（CMU Panoptic；両論文） |
| `reverify.py` | 3倍の長さの学習とLPIPSでの再確認 |
| `prep_real.py`，`prep_real_sfm.py`，`real_init.py`，`run_real.py`，`run_real_seeds.py` | 実データ（Neural 3D Video）：前処理，選んだカメラの組だけで三角測量した初期化，実行 |
| `prep_panoptic.py` | 実データ（CMU Panoptic）：前処理 |
| `planner.py`，`calibrate_planner.py`，`validate_planner.py`，`final_check_planner.py`，`test_planner.py` | 配置設計ツール，その校正，新しい動き状態での検証 |
| `make_figures.py`，`paper2/make_tables.py` | すべての図と論文中の数値 |
| `reanalysis.py`，`proxy_ablation.py`，`predict_minN.py`，`analyze*.py`，`heldout_table.py`，`eval_planner_val.py` | 論文に使う解析（JSONの出力，表の表示） |
| `results*.jsonl` | 学習したすべての実行の生の結果（視点ごとの値） |
| `layouts*.json` | 使用したカメラ配置 |
| `*_summary.json`，`reanalysis.json`，`proxy_ablation.json`，`predict_minN.json`，`analysis_v2.json`，`planner_calibration*.json` | 解析の出力 |

`results_real_randinit.jsonl` と `results_real_fill.jsonl` は，フル論文の6.9節で述べた，実データでの初期化の失敗例を記録したものです．1つは撮影範囲内のランダムな初期点（`train.train_eval(..., init=None)`，7000反復），もう1つは三角測量した点に視錐台内のランダムな点を補ったもの（`real_init.init_for(m, S, min_pts=...)`）です．どちらも，既定の初期化の代わりにこれらを使って `run_real.py` で作成しました．

## 再現方法

動作確認の環境は Windows 11，Python 3.10，PyTorch 2.4.1 + CUDA 12.1，RTX 3060 Ti（8 GB），Blender 5.2 です．コマンドはすべてリポジトリの最上位で実行してください．

### 図と数値のみ（GPU・データ不要）

```
pip install numpy scipy matplotlib
python make_figures.py              # paper/figs/*.png, paper/tables.json
python eval_planner_val.py          # planner_val_summary.json
python analyze_reverify.py          # reverify_summary.json
python predict_minN.py              # predict_minN.json
python calibrate_planner.py         # planner_calibration*.json
cd paper2 && python make_tables.py  # paper2/gen/*.tex
```

`reanalysis.py`，`proxy_ablation.py`，`analyze_v2.py`，`analyze_real.py` は描画したシーンのメタデータ（`data*/…/meta.npz`）も使うため，下のデータの手順が必要です．図のフォントは Yu Gothic / MS Gothic（Windows）です．他のOSでは `make_figures.py` の `font.family` を変更してください．

### 環境構築

```
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
.venv\Scripts\python -m pip install "https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.2/gsplat-1.5.2+pt24cu121-cp310-cp310-win_amd64.whl"
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install opencv-python-headless   # 実データのみ
```

### 合成シーンの実験

描画したデータセットは配布していません．`make_scene.py` で再生成できます（Blenderには出力先を絶対パスで指定してください）．

```
blender -b -P make_scene.py -- <abs>/data                  # 実験1：手設計の3状態
blender -b -P make_scene.py -- <abs>/data2 12 7            # 実験2：ランダムな12状態
set STAGE=1& blender -b -P make_scene.py -- <abs>/data3 15 7   # 実験3：舞台型，15状態
set STAGE=1& set LINE=1& blender -b -P make_scene.py -- <abs>/data8 15 7   # 実験4：一直線のカメラ列，同じ状態

python run.py 5000; python run_heldout.py                  # 実験1
python exp2.py; python exp2.py dense                       # 実験2 (a), (b)
python exp3.py; python sa_from360.py                       # 実験3
python exp6.py; python analyze_exp6.py                     # 実験4（一直線）
python reverify.py                                         # 再検証
python proxy_ablation.py; python reanalysis.py; python predict_minN.py
```

広い候補（会議版）：

```
set RADII=2.5,4,6& set OPTVIEW=1& blender -b -P make_scene.py -- <abs>/data6 15 11
set RADII=2.5,4,6& set OPTVIEW=1& set MOTION=biased& blender -b -P make_scene.py -- <abs>/data7 15 12
python exp4.py data6; python exp4.py data7; python analyze_v2.py
```

新しい動き状態での配置設計ツールの検証：

```
set STAGE=1& blender -b -P make_scene.py -- <abs>/data4 6 99
blender -b -P make_scene.py -- <abs>/data5 6 98
python calibrate_planner.py
python planner.py --arc 180 --target 26 --out plan_stage
python planner.py --arc 360 --target 26 --out plan_arena
python validate_planner.py; python final_check_planner.py; python eval_planner_val.py
```

### 実データ（別途ダウンロード）

- **Neural 3D Video**（Li et al., CVPR 2022；CC BY-NC 4.0）：https://github.com/facebookresearch/Neural_3D_Video の releases から `cook_spinach` をダウンロードして展開します．
  ```
  python prep_real.py <unzipped>/cook_spinach     # -> data_real/
  python prep_real_sfm.py
  python run_real.py; python run_real_seeds.py; python analyze_real.py
  ```
- **CMU Panoptic Studio** `171204_pose1_sample`（非商用の研究利用に限る）：Panoptic toolbox（ http://domedb.perception.cs.cmu.edu/ ，https://github.com/CMU-Perceptual-Computing-Lab/panoptic-toolbox ）で `data_panoptic/raw/` に次をダウンロードします：`calibration_171204_pose1_sample.json`，`hdPose3d_stage1_coco19.tar`，HD映像 `hd_00_00.mp4` … `hd_00_30.mp4`．
  ```
  python prep_panoptic.py data_panoptic/raw data_panoptic
  python exp5.py data_panoptic
  ```

その後，上と同じ手順で図と数値を再生成します．学習のスクリプトの多くは `results*.jsonl` ファイルに追記し，すでにある配置は飛ばすので，最初からやり直すには結果ファイルを削除（または移動）してください．

## ライセンスとクレジット

コードと結果：MIT（[`LICENSE`](LICENSE) を参照）．論文（`paper/` と `paper2/` のソース，図，PDF）：[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)．第三者のデータ，ソフトウェア，フォントは [`CREDITS.md`](CREDITS.md) に記載しています．このリポジトリには第三者のデータは含まれていません．

著者：山崎 幸之助（Konosuke Yamasaki，konosukemsaki@gmail.com），School of Game Development and Extended Reality, Asia Pacific University of Technology & Innovation, Kuala Lumpur, Malaysia．
