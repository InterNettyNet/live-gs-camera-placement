# 会議論文：カメラ配置の最適化はいつ役に立つか

動く人物を少数のカメラで撮影して Gaussian Splatting で再構成するとき，学習不要の幾何的な指標でカメラの台数と配置を決められるかを検証した短い会議論文（IEEE 会議形式，2段組）である．英語版と日本語版は同じ内容で，数値はすべて共通のマクロから入る．

## ファイルの役割

| ファイル | 役割 |
|---|---|
| `main_en.tex` | 英語版の本文（IEEEtran conference，newtxtext／newtxmath） |
| `main_ja.tex` | 日本語版の本文（XeLaTeX＋xeCJK，欧文 TeX Gyre Termes，和文 游明朝／游ゴシック） |
| `bib.tex` | 参考文献（`thebibliography`，両版で共有） |
| `make_tables.py` | 実験の出力（json／jsonl）を読み，`gen/` に数値マクロと表を書き出す．表の日本語ラベルはこの中の英日対応表 `JA` で変換する |
| `gen/numbers.tex` | 本文の数値．`\N{名前}` で参照する（自動生成．手で編集しない） |
| `gen/tab_*_en.tex`, `gen/tab_*_ja.tex` | 表の中身（自動生成） |
| `main_en.pdf`, `main_ja.pdf` | ビルド結果 |

本文と表の数値は手で書いていない．`\N{名前}` に存在しない名前を書くと，ビルドが止まる．

## 作り直し方

このフォルダで次を実行する．実験の出力ファイルはリポジトリの最上位にある．

```
python -I make_tables.py
tectonic main_en.tex
tectonic main_ja.tex
```

確認したこと：ログに未定義の参照・引用・数値マクロがないこと，PDF に "??" がないこと，各ページを画像にして題名の改行・表のはみ出し・図の重なりがないこと（pymupdf を `python -I` で使用）．

## 表と主要な数値の出どころ

実験のスクリプトはリポジトリの最上位にある．コマンドもすべて最上位で実行する．

| 論文中の表・数値 | 元のスクリプトとコマンド | 出力ファイル |
|---|---|---|
| 指標と PSNR の対応の表（`tab_rank`），`accQ`・`accRule`・`accAng` など，`rho*`，`ci*`，`pairs`，最少台数予測 `minN*` | `python reanalysis.py`（入力は下の3つの結果） | `reanalysis.json` |
| 以前の集計値 `oldAcc`，`oldPairs` | `python proxy_ablation.py` | `proxy_ablation.json` |
| 固定の候補・全周（実験1） | `python run.py`（データは `make_scene.py` で `data/`） | `results.jsonl` |
| 全周での最適化とリングの比較 `expTwoSA`・`expTwoSAD`，シードのばらつき `seedSD` | `python exp2.py`，`python exp2.py dense`（データ `data2/`） | `results_exp2.jsonl` |
| 舞台の表（`tab_stage`），`stage4`〜`stage12` | `set STAGE=1` で描画した `data3/` に対し `python exp3.py` | `results_exp3.jsonl`，`layouts_exp3.json` |
| 広い候補の表（`tab_wide`），`QvsFour*`・`QresvsFour*`・`QresvsSix*`・`QresvsNear*`，`nearGap*`，`accWQ*` | `python exp4.py data6`，`python exp4.py data7`（データは `RADII=2.5,4,6`，`OPTVIEW=1`，偏りは `MOTION=biased` で `make_scene.py`） | `results_exp4_data6.jsonl`，`results_exp4_data7.jsonl`，`layouts_exp4_*.json` |
| リングの選択 `pickQres`，`pickQfar`，`pickPano` | `python analyze_v2.py` | `analysis_v2.json` |
| Panoptic の表（`tab_pano`），`PvsRing`・`PvsRingb`・`PvsSpread`・`PvsBest`，`rotMax`，`accPano` | `python prep_panoptic.py data_panoptic/raw data_panoptic`，`python exp5.py data_panoptic` | `results_exp5.jsonl`，`layouts_exp5.json` |
| Neural 3D Video の予備実験 `nvSA*`，`nvSpread*` | `python prep_real.py <データ>`，`python prep_real_sfm.py`，`python run_real.py`，`python run_real_seeds.py` | `results_real.jsonl` |
| 最適化とルールの比較の表（`tab_diff`），実行回数 `runs*` | 上の各結果から `make_tables.py` が集計 | 同上 |

差の ± は評価用状態ごとの対応のある差の標準誤差である．「悪い方から10%」は（状態，視聴者）ごとの被写体 PSNR の10パーセンタイルである．

公平性について：
- 実験1の貪欲法の配置は評価用の状態と視点で最適化しているため，順位付けの解析にだけ使い，最適化とルールの比較には入れていない．
- 実験2〜5では，最適化に使う状態・視聴者と評価に使うものを分けている．
- 1つの比較の中では，全配置に同じ学習設定・解像度・前処理（初期点の作り方，マスク）を当てている．

## 使ったデータとライセンス

| データ・ソフトウェア | 出所 | ライセンス・利用条件 |
|---|---|---|
| 合成シーン | `make_scene.py` で生成（外部のモデル・テクスチャは不使用） | 自作 |
| CMU Panoptic Studio `171204_pose1_sample`（HD 31台の映像，校正，3D骨格） | http://domedb.perception.cs.cmu.edu/ | 非商用の研究目的に限る．リポジトリには含めない |
| Neural 3D Video（cook_spinach） | https://github.com/facebookresearch/Neural_3D_Video | CC BY-NC 4.0．リポジトリには含めない |
| Blender（Cycles） | https://www.blender.org/ | GPL（ソフトウェア本体．描画結果には及ばない） |
| gsplat 1.5.2 | https://github.com/nerfstudio-project/gsplat | Apache-2.0 |
| PyTorch 2.4.1 | https://pytorch.org/ | BSD-3-Clause |
| OpenCV（SIFT，三角測量，歪み補正） | https://opencv.org/ | Apache-2.0（OpenAlex で掲載先を確認できなかったため論文では引用していない） |
| NumPy，SciPy | https://numpy.org/, https://scipy.org/ | BSD-3-Clause |
| tectonic 0.17.0（ビルド） | https://github.com/tectonic-typesetting/tectonic | MIT |
| IEEEtran，newtx，xeCJK，TeX Gyre Termes | tectonic の標準バンドル | LPPL／GUST Font License |
| 游明朝，游ゴシック | Windows に付属のフォント（PDF に一部を埋め込み） | Microsoft のフォント使用条件 |
| PyMuPDF 1.28.2（PDF の確認だけに使用） | https://pypi.org/project/PyMuPDF/ | AGPL-3.0 |

参考文献は，すべて OpenAlex（DOI 付き）または arXiv の API で著者・題名・年・掲載先を確認した．確認できなかったもの（4C4D，特許，OpenCV の掲載先）は入れていない．
