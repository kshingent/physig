# Physig

Physig（フィジグ）は、1次元信号処理において「目盛（物理座標軸）」を常に保持し、物理量に基づいた演算をメソッドチェーンで実現するためのPandas拡張ライブラリである。

## 実装ステータス（MVP）

- ✅ `Series.psg` アクセサ登録
- ✅ `psg.shift(delta)`（物理座標ベースのシフト）
- ✅ `psg.diff(delta, position=…)`（物理間隔ベースの差分・前進/後退/中央差分）
- ✅ `psg.quantize(step)`（任意ステップの振幅量子化）
- ✅ index一様性バリデーション（厳密チェック）
- ✅ `lowpass` / `highpass` / `bandpass` / `bandstop`
- ✅ `ideal_lowpass` / `ideal_highpass` / `ideal_bandpass` / `ideal_bandstop`（ブリックウォールフィルタ）
- ✅ `residue`
- ✅ `integrate` / `interp_like`
- ✅ `fft` / `psd`
- ✅ `cepstrum` / `hilbert`

## コンセプト

従来の信号処理では、NumPy配列とサンプリングレートなどの変数が散逸しやすく、インデックスの取り違えや物理的意味の消失が課題であった。Physigは、Pandasの `Series` にカスタムアクセサ `psg` を提供し、以下の価値を実現する。

- **物理座標ベースの演算**: `shift` や `diff` を、行数ではなく index の物理単位（秒、mmなど）で行う。
- **メソッドチェーンの可読性**: 処理の各ステップで常に「正しい目盛」が再生成されるため、直感的な記述が可能。
- **名前空間の分離**: `psg` アクセサを介することで、Pandas標準のメソッドと物理量ベースのメソッドを明確に区別する。

## インストールと開発環境

本プロジェクトは `uv` を用いてパッケージ管理を行う。

```bash
# クローンと環境構築
git clone [https://github.com/your-repo/physig.git](https://github.com/your-repo/physig.git)
cd physig
uv sync

# 開発用スクリプトの実行
uv run main.py
```

## ディレクトリ構造

機能ごとにモジュールを分離し、メンテナンス性を確保している。

```text
physig/
├── core/               # 座標軸（index）の整合性チェック・基盤ロジック
├── accessors/          # Pandasアクセサの登録と統合
│   ├── base.py         # SignalAccessorクラス（各Mixinを統合）
│   └── mixins/
│       ├── override.py # Pandas標準メソッドの物理量対応（shift, diff等）
│       ├── filter.py   # フィルタリングおよび残差（residue）抽出
│       ├── transform.py# 数学演算・補間（interp_like, integrate, quantize等）
│       └── spectrum.py # 周波数ドメイン解析（fft, psd, cepstrum, hilbert等）
└── utils/              # バリデーションユーティリティ
```

## 主要機能

### 1. Standard Overrides (`psg.override`)
Pandas標準メソッドの挙動を物理量ベースに読み替える。
- `psg.shift(delta)`: インデックスの物理的な差分だけデータを移動する。
- `psg.diff(delta, position='backward')`: 指定した物理間隔（$\Delta x$）での微分演算。
  - `position='backward'`（デフォルト）: 後退差分 $(f(t) - f(t-\Delta)) / \Delta$、結果のインデックスは右端点。
  - `position='forward'`: 前進差分 $(f(t+\Delta) - f(t)) / \Delta$、結果のインデックスは左端点。
  - `position='center'`: 中央差分 $(f(t+\Delta) - f(t-\Delta)) / (2\Delta)$、結果のインデックスは中点。

### 2. Filtering & Residue (`psg.filter`)
- `psg.lowpass(cutoff)` / `psg.highpass(cutoff)`: 物理単位（Hz等）でカットオフ周波数を指定したバターワースフィルタ。
- `psg.bandpass(low_cutoff, high_cutoff)`: バターワースバンドパスフィルタ。
- `psg.bandstop(low_cutoff, high_cutoff)`: バターワースバンドストップ（ノッチ）フィルタ。
- `psg.ideal_lowpass(cutoff)` / `psg.ideal_highpass(cutoff)`: FFTベースのブリックウォールフィルタ（急峻な遮断特性）。
- `psg.ideal_bandpass(low_cutoff, high_cutoff)` / `psg.ideal_bandstop(low_cutoff, high_cutoff)`: FFTベースのブリックウォールバンドフィルタ。
- `psg.residue()`: 直前のフィルタ処理で取り除かれた成分（残差）を抽出する。

### 3. Transformation (`psg.transform`)
- `psg.integrate()`: indexの間隔を考慮した数値積分（台形則）。
- `psg.interp_like(other)`: 別のSeriesの物理座標に合わせた再サンプリング。
- `psg.quantize(step)`: 振幅値を指定ステップの最近傍整数倍に量子化する（ADC量子化シミュレーション等）。

### 4. Spectrum Analysis (`psg.spectrum`)
- `psg.fft()` / `psg.psd()`: 実行後、indexが自動的に周波数軸（Hz等）に変換されたSeriesを返す。
- `psg.cepstrum()`: ケプストラム解析。対数スペクトルのIFFTとして定義され、resultのインデックスはquefrency（時間単位）。
- `psg.hilbert()`: ヒルベルト変換により解析信号（複素数値Series）を返す。実部が元信号、虚部がヒルベルト変換成分。

## 使用例

```python
import pandas as pd
import numpy as np
import physig

# サンプリングレート1kHzのデータ（indexは秒）
df = pd.DataFrame({
    "sensor_val": signal_data
}, index=pd.Index(np.arange(0, 10, 0.001), name="time [s]"))

# 中央差分でより精度の高い微分を計算し、その後0.5秒シフト
processed = (
    df["sensor_val"]
    .psg.diff(0.002, position="center")
    .psg.shift(0.5)
)

# バンドパスフィルタリング後に残差（除去成分）を取得
band_filtered = df["sensor_val"].psg.bandpass(10.0, 100.0)
removed = band_filtered.psg.residue()

# 振幅を0.01V単位に量子化（ADCシミュレーション）
quantized = df["sensor_val"].psg.quantize(0.01)

# ヒルベルト変換で包絡線を抽出
analytic = df["sensor_val"].psg.hilbert()
envelope = analytic.apply(abs)
```

## ロードマップ

- Phase 1（MVP済み）: `psg` + `shift`/`diff` + 一様index検証
- Phase 2（完了）: `lowpass` / `highpass` / `residue` / `integrate` / `interp_like`
- Phase 3（完了）: `fft` / `psd`
- Phase 4（完了）: `diff` position parameter / `quantize` / `bandpass` / `bandstop` / ideal filters / `cepstrum` / `hilbert`

## 設計方針

- **推測と断定の区別**: 内部でサンプリングレートを算出する際は、indexの連続性を厳密に確認する。
- **非破壊的処理**: 常に適切な目盛を付与した新しいSeriesを返し、元のデータを書き換えない。
- **ミニマリズム**: 信号処理の本質に徹し、可視化などの外部機能はPandasやMatplotlibのエコシステムに委ねる。