# Physig

Physig（フィジグ）は、1次元信号処理において「目盛（物理座標軸）」を常に保持し、物理量に基づいた演算をメソッドチェーンで実現するためのPandas拡張ライブラリである。

## 実装ステータス（MVP）

- ✅ `Series.psg` アクセサ登録
- ✅ `psg.shift(delta)`（物理座標ベースのシフト）
- ✅ `psg.diff(delta)`（物理間隔ベースの差分）
- ✅ index一様性バリデーション（厳密チェック）
- ✅ `lowpass` / `highpass` / `residue`
- ✅ `integrate` / `interp_like`
- ✅ `fft` / `psd`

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
│       ├── transform.py# 数学演算・補間（interp_like, integrate等）
│       └── spectrum.py # 周波数ドメイン解析（fft, psd等）
└── utils/              # バリデーションユーティリティ
```

## 主要機能

### 1. Standard Overrides (`psg.override`)
Pandas標準メソッドの挙動を物理量ベースに読み替える。
- `psg.shift(delta)`: インデックスの物理的な差分だけデータを移動する。
- `psg.diff(delta)`: 指定した物理間隔（$\Delta x$）での微分演算。

### 2. Filtering & Residue (`psg.filter`)
- `psg.lowpass(cutoff)` / `psg.highpass(cutoff)`: 物理単位（Hz等）で遮断周波数を指定。
- `psg.residue()`: 直前の処理で取り除かれた成分（残差）を抽出し、元の信号との差分を返す。

### 3. Transformation (`psg.transform`)
- `psg.integrate()`: indexの間隔を考慮した数値積分。
- `psg.interp_like(other)`: 別のSeriesの物理座標に合わせた再サンプリング。

### 4. Spectrum Analysis (`psg.spectrum`)
- `psg.fft()` / `psg.psd()`: 実行後、indexが自動的に周波数軸（Hz等）に変換されたSeriesを返す。

## 使用例

```python
import pandas as pd
import numpy as np
import physig

# サンプリングレート1kHzのデータ（indexは秒）
df = pd.DataFrame({
    "sensor_val": signal_data
}, index=pd.Index(np.arange(0, 10, 0.001), name="time [s]"))

# 0.2秒差分を計算し、その後0.5秒シフト
processed = (
    df["sensor_val"]
    .psg.diff(0.2)
    .psg.shift(0.5)
)
```

## ロードマップ

- Phase 1（MVP済み）: `psg` + `shift`/`diff` + 一様index検証
- Phase 2（完了）: `lowpass` / `highpass` / `residue` / `integrate` / `interp_like`
- Phase 3（完了）: `fft` / `psd`

## 設計方針

- **推測と断定の区別**: 内部でサンプリングレートを算出する際は、indexの連続性を厳密に確認する。
- **非破壊的処理**: 常に適切な目盛を付与した新しいSeriesを返し、元のデータを書き換えない。
- **ミニマリズム**: 信号処理の本質に徹し、可視化などの外部機能はPandasやMatplotlibのエコシステムに委ねる。