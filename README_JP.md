[English](README.md) | **日本語**

# ALICE-Signal

ALICEエコシステム向けの純Rustデジタル信号処理ライブラリ。超越関数は `alice-det-math` を使うので、どの target でも出力の bit が同じ。署名は `batch_verify` が 1 件ずつ `alice-sign` で検証する。

## 機能

- **FFT** -- Cooley-Tukeyラディックス2 FFTおよび逆FFT。回転因子は 1 つずつ角度から計算するので、誤差は `ε · log₂ n · ‖x‖` の数倍に収まる
- **FIRフィルタ** -- ローパス・ハイパスフィルタの窓関数sinc設計
- **IIRフィルタ** -- Biquadフィルタ(ローパス、ハイパス、バンドパス)、カットオフ・Q値設定可能
- **ウェーブレット変換** -- Haar(単一レベル・多レベル)、Daubechies-4(順変換/逆変換)
- **窓関数** -- ハミング、ハニング、ブラックマン
- **畳み込み・相関** -- 線形畳み込みと相互相関
- **スペクトル解析** -- パワースペクトル密度(PSD)、窓関数付きオプション
- **リサンプリング** -- デシメーション、ゼロ挿入補間、線形補間
- **オンセット・テンポ** -- 半波整流スペクトルフラックス、相対下限つき適応ピーク検出、包絡の自己相関によるテンポ推定 (60-200 BPM、放物線補間)
- **ユーティリティ** -- エネルギー、RMS、2のべき乗ゼロパディング、複素数型

## アーキテクチャ

```
Complex (最小複素数型)
    |
    v
FFT / IFFT (Cooley-Tukeyラディックス2)
    |
    +-- PSD (パワースペクトル密度)
    +-- 窓関数 (ハミング, ハニング, ブラックマン)
    |
    v
FIR (窓関数sinc)   IIR (Biquad)
    |                    |
    v                    v
畳み込み / 相関
    |
    v
ウェーブレット (Haar, Daubechies-4)
    |
    v
デシメーション / 補間
```

## クイックスタート

```rust
use alice_signal::*;

// FFT
let mut buf = vec![Complex::new(1.0, 0.0); 8];
fft(&mut buf);

// FIRローパスフィルタ
let coeffs = fir_lowpass(31, 0.25);
let filtered = fir_filter(&signal, &coeffs);

// Biquad IIRフィルタ
let bq = Biquad::lowpass(0.1, 0.707);
let output = bq.filter(&signal);

// Haarウェーブレット変換
haar_forward_multi(&mut data);
```

## ライセンス

`LicenseRef-Proprietary` 条文は [LICENSE-Proprietary](LICENSE-Proprietary)

Enquiries: https://extoria.co.jp/
