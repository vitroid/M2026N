# 計算手順の解説：何が Input で何が Output か（§2.1–2.3 対応）

本資料は [M2026N-ja.md](M2026N-ja.md) の第 2 節（特に 2.1 の式 (1)–(4)）について、**「どの順番で計算を回しているか」「何が入力で何が出力か」**をフロー図と具体数値つきで整理した別紙です。実装との対応は [ts1_phase.py](../ts1_phase.py) にまとめてあります。

---

## 1. 一番大事な発想の転換：なぜ「逆向き」に計算するのか

普通の直感だと、次のような向きで相図を計算したくなります。

> 通常のイメージ: 仕込み組成 `(r1, r2)` を入力 → ギブズ自由エネルギーを最小化 → 最安定相を出力

しかし 3 構造（`CS-I / TS-I / CS-II`）でこれをやると、**3 枚の自由エネルギー曲面に対する共通接平面探し**が必要になり、とても大変です。

そこでグランドポテンシャル定式化では、**入力と出力を逆向き**にします。

> **実際の計算方向: 温度・圧力・有効フガシティー `(T, P, f1, f2)` を入力 → 各構造の `Phi^S` と組成 `(r1^S, r2^S)` を出力**

この向きにすると：

1. **相の勝敗判定**は、各構造の**スカラー値 $\Phi^S$ の最小値比較**（`min(0, Phi_CS1, Phi_TS1, Phi_CS2)`）だけになります。
2. **勝った構造の水和物組成 `(r1^S, r2^S)`** は、同じ `(T, f1, f2)` を式 (4) に入れるだけで**一発で（最適化なしに）**求まります。
3. その結果、`f` 空間（図 2(b)）から `r` 空間（図 2(c)）へ「写像」するだけで、単相領域・2 相共存帯・3 結晶三重共存三角形が自動的に浮かび上がります。

---

## 2. 全体マスターフロー（Stage 0 → Stage 3）

```mermaid
flowchart TD
    subgraph S0["Stage 0: 固定データ・事前較正（最初に 1 回だけ）"]
        D1["9 ケージ配置自由エネルギー f_{k,c}(T) (255-285 K)"]
        D2["273.15 K 純成分実験 P_diss 較正シフト delta_f_k"]
        D3["空骨格データ mu_e^S(P0), V_m^S および水/氷参照定数"]
        D4["NIST 臨界定数 (Tc, Pc, omega) と k_ij = 0"]
        D1 --> SPL["3 次スプライン補間関数 f_{k,c}(T) + delta_f_k"]
        D2 --> SPL
    end

    subgraph IN["入力条件"]
        TP["(T, P)"]
    end

    subgraph S1["Stage 1: §2.1 コア計算（HydrateSystem）"]
        C1["Langmuir 定数 C_{c,k}(T)"]
        C2["空骨格 mu_e^S(P) と水/氷参照 mu_w^W(T, P)"]
        CORE["任意の (f1, f2) に対して出力: Phi^S(f1, f2) と (r1^S, r2^S)"]
        C1 --> CORE
        C2 --> CORE
    end

    subgraph S2["Stage 2: §2.3 流体境界計算（PR-EOS + 凸包 VLE）"]
        EOS["y2 in [0, 1] で PR-EOS フガシティー (f1, f2)"]
        HULL["モルギブズエネルギーの下側凸包で VLE を除去"]
        CF["出力: 平衡流体境界 C_F(T, P), s_F(theta), VLE ピンチ"]
        EOS --> HULL --> CF
    end

    subgraph S3["Stage 3: 目的別の出力（図 1-5）"]
        O1["等温 2D 断面 (f1,f2) / (r1,r2) (図 2, 図 4b,c,e)"]
        O2["等温断面を T で積層した 3D 体積 (図 3, 図 4f)"]
        O3["三相分解曲線 T_diss(y2) と P-T 五重点 (図 1, 図 2a, 図 4a,d)"]
        O4["固定 z2・r 変化のレバー則水モル分率 (図 5c)"]
    end

    SPL --> C1
    D3 --> C2
    TP --> C1
    TP --> C2
    TP --> EOS
    D4 --> EOS

    CORE --> O1
    CF --> O1
    O1 --> O2
    CORE --> O3
    CF --> O3
    O1 --> O4
```

---

## 3. §2.1 の入出力と依存関係（式 (1)–(4)）

§2.1 の中身だけを拡大すると、**「`(T, P)` だけで先に決まる部分」**と**「`(f1, f2)` を入れて初めて決まる部分」**の 2 段階に分かれています。

```mermaid
flowchart LR
    subgraph G1["Step 1A: (T) のみで決まる量"]
        T["Input: T"]
        F["f_{k,c}(T) (補間)"]
        CK["C_{c,k}(T) = exp(-beta * f_{k,c}) / (kB * T)"]
        T --> F --> CK
    end

    subgraph G2["Step 1B: (T, P) で決まる基準値"]
        P["Input: P"]
        T2["Input: T"]
        MUE["式(1): mu_e^S(P) = mu_e^S(P0) + V_m^S * (P - P0)"]
        MUW["式(2): mu_w^W(T, P) (氷 Ih / 液水 Lw 自動切替)"]
        P --> MUE
        P --> MUW
        T2 --> MUW
    end

    subgraph G3["Step 1C: (f1, f2) を入れて評価する量"]
        FF["Input: 試行点 (f1, f2)"]
        DMU["式(3): Delta_mu_w^{H,S}(T, f1, f2)"]
        PHI["Output 1: Phi^S = mu_e^S(P) + Delta_mu_w^{H,S} - mu_w^W(T, P)"]
        RR["Output 2: (r1^S, r2^S), r^S, z2^S (式(4))"]
        WIN["相判定: argmin_{W, CS-I, TS-I, CS-II} (0, Phi^S)"]
        FF --> DMU
        CK --> DMU
        DMU --> PHI
        MUE --> PHI
        MUW --> PHI
        PHI --> WIN
        CK --> RR
        FF --> RR
    end
```

### 式 (1)–(4) を計算する順番に並べたもの（本紙単体で読める再掲）

[M2026N-ja.md](M2026N-ja.md) §2.1 の式番号と同一のまま、実際にプログラムが評価する順番（Step 1A → 1B → 1C）に並べると以下の通りです。

**事前固定値（構造定数・全 9 種類の非等価ケージ $\alpha_c^S = N_c^S / N_w^S$）**

- **CS-I**（$N_w = 46$）: `CS1_12`（$5^{12}$、2 個）、`CS1_14`（$5^{12}6^2$、6 個）。
- **TS-I**（$N_w = 172$）: `TS1_12a`（$5^{12}$、8 個）、`TS1_12b`（$5^{12}$、2 個）、`TS1_14i`（Wyckoff `8i`、8 個）、`TS1_14j`（Wyckoff `8j`、8 個）、`TS1_15`（$5^{12}6^3$、4 個）。
- **CS-II**（$N_w = 136$）: `CS2_12`（$5^{12}$、16 個）、`CS2_16`（$5^{12}6^4$、8 個）。
- **HS-I**（競合確認相、$N_w = 80$）: `CS1_12`（6 個）、`CS1_14`（4 個）、`TS1_15`（4 個）。

**事前固定値（基準圧 $P_0 = 5.0\,\mathrm{MPa}$、$273\,\mathrm{K}$ における TIP4P/Ice 空骨格値）**

| 構造 $S$ | $\mu_e^S(P_0)$ [kJ/mol] | $V_m^S$ [$\mathrm{cm^3/mol}$] |
| :--- | ---: | ---: |
| CS-I | `-59.8415` | `22.723` |
| TS-I | `-59.7754` | `22.789` |
| CS-II | `-59.9226` | `23.040` |
| HS-I（確認相） | `-59.6085` | `22.827` |

**Step 1A: 温度 $T$ だけで決まる量（Langmuir 定数）**

$$\beta = \frac{1}{RT}, \qquad C_{c,k}(T) = (k_{\mathrm{B}} T)^{-1} \exp\!\left[-\beta f_{k,c}(T)\right]$$

（成分 $k = 1$ が $\mathrm{CO_2}$、$k = 2$ が $\mathrm{CH_3CF_3}$。$f_{k,c}(T)$ は 3 次スプライン補間＋単一点較正シフト $\delta f_k$。）

**Step 1B: 温度・圧力 $(T, P)$ で決まる基準値（式 (1)・式 (2)）**

$$\mu_e^S(P) = \mu_e^S(P_0) + V_m^S (P - P_0), \tag{1}$$

$$\mu_w^W(T, P) = \mu_e^{\mathrm{CS\text{-}I}}(P) - \max\!\left[\Delta\mu_w^{\beta_{\mathrm{CS\text{-}I}} - L}(T, P),\; \Delta\mu_w^{\beta_{\mathrm{CS\text{-}I}} - \mathrm{ice}}(T, P)\right]. \tag{2}$$

**Step 1C: 試行点 $(f_1, f_2)$ を入れて評価する量（式 (3)・相対ポテンシャル $\Phi^S$・式 (4)）**

$$\Delta\mu_w^{H,S}(T, \mathbf{f}) = -RT \sum_{c \in S} \alpha_c^S \ln\!\left[1 + C_{c,1}(T)\, f_1 + C_{c,2}(T)\, f_2\right], \tag{3}$$

$$\Phi^S(T, P, \mathbf{f}) = \mu_e^S(P) + \Delta\mu_w^{H,S}(T, \mathbf{f}) - \mu_w^W(T, P),$$

$$r_k^S(T, \mathbf{f}) = \sum_{c \in S} \alpha_c^S \frac{C_{c,k}(T)\, f_k}{1 + C_{c,1}(T)\, f_1 + C_{c,2}(T)\, f_2}, \qquad r^S = r_1^S + r_2^S, \qquad z_2^S = \frac{r_2^S}{r_1^S + r_2^S}. \tag{4}$$

勝敗判定は $\Phi^W \equiv 0$ として、平衡流体領域 $\mathcal{D}_F(T, P)$ 内の各点で **$\min(0, \Phi^{\mathrm{CS\text{-}I}}, \Phi^{\mathrm{TS\text{-}I}}, \Phi^{\mathrm{CS\text{-}II}})$** を取るだけです。

### §2.1 の変数一覧（Input / 中間量 / Output）

| 区分 | 記号 | 意味 | 依存する変数 | 対応する式 |
| :--- | :--- | :--- | :--- | :--- |
| **Input (外部条件)** | $T, P$ | 温度 [K]、全圧 [Pa] | ユーザーが指定 | 全体 |
| **Input (走査変数)** | $f_1, f_2$ | 有効ゲストフガシティー [Pa] | 探索点（実在気相の圧ではない） | 式 (3), (4) |
| **事前固定値** | $\alpha_c^S, \mu_e^S(P_0), V_m^S$ | ケージ個数比、空骨格基準化学ポテンシャル、空骨格モル体積 | 結晶構造 $S$（4 構造 × 9 ケージ） | 式 (1)–(4) |
| **事前固定値** | $f_{k,c}(T)$ | 較正済みケージ配置自由エネルギー [kJ/mol] | ゲスト $k$, ケージ $c$, 温度 $T$ | §2.2 スプライン |
| **中間量** | $C_{c,k}(T)$ | Langmuir 定数 [$\mathrm{Pa}^{-1}$] | $T, f_{k,c}(T)$ | 式 (3), (4) |
| **中間量** | $\mu_e^S(P)$ | 圧力 $P$ での空骨格化学ポテンシャル [kJ/mol] | $P$ | 式 (1) |
| **中間量** | $\mu_w^W(T, P)$ | 安定な純水相（$I_h$ または $L_w$）の化学ポテンシャル [kJ/mol] | $T, P$ | 式 (2) |
| **中間量** | $\Delta\mu_w^{H,S}$ | ゲスト包接による安定化 [kJ/mol]（常に負） | $T, f_1, f_2$ | 式 (3) |
| **Output 1** | $\Phi^S$ | 純水相基準の相対化学ポテンシャル [kJ/mol]（負なら水和物有利） | $T, P, f_1, f_2$ | 本文（勝敗判定） |
| **Output 2** | $(r_1^S, r_2^S), r^S, z_2^S$ | 構造 $S$ がその $(f_1, f_2)$ で持つゲスト/水比と水和物組成 | $T, f_1, f_2$ | 式 (4) |

### 具体数値で見る 1 回分の計算例（`P = 100 bar, T = 273.15 K` の三重共存点）

たとえば **Input** として `T = 273.15 K`、`P = 100 bar (10.0 MPa)`、および探索点 `(f1, f2) = (1.408111 MPa, 0.143440 MPa)` を入れたとします。

1. **Step 1A（Langmuir 定数 $C_{c,k}$ の計算例）**:
   - `CS1_14`: $C_{\mathrm{CO_2}} = 61.0\,\mathrm{MPa}^{-1}$、$C_{\mathrm{CH_3CF_3}} = 132.4\,\mathrm{MPa}^{-1}$
   - `TS1_14i`: $C_{\mathrm{CO_2}} = 65.4\,\mathrm{MPa}^{-1}$、$C_{\mathrm{CH_3CF_3}} = 99.8\,\mathrm{MPa}^{-1}$
   - `TS1_14j`: $C_{\mathrm{CO_2}} = 58.0\,\mathrm{MPa}^{-1}$、**$C_{\mathrm{CH_3CF_3}} = 423.2\,\mathrm{MPa}^{-1}$**（`8i` の約 4.2 倍）
   - `TS1_15`: $C_{\mathrm{CO_2}} = 100.7\,\mathrm{MPa}^{-1}$、**$C_{\mathrm{CH_3CF_3}} = 16966\,\mathrm{MPa}^{-1}$**
   - `CS2_16`: $C_{\mathrm{CO_2}} = 91.8\,\mathrm{MPa}^{-1}$、**$C_{\mathrm{CH_3CF_3}} = 83994\,\mathrm{MPa}^{-1}$**
2. **Step 1B（基準値の計算）**:
   - 式 (2) より、安定な純水相は `liquid`（$L_w$）、$\mu_w^W = -61.037840\,\mathrm{kJ/mol}$。
3. **Step 1C（各構造の Output 1 & Output 2）**:

| 構造 $S$ | $\mu_e^S(P)$ [kJ/mol] | $\Delta\mu_w^{H,S}$ [kJ/mol] | $\mu_w^S$ [kJ/mol] | **Output 1: $\Phi^S$** [kJ/mol] | **Output 2: $(r_1^S, r_2^S)$** | **Output 2: $(z_2^S, r^S)$** |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **CS-I** | -59.727840 | -1.390226 | -61.118066 | **-0.080226** | `(0.1097, 0.0234)` | `(0.1758, 0.1331)` |
| **TS-I** | -59.661466 | -1.456600 | -61.118066 | **-0.080226** | `(0.0769, 0.0479)` | `(0.3835, 0.1248)` |
| **CS-II** | -59.807352 | -1.310714 | -61.118066 | **-0.080226** | `(0.0221, 0.0582)` | `(0.7245, 0.0803)` |
| **HS-I**（参考） | -59.494389 | -1.437232 | -60.931621 | `+0.106219` | `(0.0500, 0.0562)` | `(0.5290, 0.1062)` |

この 1 点は、**CS-I / TS-I / CS-II の 3 つがぴったり $\Phi = -0.080226\,\mathrm{kJ/mol}$ で引き分け（かつ HS-I は $+0.1864\,\mathrm{kJ/mol}$ 不利）**になっているため、**`f` 空間では 1 つの星印（図 2(b)）**です。
しかし式 (4) を通すと、**3 つの構造それぞれが違う $(r_1, r_2)$ を持つ**ため、**`r` 空間では 3 頂点を結んだ黄色い三角形（図 2(c)）**に開きます。

> 補足: 実装上の `vdwp.models.StructureParams` では、式 (1) の $\mu_e^S(P)$ と式 (2) の $\mu_w^W(T, P)$ を別々に引く代わりに、最初からその差 $\Delta\mu_w^{\beta_S - W}(T, P) = \mu_e^S(P) - \mu_w^W(T, P)$ を `HydrateSystem.dmu_bW[S]` に格納し、`Phi^S = dmu_bW[S] + delta_mu_H` と計算しています（数学的に厳密に一致することは `tests/test_claims.py` で誤差 `< 1e-10 kJ/mol` まで検証済みです）。

---

## 4. §2.3 流体境界計算：どこまで `(f1, f2)` を探索してよいか

Stage 1 だけでは、`(f1, f2)` の「上限（流体がこれ以上高くなれない壁）」が分かりません。それを決めるのが §2.3 です。

```mermaid
flowchart TD
    IN["Input: (T, P), NIST 臨界定数 (Tc, Pc, omega)"]
    GRID["y2 in [0, 1] の細かいグリッド生成（0 と 1 近傍は対数間隔）"]
    PR["各 y2 で PR-EOS を解き (f1(y2), f2(y2)) を計算"]
    GM["無次元モルギブズエネルギー g_m(y2) = (1-y2) ln f1 + y2 ln f2"]
    HULL["下側凸包（Maxwell 共通接線）を構成し、不安定/準安定分枝を除去"]
    GAP{"ギャップ幅 >= 1e-4 かつ過剰 g_m > 1e-7 ?"}
    REF["ギャップ両端 y2_V, y2_L 付近を局所再分割して再計算"]
    PINCH["VLE ピンチ (f1^VLE, f2^VLE, y2_V, y2_L) を記録"]
    OUT["Output: 平衡流体境界 C_F(T, P) と極角ごとの上限半径 s_F(theta)"]

    IN --> GRID --> PR --> GM --> HULL --> GAP
    GAP -- Yes --> REF --> PINCH --> OUT
    GAP -- No --> OUT
```

**ここがポイント**:

- **VLE が起きないとき**: $g_m(y_2)$ は全範囲で下に凸なので、$\mathcal{C}_F(T, P)$ は滑らかな曲線になります。
- **VLE が起きるとき（例: `20 bar, 270 K`）**: 凸包によって 2 相共存区間 `[y2_V, y2_L]` が飛び越えられ、その両端が `(f1, f2)` 空間では同じ 1 点 `(f1^VLE, f2^VLE)` に潰れます。これが図 4(b) に見える**内側に尖った角（VLE ピンチ）**です。
- **理想気体近似との違い**: `use_eos=False` にすると、PR-EOS と凸包を丸ごと飛ばして `f1 = (1 - y2) * P`、`f2 = y2 * P` の直線を使うだけになります。

---

## 5. 等温断面（図 2(b)(c), 図 4(b)(c)(e)）と 3D 相図（図 3, 図 4(f)）の組み立て順

Stage 1（コア計算）と Stage 2（上限の壁）が揃うと、固定した `(T, P)` の 1 枚スライスは次の順番で作ります。

```mermaid
flowchart TD
    A["Input: (T, P)"] --> B["Stage 1: HydrateSystem を構築"]
    A --> C["Stage 2: C_F(T, P) と s_F(theta), VLE ピンチを構築"]
    B --> D["Step A: 3 結晶三重共存点 P* を解く (Phi_CS1 = Phi_TS1 = Phi_CS2)"]
    C --> D
    B --> E["Step B: 極角 theta 方向ごとに特徴点を探索"]
    C --> E
    E --> E1["水側境界 s_W(theta): min_S Phi^S(s*cos, s*sin) = 0"]
    E --> E2["水側の 2 構造交点 W + Ha + Hb"]
    E --> E3["流体側の 2 構造交点 Ha + Hb + F (s = s_F 上)"]
    E --> E4["ピンチオフ角: min_S Phi^S(s_F) = 0"]
    E1 --> F["Step C: 全特徴角の周辺で theta グリッドを細分化"]
    E2 --> F
    E3 --> F
    E4 --> F
    D --> F
    F --> G["Step D: 各レイ theta の [s_W, s_F] 上で動径交点を解き、最安定相の区間を決定"]
    G --> H["連続する theta で同一相の区間を連結 -> f 空間の単相ポリゴン loops_f[S]"]
    H --> I["Step E: 式 (4) で全頂点を (r1, r2) へ写像 -> loops_r[S]"]
    D --> J["Step F: 端点集合 {W 頂点, F 頂点, 内部の P*} から弦直交継続法で 2 相共存曲線 Phi_a = Phi_b を追跡"]
    J --> K["式 (4) で両構造の (r^a, r^b) へ写像 -> 2 相タイライン帯と 3 結晶 tie-triangle"]
    I --> OUT["Output: 1 温度分の等温断面 ThreeStructSlice"]
    K --> OUT
    OUT --> STACK["温度 T のグリッドで繰り返し (z2, r, T) や (r1, r2, T) に積層 -> 図 3, 図 4(f)"]
```

### `(f1, f2)` から `(r1, r2)` への写像で図形がどう変わるか

| `(f1, f2)` 空間（図 2(b)） | 式 (4) で写像 | `(r1, r2)` 空間（図 2(c)） |
| :--- | :---: | :--- |
| 0 次元の星印 `P*`（3 構造同値） | → | **2 次元の黄色い三角形**（3 結晶 tie-triangle） |
| 1 次元の黒破線（2 構造同値 $\Phi^\alpha = \Phi^\beta$） | → | **2 次元の灰色帯**（2 相タイライン帯） |
| 2 次元の色付き面（単相 $\Phi^S$ 最小） | → | **2 次元の色付き単相ポリゴン** |
| 緑破線（$\Phi^S = 0$ の水側境界） | → | 水リッチ側（原点に近い側）の縁 |
| 黒実線（$\mathcal{C}_F$ の流体側境界） | → | 流体リッチ側（外側）の縁 |

---

## 6. 他の 3 つの計算の入出力（図 1, 図 4, 図 5(c)）

等温断面以外にも、同じ Stage 1 と Stage 2 を少し違うループで回すだけで他の図がすべて得られます。

| 計算内容（対応する図） | 外側で動かす Input | 各点で解く方程式 | Output |
| :--- | :--- | :--- | :--- |
| **三相分解曲線 $T_{\mathrm{diss}}(y_2)$**（図 1, 図 2(a), 図 4(a)(d)） | 圧力 $P$ 固定、`y2` を `0 -> 1` 走査 | 各構造 $S$ について $\Phi^S(T, P, f_1(T, y_2), f_2(T, y_2)) = 0$ を $T$ で求根 | 各 $y_2$ で最大の $T$ を与える構造が勝者。2 構造の交点が $Q_1, Q_2$。`y2` が `[y2_V, y2_L]` 内なら 4 相 VLE プラトー |
| **3 結晶三重共存点の軌跡と 5 相五重点**（図 1 右パネル） | 圧力 $P$ を `12 -> 200 bar` 走査 | まず $P^*$ で $\Phi_{\mathrm{CS1}} = \Phi_{\mathrm{TS1}} = \Phi_{\mathrm{CS2}}$ を解き、次に $\Phi^* = 0$（水側 $T_{w,\mathrm{hi}}, T_{w,\mathrm{lo}}$）と $s^* = s_F$（流体側 $T_F$）を $T$ で求根 | 2 本の 4 相境界曲線と、それらが交差する 5 相五重点（`25.99 bar, 279.39 K`） |
| **固定 $z_2$ での水比 $r$ 駆動レバー則**（図 5(c)） | $(T, P)$ と $z_2 = 0.42$ 固定、全体比 $r$ を `0.050 -> 0.138` 走査 | 点 $(r_1, r_2) = (r(1-z_2), rz_2)$ が単相ポリゴン・2 相帯・3 結晶三角形・水側 3 相/2 相領域のどれに入るかを判定し、重心座標（レバー則）を解く | 各相 $(L_w, \mathrm{CS\text{-}I}, \mathrm{TS\text{-}I}, \mathrm{CS\text{-}II})$ の水モル分率 |

---

## 7. 論文 §2 と実装ファイル `ts1_phase.py` の対応表

| 本資料のステージ | 対応する関数（[ts1_phase.py](../ts1_phase.py)） | 主な役割 |
| :--- | :--- | :--- |
| Stage 0 | `build_ch3cf3_co2_model()` | JSON 読み込み・アンカー適用・`CubicSpline` 構築 |
| Stage 1 | `model.make_system()`（内部で `vdwp.equilibrium.HydrateSystem`） | 式 (1)–(4) の `C_{c,k}`, `dmu_bW`, `Phi^S`, `(r1^S, r2^S)` 計算 |
| Stage 2 | `compute_fluid_curve_vle()` / `pr_eos_psat()` | PR-EOS + 下側凸包による `C_F(T, P)` と狭幅 VLE ピンチ検出 |
| Stage 3（三重共存点） | `solve_triple_hydrate_point()` | $\ln f_1, \ln f_2$ 多初期値求根による $P^*$ の特定 |
| Stage 3（等温断面） | `extract_three_struct_slice()` | 単相ポリゴン・2 相帯・3 結晶三角形・VLE クリースの抽出 |
| Stage 3（分解曲線） | `compute_three_struct_ridge()` | $T_{\mathrm{diss}}(y_2)$・$Q_1, Q_2$・4 相 VLE プラトーの抽出 |
| Stage 3（$P$–$T$ 軌跡） | `trace_triple_point_locus()` | $T_{w,\mathrm{lo}}, T_{w,\mathrm{hi}}, T_F$ と 5 相五重点の特定 |
| Stage 3（レバー則） | `compute_lever_rule_water_fractions()` | 一定 $z_2$ 経路上の各相水モル分率の計算 |
