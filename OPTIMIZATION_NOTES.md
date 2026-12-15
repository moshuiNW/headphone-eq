# headphone-eq 优化说明

本次优化修复了 Equalizer APO 导出语法与自检报错，补齐了头戴/入耳与测量夹具对齐能力，并对双二阶求解与 LM 优化器做了无损加速。

## 1. 准确性与兼容性修复
- **Equalizer APO 搁架/高通指令修正（`scripts/eqkit/apo.py`）**：
  - 将 `KIND_TO_TOKEN` 改为 `lowshelf -> LSC`、`highshelf -> HSC`、`highpass -> HPQ`，与内部 RBJ 中心频率 + Q 值双二阶模型严格一致，避免 Equalizer APO 把裸 `LS`/`HS` 误解为转折频率导致低/高频偏离。
  - `parse_config()` 新增 `warnings` 检测：校验外部配置时若发现带 `Q` 参数的裸 `LS`/`HS`，`scripts/verify.py` 会显式告警。
- **修复 `scripts/selftest.py` 雅可比自检报错**：
  - 统一使用 `np.power`（`10.0 ** np.array([...])`），消除 Python 标量幂与 NumPy 向量幂 1–2 ULP 差异被 `1e-4` 差分步长放大导致的断言失败。
  - 新增 `LSC`/`HSC`/`HPQ` 导出与告警测试、`harman_in_ear_2019.csv` 完整性测试。
- **修复 `scripts/eqkit/fetch.py` 缺失导入**：补齐 `import urllib.parse`。

## 2. 哈曼曲线贴合度改进
- **新增 AutoEq（GRAS 兼容夹具）数据源**：
  - `scripts/generate.py` 新增 `--source autoeq --measurement oratory1990`，直接拉取与 `Harman over-ear 2018` / `Harman in-ear 2019` 同夹具基准的测量曲线。
  - 使用 `--source huihifi` 且未指定 `--site-target` 时，在终端和 `.md` 报告中自动提示 B&K 4128 与 GRAS 基准差异；同时新增 `--site-target <名称>` 支持直接对齐毁HiFi 站内目标曲线。
- **区分头戴式与入耳式哈曼目标**：
  - 内置 AutoEq 官方 `data/harman_in_ear_2019.csv`。
  - `scripts/generate.py` 新增 `--type over-ear|in-ear`；`scripts/verify.py` 新增 `--target harman-ie`。
- **改进平移策略（`--offset-mode center|attenuate`）**：
  - 默认改为 `center`（按 20 Hz–5 kHz 核心段均值居中），避免高频单点深谷拖低全频段增益；仍由 `required_preamp()` 严格保证 5 Hz–Nyquist 峰值叠加 Preamp 后 `<= -0.5 dBFS`。如需旧版纯衰减策略，可传 `--offset-mode attenuate`。

## 3. 无损性能优化（单核实测提速约 5.2 倍）
- **实数化双二阶幅频计算（`scripts/eqkit/apo.py`）**：用实数 $\phi = \sin^2(\omega/2)$ 展开 $|H(e^{j\omega})|^2$，消除高频调用的 `complex128` 乘法、复数除法与开方运算（与原复数公式最大误差 `< 2.2e-10 dB`）。
- **LM 雅可比与拒绝步缓存（`scripts/eqkit/fit.py`）**：
  - 预计算 `clamp_params` 对数常量与向量化分支；
  - 在 `refine()` 中缓存滤波器类型与索引，消除每轮迭代的字典重建与 50 万次标量 `np.clip`；
  - 当 LM 步被拒绝（仅增大阻尼 `lam`、参数 `p` 未变）时，直接复用已算好的 `J`、`A_base`、`rhs`，仅重解小规模线性方程组。

## 4. 常用命令示例
```bash
# 推荐：用 AutoEq (oratory1990 / GRAS) 数据拟合头戴式哈曼 2018
python scripts/generate.py --source autoeq --headphone "HIFIMAN Sundara"

# 拟合入耳式耳塞（使用 Harman in-ear 2019）
python scripts/generate.py --source autoeq --type in-ear --headphone "Moondrop Blessing 3"

# 使用本地 CSV 文件拟合
python scripts/generate.py --curve my-headphone.csv --type over-ear --label "My Headphone"

# 验证导出的配置（支持 harman / harman-ie / game）
python scripts/verify.py "out/<slug>/<name>-HARMAN.txt" --target harman --curve my-headphone.csv

# 运行自检
python scripts/selftest.py
```

## 5. 二次加固：消除高架谐振过冲、边界绕过与相邻段互打
- **限制搁架 Q 上限（`0.6 <= Q <= 1.0`）**：在 `metrics.GATES`、`fit.LIMITS`、`clamp_params()`、`quantise()` 和 `filter_violations()` 中统一封顶 `max_shelf_q = 1.0`，杜绝 `HSC`/`LSC` 高 Q 引起的 5–15 kHz 谐振过冲尖峰。
- **堵住 `HSC` 卡 4999 Hz 绕过高频上限的漏洞**：任意 `highshelf` 无论 `Fc` 是否高于 5 kHz，正增益一律受 `max_boost_treble`（`<= +3.0 dB`）约束。
- **极低频防过推与下限对齐**：将 `f_min` 提升至 `20.0 Hz`，并对 `< 35 Hz` 频段增加单段正增益上限 `max_boost_sub = +4.5 dB`，避免动圈单元在 20–30 Hz 大声压失真。
- **修复 `quantise()` 合并验证重复计入 Bug + 优先消融相邻反相段**：修正合并验证时重复拼接当前滤波器导致邻近段无法合并的缺陷，并在 `prune()` 中优先尝试裁掉间距 `< 0.12` 倍频程的相邻正负抵消峰值段。
- **本地 `--curve` 夹具提示**：当使用本地 CSV 拟合内置 GRAS 哈曼目标时，在 `.md` 报告中也显式提醒 5–10 kHz 夹具差异与耳听微调建议。

## 6. 三次加固：禁止 5 kHz 以上同频段叠加正增益
- 在 `metrics.GATES` 新增 `max_boost_treble_sum = 3.5` dB，对 `f > 5000 Hz` 或 `highshelf` 的正增益滤波器在 5–16 kHz 级联峰值进行总和检查，防止通过两段同频 `+3.0 dB` 叠加出 `+6.0 dB` 绕过上限。
- `fit.prune()` 的结构违规判定同步检查该项，自动消融多余叠加的高频正增益滤波器并重新优化其余段。
