# 利率债交易分析看板

本项目是一个本地/内网运行的 Streamlit 利率债交易分析工作台。当前版本基于同花顺 iFinD 债券列表数据，分析单券相对强弱、多空组合和久期近似中性组合。

核心分析包括：

- 多周期动量：5/20/60 日收益率变化。
- 均值回归：自身历史偏离、同期限跨品种、同品种跨期限。
- 横截面相对价值：列表内同类债券强弱比较。
- 持有收益代理：收益率/久期。
- 风险与流动性：波动惩罚和成交额加分。
- 多空组合：综合强弱、期限利差、新老券等框架。

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

如果只是想先看页面效果，可以把 `config/api.yaml` 里的 `mode` 改成 `mock`。

## 同花顺 iFinD HTTP 接入

当前 `config/api.yaml` 已配置为 `mode: ths`，并开启 `fallback_to_mock: true`。如果未设置 token、债券代码或曲线代码，看板会自动降级为 mock 数据，保证页面仍可打开。

运行真实同花顺数据前，先在当前 shell 设置环境变量。不要把真实 token 写进仓库文件。

```bash
export IFIND_REFRESH_TOKEN="你的 refresh token"
export IFIND_ACCESS_TOKEN="你的 access token"
export RATES_DATA_MODE=ths
export IFIND_BOND_CODES="250220.IB,260005.IB"
streamlit run app.py
```

债券列表也可以在看板侧边栏的“临时补充 iFinD 代码”中粘贴。当前配置已使用这些同花顺超级命令字段：

- 开高低收、成交笔数、剩余期限、久期、凸性、基点价值。
- 债券三级类型。
- 估值净价、估值全价、估值收益率。

凭据不要写入仓库；`.env.example` 只作为变量名参考。

## 分发给别人

把压缩包发给对方后，对方解压并执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export IFIND_ACCESS_TOKEN="对方自己的 access token"
export IFIND_REFRESH_TOKEN="对方自己的 refresh token"
export IFIND_BOND_CODES="对方要看的债券代码"
streamlit run app.py
```

如果在 Windows PowerShell 中运行，把 `export` 改成：

```powershell
$env:IFIND_ACCESS_TOKEN="对方自己的 access token"
$env:IFIND_REFRESH_TOKEN="对方自己的 refresh token"
$env:IFIND_BOND_CODES="对方要看的债券代码"
```

## 测试

```bash
pytest
```
