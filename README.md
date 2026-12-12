# 不同 RAG 检索策略对大模型问答准确率的影响

[五页技术报告](report/main.pdf) · [逐题结果](results/details.csv) · [配对差值](results/paired.csv) · [分层分析](results/overlap.csv)

本项目研究检索到正确段落后，模型能否输出与参考答案完全匹配的短答案。将 CMRC 2018 开发集的 848 段原文作为候选库，固定生成器 deepseek-flash，只改变材料来源与数量。生成器不能看到标准答案、原文 ID 或检索分数。

## 核心结果

|方法|全量 Recall@1|200 题 EM@1|200 题 EM@3|200 题字符 F1@1|
|---|---:|---:|---:|---:|
|BM25|95.78%|73.5%|71.5%|89.87%|
|BGE|92.92%|70.5%|72.0%|86.68%|
|RRF|95.43%|73.5%|72.5%|90.47%|

无检索 EM 11.5%，直接给原文 EM 75.5%。后者是参照条件，其他证据组合可能答对它未答对的问题。BM25 从一段扩到三段时，平均输入从 423 增到 1,078 tokens，6 道题转对、10 道题转错。三种深度差值的配对区间均跨零。

3,219 道题全部运行检索。种子 20261212 固定抽取 200 段，每段一题，运行 8 组。另对首段有分歧的全部 311 题运行 3 组 Top-1，其中 18 题已在主样本。共 200×8 + (311−18)×3 = 2,479 条记录。相同请求复用回答，实际有 1,635 条唯一成功响应。

全量 Top-1 中，2,908 题三路输入相同，按共享回答协议对差值贡献为零。分歧题里 BM25 相对 BGE 净多答对 85 题，因此全量 EM 差为 +2.64 个百分点。没有对全量未调用题目填充绝对得分。按段落聚类进行 10,000 次配对 bootstrap，固定语料库，区间只描述题目来源变化。按词项覆盖率分组是事后分析，不能将标注信息用于在线检索。

## 免费复核已有实验

在项目根目录执行。首次需要联网下载公开数据，已有正确文件时会验证哈希并跳过。分析只需 Python 3.9 至 3.11、NumPy 和 requests，无需密钥、GPU 或模型权重。建议使用虚拟环境。

```powershell
python -m pip install numpy==1.26.4 requests==2.32.5
python prepare.py --data-only
python -m unittest -v
python analyze.py
```

分析会从 ranking.json、sample.json 和 predictions.csv 重建输入并核对请求摘要，重新计算各 CSV。修改提示词后摘要会失配。完整结果文件如下。

|文件（results/）|用途|
|---|---|
|ranking.json|每题 gold 为从 0 开始的段落下标，rank 从 1 开始，top 保存前十段下标|
|sample.json、design.json|固定样本与实验分组，uid 为请求体 SHA-256|
|predictions.csv|唯一响应、模型、返回时间戳和用量，未保存凭证|
|details.csv|逐题回答、命中、EM、F1、输入量，sample 与 disagree 允许重叠|
|retrieval.csv、summary.csv|全量检索和抽样生成，对应报告表 1、表 3|
|paired.csv|sample、disagree 和 all 三个范围的配对差，正值表示 a 占优，all 对应表 2|
|overlap.csv|覆盖率分层，lower 为含端点下界，最后一组含 1，delta 为 BM25 减 BGE 的 EM 百分点|

## 从头运行

建议使用独立项目副本，避免覆盖已发布的排序和表格。安装依赖后下载固定版本的 BGE，默认从 Hugging Face 获取，也可设置 HF_ENDPOINT。若使用 GPU，安装与本机驱动兼容的 PyTorch。实验环境为 Windows、Python 3.9.13、PyTorch 2.8.0+cu129 和 RTX 5060 Laptop GPU。本机因全局可选依赖冲突使用项目内独立 huggingface-hub 0.36.0，干净环境可直接安装 requirements.txt。

```powershell
python -m pip install -r requirements.txt
python prepare.py
python retrieve.py
python experiment.py
```

最后一行只生成计划。仅当希望重新付费生成时，复制 .env.example 为 .env，填写 DEEPSEEK_API_KEY，或使用同名环境变量。密钥只应交给官方 API。以下命令会发送公开题目和候选原文，按平台计费。

```powershell
python experiment.py --run --limit 1
python experiment.py --run --workers 10
python analyze.py --from-cache
```

以 results/cache 中的成功响应断点续跑。发布包不带缓存，已有 predictions.csv 不会阻止 --run 再次计费。HTTP 429、5xx 或连接错误有限重试。输出被截断或认证失败会停止。API 模型更新、并发和设备浮点差异可能导致重跑结果有变化。报告为本次固定运行的快照，重跑后需根据新的 CSV 更新 TeX 数值。

## 评测与资料

- [CMRC 2018 数据与许可](https://github.com/ymcui/cmrc2018) 和 [论文](https://aclanthology.org/D19-1600/)。Cui 等人的开发集按 CC BY-SA 4.0 提供。此处将段落混排检索，对题目抽样并生成预测，涉及原数据的衍生内容沿用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。原始数据和模型权重由 prepare.py 下载。
- [BM25](https://doi.org/10.1561/1500000019)、[BGE 中文模型](https://huggingface.co/BAAI/bge-small-zh-v1.5)、[RRF](https://doi.org/10.1145/1571941.1572114)、[RAG](https://arxiv.org/abs/2005.11401)、[DeepSeek 接口](https://api-docs.deepseek.com/)。BM25、RRF、分窗编码和评分由本项目 Python 实现。OpenAI Codex 辅助设计、实现、运行、分析和报告写作。
- EM 采用 NFKC、大小写折叠、去标点空白后与任一参考匹配。数字型参考转文本，整数去掉 .0。字符 F1 使用多重集交集，三个参考取最大值。不同于官方评测。27 题含数值类型标注，个别可能是日期序号，主样本有 2 题包含数值标注。去标点可能混淆小数与整数，EM 也会惩罚语义正确但边界不一致的答案。
- 不足包括单一开发集、只有一种生成器和编码器、未评估真实开放域检索、推理服务可能接触过题目。固定段落集合使得问题间可能共享干扰项。

## 生成个人版报告

需要 Windows 中文字体及含 ctex、TikZ 的 XeLaTeX。示例中的三项参数换成本人的学号、姓名及已创建的仓库地址。

```powershell
python build_report.py 202600000 张三 https://github.com/example/rag-study
```

输出为根目录下的“学号-姓名.pdf”。脚本在临时目录编译，保留仓库中的匿名版。提交前核对首页、分页和文件名。不要提交 .env、个人版 PDF、依赖目录或原始缓存。
