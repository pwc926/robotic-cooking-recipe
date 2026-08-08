# Robotic Cooking Recipe — CiboLingua

[English](#english) | [中文](#中文)

## English

### Overview

This repository explores how natural-language cooking recipes can be transformed into structured, machine-verifiable execution plans for robotic cooking. It combines recipe normalization, a DNA-style linear representation, CiboLingua execution-plan generation, semantic knowledge-graph validation, and supervised fine-tuning of Qwen3 with LoRA.

The central goal is to bridge the gap between instructions written for people and action representations that can be checked before robotic execution. A recipe is progressively transformed from a spreadsheet or natural-language description into a normalized DNA sequence and then into a `CIBOLINGUA_EXECUTION_PLAN` containing ingredients, resources, ordered actions, cooking skills, parameters, tools, containers, and output states.

### Pipeline

```mermaid
flowchart TD
    A[Recipe spreadsheet] --> B[Operation annotation]
    B --> C[CiboLingua DNA representation]
    C --> D[Qwen3 + LoRA generation]
    D --> E[CiboLingua execution plan]
    E --> F[Grammar and structural validation]
    E --> G[Ontology and knowledge-graph validation]
```

### Main components

| Component | Purpose |
|---|---|
| `LLM/input_conversion/` | Converts recipe spreadsheets and operation annotations into the CiboLingua DNA-style input format. |
| `LLM/output_conversion/` | Builds prompts, validates generated execution plans, and creates fine-tuning JSONL samples. |
| `LLM/data/` | Contains debug, supervised fine-tuning, and test datasets. |
| `LLM/SFT+Test/qwen3_recipe/` | Contains Qwen3-0.6B LoRA training, inference, SLURM scripts, model artifacts, and evaluation outputs. |
| `Knowledge Graph/` | Contains the CiboLingua semantic knowledge graph, SHACL shapes, algebra documentation, and validation script. |

Large training/test datasets, generated predictions, and model weights from the original working archive are intentionally not committed to this public source repository. Their original paths and SHA-256 checksums are recorded in [`ARTIFACTS.md`](ARTIFACTS.md).

### CiboLingua representation

The DNA-style recipe input is organized around four information groups:

- `METADATA`: recipe identity, language, timing, difficulty, portions, and provenance;
- `INGREDIENT`: normalized ingredient identifiers, quantities, units, and physical properties;
- `STEP`: natural-language preparation instructions;
- `OPERATION`: atomic actions, targets, tools, modifiers, and expected states.

The target output is a `CIBOLINGUA_EXECUTION_PLAN`. Each action is associated with a formal cooking skill (`CS`), input and output ingredients, tools, containers, and parameters. The semantic layer checks whether the selected resources and parameters are compatible with the requested skill.

### Model training and evaluation

The included training workflow performs supervised fine-tuning of `Qwen/Qwen3-0.6B` with LoRA. The prompt portion is masked so that the loss is computed only on the assistant's CiboLingua output. Training and inference scripts support CPU/HPC execution and deterministic data shuffling with seed `42`.

Results recorded in the repository:

| Evaluation set | Samples | Structural pass rate | Normalized exact match |
|---|---:|---:|---:|
| Four-cuisine test set | 400 | 100% | 99.25% |
| Multi-country test set | 400 | 85% | 92% |

The multi-country result highlights a generalization gap: the model reliably reproduces the in-distribution format but needs broader data coverage and stronger semantic constraints for recipes from more varied culinary contexts.

### Semantic knowledge graph

The current semantic graph contains:

- 4,607 RDF triples;
- 19 cooking-skill profiles;
- 247 mapped human cooking verbs;
- 23 parameters;
- 18 tool classes;
- 14 container classes.

The included validation report records zero hard errors and two open-set warnings. Validation covers RDF/Turtle parsing, cooking-skill coverage, parameter domains, tool/container compatibility, output-property closure, and expression typing.

### Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

The base Qwen model is downloaded from Hugging Face when training or inference starts. Ensure that the execution environment has sufficient memory and access to the model files.

### Quick start

Convert an annotated spreadsheet to DNA input:

```bash
python "LLM/input_conversion/xlsx_to_dna_input.py" convert \
  --recipe_xlsx "LLM/R2016072517_Brochettes de poulet mariné au paprika_fr.xlsx" \
  --operation_xlsx "LLM/input_conversion/operation_filled.xlsx" \
  --output "LLM/input_conversion/R2016072517_dna_input.txt"
```

Build a model prompt:

```bash
python "LLM/output_conversion/dna_to_cibolingua_output_skill.py" make-prompt \
  --dna_input "LLM/input_conversion/R2016072517_dna_input.txt" \
  --prompt_output "LLM/output_conversion/cibolingua_final_output_prompt.txt" \
  --language French
```

Validate a generated execution plan:

```bash
python "LLM/output_conversion/dna_to_cibolingua_output_skill.py" validate-output \
  --dna_input "LLM/input_conversion/R2016072517_dna_input.txt" \
  --output_txt "LLM/output_conversion/R2016072517_model_output.txt"
```

Validate the semantic knowledge graph:

```bash
python "Knowledge Graph/validate_cibolingua_semantic.py" \
  "Knowledge Graph/cibolingua_semantic_kg.ttl" \
  "Knowledge Graph/cibolingua_semantic_report.md"
```

Train the Qwen3 LoRA adapter:

First restore the training JSONL files listed in `ARTIFACTS.md` to the paths used below.

```bash
cd "LLM/SFT+Test/qwen3_recipe"
python train.py \
  --model_name Qwen/Qwen3-0.6B \
  --train_files \
    data/cibolingua_2000_4cuisines_sft/train.jsonl \
    data/cibolingua_2000_template_Western_sft/train.jsonl \
  --output_dir outputs/qwen3_06b_cibolingua_4k_lora_len5120s_ep2 \
  --max_seq_length 5120 \
  --num_train_epochs 2 \
  --seed 42
```

Run inference:

```bash
python infer.py \
  --base_model Qwen/Qwen3-0.6B \
  --adapter_dir outputs/qwen3_06b_cibolingua_4k_lora_len5120s_ep2 \
  --test_file data/test.jsonl \
  --output_file test_results/predictions.jsonl
```

For Magi/SLURM execution, see `LLM/README_HPC.md` and the `.slurm` files in `LLM/SFT+Test/qwen3_recipe/`.

### Research context and institutional support

- **Université Paris-Saclay, France** — the contributor's home university and academic institution for this internship research project.
- **National Institute of Informatics (NII), Japan** — CiboLingua is presented as an NII research topic titled *CiboLingua Revolution: The FusionFormer Challenge for Next-Generation Cooking Language Creation*, supervised by Dr. Frédéric Andres. The topic is connected to the **Cooking Recipe Without Borders (CRWB)** research project.
- **Université Sorbonne Paris Nord (USPN), France** — the experiments included in this repository were carried out on **Magi**, USPN's research platform for high-performance computing, cloud, and storage services.

References:

- [Université Paris-Saclay](https://www.universite-paris-saclay.fr/)
- [NII CiboLingua research topic](https://research.nii.ac.jp/~andres/official/intern2025_ON_SITE_topic_6.htm)
- [NII researcher and CRWB project overview](https://research.nii.ac.jp/~andres/official/content_e.html)
- [Université Sorbonne Paris Nord](https://www.univ-spn.fr/)

This acknowledgment describes the research context and infrastructure recorded in the project materials; it does not imply institutional endorsement of every repository artifact.

### Limitations

- Structural validation does not guarantee that a plan is physically safe or executable by a specific robot.
- Ingredient and nutrition instances remain open sets in the current knowledge graph.
- Multi-country evaluation shows that broader culinary coverage is still needed.
- Dataset provenance and redistribution rights should be reviewed before making the repository public.

### License

No open-source license has been specified yet. Unless a license is added, the repository remains copyrighted and reuse requires permission from the rights holder.

---

## 中文

### 项目简介

本项目研究如何将自然语言食谱转换为可供机器人烹饪系统检查和执行的结构化计划。项目整合了食谱标准化、DNA 风格线性表示、CiboLingua 执行计划生成、语义知识图谱验证，以及基于 Qwen3 与 LoRA 的监督微调。

项目的核心目标是连接“面向人类的烹饪说明”与“面向机器的动作表示”。食谱首先从 Excel 表格或自然语言描述转换为标准化的 DNA 序列，再生成 `CIBOLINGUA_EXECUTION_PLAN`。该计划明确表示食材、资源、动作顺序、烹饪技能、参数、工具、容器以及动作后的状态。

### 处理流程

```mermaid
flowchart TD
    A[食谱表格] --> B[原子操作标注]
    B --> C[CiboLingua DNA 表示]
    C --> D[Qwen3 + LoRA 生成]
    D --> E[CiboLingua 执行计划]
    E --> F[语法与结构验证]
    E --> G[本体与知识图谱验证]
```

### 主要模块

| 模块 | 功能 |
|---|---|
| `LLM/input_conversion/` | 将食谱表格及操作标注转换为 CiboLingua DNA 风格输入。 |
| `LLM/output_conversion/` | 构建提示词、验证生成的执行计划，并创建微调 JSONL 样本。 |
| `LLM/data/` | 保存调试数据、监督微调数据和测试数据。 |
| `LLM/SFT+Test/qwen3_recipe/` | 包含 Qwen3-0.6B LoRA 训练、推理、SLURM 脚本、模型产物和评测结果。 |
| `Knowledge Graph/` | 包含 CiboLingua 语义知识图谱、SHACL 约束、代数说明和验证脚本。 |

原始工作包中的大型训练/测试数据、生成预测结果和模型权重未直接提交到这个公开源码仓库。其原始路径和 SHA-256 校验值记录在 [`ARTIFACTS.md`](ARTIFACTS.md) 中。

### CiboLingua 表示

DNA 风格的食谱输入主要由四类信息组成：

- `METADATA`：食谱编号、语言、时间、难度、份量和来源；
- `INGREDIENT`：标准化食材编号、数量、单位和物理属性；
- `STEP`：自然语言准备步骤；
- `OPERATION`：原子动作、目标对象、工具、修饰信息和预期状态。

目标输出为 `CIBOLINGUA_EXECUTION_PLAN`。每个动作都对应一个形式化烹饪技能（`CS`），并记录输入和输出食材、工具、容器及参数。语义层用于检查所选工具、容器和参数是否满足相应技能约束。

### 模型训练与评测

项目使用 LoRA 对 `Qwen/Qwen3-0.6B` 进行监督微调。训练时会屏蔽提示词部分，只对助手生成的 CiboLingua 输出计算损失。脚本支持 CPU/HPC 环境，并使用随机种子 `42` 保证数据划分和打乱过程可复现。

仓库中记录的评测结果如下：

| 测试集 | 样本数 | 结构通过率 | 归一化精确匹配率 |
|---|---:|---:|---:|
| 四菜系测试集 | 400 | 100% | 99.25% |
| 多国家测试集 | 400 | 85% | 92% |

多国家测试结果说明模型存在明显的泛化差距：模型能够稳定复现训练分布内的格式，但面对更多国家和烹饪语境时，仍需要更广泛的数据覆盖和更强的语义约束。

### 语义知识图谱

当前语义知识图谱包含：

- 4,607 个 RDF 三元组；
- 19 个烹饪技能配置；
- 247 个映射的人类烹饪动词；
- 23 个参数；
- 18 类工具；
- 14 类容器。

仓库中的验证报告记录为 0 个严重错误和 2 个开放集合警告。验证范围包括 RDF/Turtle 解析、烹饪技能覆盖、参数域、工具/容器兼容性、输出属性闭包和表达式类型检查。

### 安装

推荐使用 Python 3.10 或更高版本。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell 激活命令：

```powershell
.\.venv\Scripts\Activate.ps1
```

训练或推理开始时，程序会从 Hugging Face 下载 Qwen 基础模型。请确保运行环境具有足够内存，并能够访问模型文件。

具体运行命令与英文部分一致，可参考上方的 [Quick start](#quick-start)。Magi/SLURM 使用方式见 `LLM/README_HPC.md` 以及 `LLM/SFT+Test/qwen3_recipe/` 中的 `.slurm` 文件。

运行训练前，请先按照 `ARTIFACTS.md` 将训练 JSONL 文件恢复到对应目录。

### 研究背景与机构支持

- **法国巴黎萨克雷大学（Université Paris-Saclay）**：本项目贡献者所在高校，也是本次实习研究项目的学术所属单位。
- **日本国立信息学研究所（National Institute of Informatics, NII）**：CiboLingua 是 NII 发布的研究主题，全名为 *CiboLingua Revolution: The FusionFormer Challenge for Next-Generation Cooking Language Creation*，由 Frédéric Andres 博士指导，并与 **Cooking Recipe Without Borders（CRWB）** 研究项目衔接。
- **法国索邦巴黎北大学（Université Sorbonne Paris Nord, USPN）**：仓库中记录的实验使用了 USPN 的 **Magi** 科研平台，该平台提供高性能计算、云计算和存储服务。

参考链接：

- [法国巴黎萨克雷大学](https://www.universite-paris-saclay.fr/)
- [NII CiboLingua 研究主题](https://research.nii.ac.jp/~andres/official/intern2025_ON_SITE_topic_6.htm)
- [NII 研究人员及 CRWB 项目简介](https://research.nii.ac.jp/~andres/official/content_e.html)
- [法国索邦巴黎北大学](https://www.univ-spn.fr/)

以上致谢仅描述项目材料中能够确认的研究背景和基础设施支持，不代表相关机构对仓库中全部内容作出正式背书。

### 当前局限

- 结构验证通过并不等同于计划在特定机器人上安全、可直接执行；
- 当前知识图谱中的食材实例与营养属性仍采用开放集合；
- 多国家测试结果表明模型还需要更广泛的菜系数据；
- 在将仓库设为公开之前，应进一步确认数据来源和再发布权限。

### 许可证

当前项目尚未指定开源许可证。在添加许可证之前，仓库内容默认受版权保护，复用需获得权利人的许可。
