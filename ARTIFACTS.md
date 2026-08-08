# Large artifacts / 大型文件说明

The following files were present in the original research working archive but are not committed to this public source repository. They contain large datasets, generated predictions, tokenizer data, or model weights. Restore them to the listed paths when reproducing the full experiment.

以下文件存在于原始科研工作包中，但未提交到本公开源码仓库。它们包含大型数据集、生成结果、分词器数据或模型权重。完整复现实验时，请将文件恢复到下列路径。

| Original path | SHA-256 |
|---|---|
| `LLM/SFT+Test/qwen3_recipe/data/cibolingua_2000_4cuisines_sft/train.jsonl` | `0f741fc65914edc473ee5edba36176b82dcc9e637f976a7512c4b7eef0d80a73` |
| `LLM/SFT+Test/qwen3_recipe/data/cibolingua_2000_template_Western_sft/train.jsonl` | `88d5553bd79fb2212f467c15ae7c90b523bea6b471eb60e85b91989400a92654` |
| `LLM/SFT+Test/qwen3_recipe/data/test.jsonl` | `b6fb07de3bae73118f59b3561b8479327aa1055b10e40469e5bf02fb02edc18e` |
| `LLM/SFT+Test/qwen3_recipe/outputs/qwen3_06b_cibolingua_4k_lora_len5120s_ep2/adapter_model.safetensors` | `aa0e9039630df6ebd4e7ced8b15bf3754c3785c20befcc5c7429e7e7022f30f8` |
| `LLM/SFT+Test/qwen3_recipe/outputs/qwen3_06b_cibolingua_4k_lora_len5120s_ep2/tokenizer.json` | `2fcf2f9b0335baf649e1c7d6abc51135a26f5119ea8d8e61c2fde0acbbc27da7` |
| `LLM/SFT+Test/qwen3_recipe/test_results/qwen3_06b_cibolingua_4k_test_outputs.jsonl` | `ee76c7fee0548baf0ef9c6782bf1ee724dfcb3c89315c2376c1358677f7b3bb2` |
| `LLM/data/SFT_data/cibolingua_2000_4cuisines.zip` | `9dc6db04cc6b72d1dc80703351ccf1ce23d2a38d238b2146977e659524dc5f66` |
| `LLM/data/SFT_data/cibolingua_2000_4cuisines_sft.zip` | `9b523772cc02914dc1d182f3e618bbf27c5f257ab8ecd38fc3b5160afa53adb1` |
| `LLM/data/SFT_data/cibolingua_2000_template_Western.zip` | `bed44e53defcf6654d580ef9d0cef73a1b57bce693ed89c4aa18d69725e5ff3f` |
| `LLM/data/SFT_data/cibolingua_2000_template_Western_sft.zip` | `cedfa4ad06b3469f1e21d3f3ceafcbc782d9c42e4cee6e98a95abfbf8845786b` |
| `LLM/data/Test_data/4-country/cibolingua_400_4cuisine.zip` | `b14fece955e5b4d9a060da0ebcaf7e230e067012e66bca412f632854d397739b` |
| `LLM/data/Test_data/4-country/cibolingua_400_4suisine_test/test.jsonl` | `b6fb07de3bae73118f59b3561b8479327aa1055b10e40469e5bf02fb02edc18e` |
| `LLM/data/Test_data/muti-country/cibolingua_multicountry_test_400.jsonl` | `f794d5b3f15e71a1ebda778395596e429017ada417e91d6be16f6d956a281807` |
| `LLM/data/Test_data/muti-country/cibolingua_multicountry_test_400_package.zip` | `9dfe3a14ddd5d98e48c6cdc09aed2cf3316b1be1debc73ea852bc8913effcfb1` |

The base model is not redistributed. The training and inference scripts download `Qwen/Qwen3-0.6B` separately through Hugging Face.

本仓库不重新分发基础模型。训练与推理脚本会通过 Hugging Face 单独下载 `Qwen/Qwen3-0.6B`。
