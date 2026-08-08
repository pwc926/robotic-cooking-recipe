# 1. 检查脚本版本
python .\output_conversion\dna_to_cibolingua_output_skill.py -h

# 2. 生成 final-output prompt
python .\output_conversion\dna_to_cibolingua_output_skill.py make-prompt --dna_input ".\input_conversion\R2016072517_dna_input.txt" --prompt_output ".\output_conversion\cibolingua_final_output_prompt.txt" --language French

# 3. 把 cibolingua_final_output_prompt.txt 发给 LLM
# 4. 把 LLM 输出保存为 .\output_conversion\R2016072517_model_output.txt

# 5. 验证 output
python .\output_conversion\dna_to_cibolingua_output_skill.py validate-output --dna_input ".\input_conversion\R2016072517_dna_input.txt" --output_txt ".\output_conversion\R2016072517_model_output.txt"

# 6. 生成 fine-tune jsonl
python .\output_conversion\dna_to_cibolingua_output_skill.py make-jsonl --dna_input ".\input_conversion\R2016072517_dna_input.txt" --model_output ".\output_conversion\R2016072517_model_output.txt" --output_jsonl ".\output_conversion\R2016072517_finetune_sample.jsonl"