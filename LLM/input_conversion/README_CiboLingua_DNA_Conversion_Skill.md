# CiboLingua DNA Style V2 Conversion Skill

## 1. Purpose

This conversion skill transforms a recipe spreadsheet into a **CiboLingua DNA Style V2 fine-tuning input**.

The workflow is:

```text
recipe.xlsx
    ↓
extract metadata / ingredients / steps
    ↓
generate operation annotation prompt
    ↓
fill operation_filled.xlsx
    ↓
merge recipe.xlsx + operation_filled.xlsx
    ↓
output DNA-style fine-tune input
```

---

## 2. Files

### Input recipe file

```text
R2016072517_Brochettes de poulet mariné au paprika_fr.xlsx.xlsx
```

This file contains:

```text
recipe metadata
ingredients
preparation steps
```

### Operation annotation file

```text
operation_filled.xlsx
```

This file contains the operation-level annotations produced by LLM annotation and manual checking.

Required columns:

```text
recipe_id
step_id
operation_id
rank
verb
phrase
target_ids
object
tool
modifier
result_state
unlisted_ingredients
```

### Output file

```text
R2016072517_dna_input.txt
```

This is the final DNA-style fine-tuning input.

---

## 3. Step 1: Generate Operation Prompt and Template

Run:

```powershell
python .\xlsx_to_dna_input.py make-prompt `
  --recipe_xlsx "R2016072517_Brochettes de poulet mariné au paprika_fr.xlsx" `
  --prompt_output ".\output_conversion\operation_prompt.txt" `
  --operation_template ".\output_conversion\operation_template.xlsx"
```

This produces:

```text
operation_prompt.txt
operation_template.xlsx
```

`operation_prompt.txt` is sent to the LLM for operation extraction.

`operation_template.xlsx` is the spreadsheet template used to store the extracted operations.

---

## 4. Step 2: Fill operation_filled.xlsx

The LLM reads the recipe steps and extracts operations.

Example step:

```text
Verser l’huile dans un saladier, ajouter le paprika, les deux gousses d’ail passées au presse-ail, et mélanger.
```

Example operations:

```text
OP001 Verser l’huile dans un saladier
OP002 Ajouter le paprika
OP003 Ajouter les deux gousses d’ail passées au presse-ail
OP004 Mélanger
```

Each operation should include:

```text
operation_id
step_id
rank
verb
phrase
target_ids
object
tool
modifier
result_state
unlisted_ingredients
```

Save the completed table as:

```text
operation_filled.xlsx
```

---

## 5. Operation Annotation Rules

### Split multiple actions

One recipe step may contain several operations.

Example:

```text
couper les blancs de poulet, les mettre dans le saladier, saler, mélanger
```

should be split into:

```text
couper
mettre
saler
mélanger
```

### Preserve order

Use `rank` to represent the operation order inside each step.

Example:

```text
S002, OP007, rank 1
S002, OP008, rank 2
S002, OP009, rank 3
```

### Use ingredient IDs

Use ingredient IDs from the recipe ingredient list.

Example:

```text
I001 blanc de poulet
I002 paprika
I004 huile d'olive
```

For the phrase:

```text
ajouter le paprika
```

write:

```text
target_ids = I002
```

### Use NULL for missing values

Missing or unknown values should be written as:

```text
NULL
```

### Keep natural language text

Do not replace spaces with underscores.

Correct:

```text
en cubes de 2 cm
jusqu’à ce que la peau noircisse légèrement
```

Incorrect:

```text
en_cubes_de_2_cm
jusqu_a_ce_que_la_peau_noircisse
```

### Mark unlisted ingredients

If an item appears in the step but is not in the ingredient list, put it in:

```text
unlisted_ingredients
```

Example:

```text
brins de romarin
```

---

## 6. Step 3: Generate DNA-style Fine-tuning Input

After `operation_filled.xlsx` is ready, run:

```powershell
python .\xlsx_to_dna_input.py convert `
  --recipe_xlsx "R2016072517_Brochettes de poulet mariné au paprika_fr.xlsx" `
  --operation_xlsx "operation_filled.xlsx" `
  --output "R2016072517_dna_input.txt"
```

This command merges:

```text
metadata from recipe.xlsx
ingredients from recipe.xlsx
steps from recipe.xlsx
operations from operation_filled.xlsx
```

and creates:

```text
R2016072517_dna_input.txt
```

---

## 7. Output Format

The generated file follows this structure:

```text
[METADATA_BEGIN]
[RECIPE_ID] ...
[RECIPE_NAME] ...
...
[METADATA_END]

[SECTION_INGREDIENTS_BEGIN]
[INGREDIENT] [INGREDIENT_ID] I001 ...
[INGREDIENT] [INGREDIENT_ID] I002 ...
[SECTION_INGREDIENTS_END]

[SECTION_STEPS_BEGIN]
[STEP] [STEP_ID] S001 [STEP_NUMBER] 1 [STEP_TEXT] ...

[OPERATION] [OPERATION_ID] OP001 [STEP_ID] S001 [RANK] 1 [VERB] ... [PHRASE] ... [TARGET_IDS] ... [OBJECT] ... [TOOL] ... [MODIFIER] ... [RESULT_STATE] ... [UNLISTED_INGREDIENTS] ...
[SECTION_STEPS_END]

[RECIPE_END]
```

---

## 8. Example Operation Line

```text
[OPERATION] [OPERATION_ID] OP010 [STEP_ID] S002 [RANK] 4 [VERB] couper [PHRASE] couper les blancs de poulet en cubes de 2 cm [TARGET_IDS] I001 [OBJECT] blancs de poulet [TOOL] knife [MODIFIER] en cubes de 2 cm [RESULT_STATE] cubed [UNLISTED_INGREDIENTS] NULL
```

---

## 9. Troubleshooting

### PowerShell line continuation

Use the PowerShell backtick:

```powershell
`
```

Do not use the Linux/macOS backslash:

```powershell
\
```

### File not found

Check that the terminal is in the correct directory:

```powershell
dir
```

The folder should contain:

```text
xlsx_to_dna_input.py
recipe.xlsx
operation_filled.xlsx
```

### Wrong script version

The new script should show:

```text
usage: xlsx_to_dna_input.py [-h] {make-prompt,convert} ...
```

Check with:

```powershell
python .\xlsx_to_dna_input.py -h
```

---

## 10. Summary

This skill prepares recipe data for fine-tuning by converting spreadsheet-based recipes into a structured DNA-style input format.

Main steps:

```text
1. Read recipe.xlsx
2. Generate operation annotation prompt
3. Fill operation_filled.xlsx
4. Merge recipe and operation annotations
5. Export DNA-style fine-tuning input
```
