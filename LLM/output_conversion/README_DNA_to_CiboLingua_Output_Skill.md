# DNA-to-CiboLingua Output Construction Skill

This skill converts a DNA-style recipe annotation into a strict
`CIBOLINGUA_EXECUTION_PLAN`, validates the result, and packages a fine-tuning
JSONL sample.

## Resource representation

`RESOURCES` is a pair of merged resource-type sets. It does **not** contain one
resource declaration per action.

Correct:

```text
RESOURCES = {
  TOOL = {
    RobotGripperTool
    SpoonTool
    None
  }

  CONTAINER = {
    WorkspaceSurface
    MixingBowlContainer
  }
}
```

Incorrect:

```text
TOOL = {
  TOOL_1 = RobotGripperTool
  TOOL_2 = RobotGripperTool
}

CONTAINER = {
  CONT_1 = WorkspaceSurface
  CONT_2 = WorkspaceSurface
}
```

Rules:

- List every distinct action-level `TOOL_J` value exactly once.
- List every distinct action-level `CONT_J` value exactly once.
- Preserve first-use order.
- Use bare class IDs without `=` assignments.
- Do not repeat identical classes.
- Include `None` once only when it is used by an action.
- Action blocks still retain their own `TOOL_J` and `CONT_J` fields.

## Workflow

```text
DNA input
    ↓
make-prompt
    ↓
LLM-generated CIBOLINGUA_EXECUTION_PLAN
    ↓
validate-output
    ↓
make-jsonl
```

## 1. Generate the prompt

```powershell
python .\dna_to_cibolingua_output_skill.py make-prompt `
  --dna_input ".\R2016072517_dna_input.txt" `
  --prompt_output ".\cibolingua_output_prompt.txt" `
  --language French
```

The generated prompt explicitly requires merged `RESOURCES` sets and prohibits
`TOOL_1 = ...` or `CONT_1 = ...` declarations inside `RESOURCES`.

## 2. Generate and save the model output

Save the LLM response as a plain-text file containing only one
`CIBOLINGUA_EXECUTION_PLAN` block.

```text
R2016072517_model_output.txt
```

## 3. Validate the output

```powershell
python .\dna_to_cibolingua_output_skill.py validate-output `
  --dna_input ".\R2016072517_dna_input.txt" `
  --output_txt ".\R2016072517_model_output.txt"
```

The validator checks:

```text
output begins and ends with the required plan block
EP and A_J action counts match the DNA operations
all required action fields are present
RESOURCES TOOL and CONTAINER use merged bare class IDs
numbered resource declarations are rejected
duplicate resource classes are rejected
resource classes are checked against the algebra catalog
RESOURCES values exactly match the unique action-level values
first-use order is preserved
```

An old per-action resource list fails validation.

## 4. Build the fine-tuning JSONL

```powershell
python .\dna_to_cibolingua_output_skill.py make-jsonl `
  --dna_input ".\R2016072517_dna_input.txt" `
  --model_output ".\R2016072517_model_output.txt" `
  --output_jsonl ".\R2016072517_finetune_sample.jsonl"
```

`make-jsonl` validates the model output before packaging it. Therefore, a model
output containing numbered or duplicated `RESOURCES` entries cannot be added to
the fine-tuning dataset.
