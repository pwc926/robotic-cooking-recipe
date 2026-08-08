import re
import argparse
from pathlib import Path
from openpyxl import load_workbook, Workbook


NULL = "NULL"


OPERATION_COLUMNS = [
    "recipe_id",
    "step_id",
    "operation_id",
    "rank",
    "verb",
    "phrase",
    "target_ids",
    "object",
    "tool",
    "modifier",
    "result_state",
    "unlisted_ingredients",
]


def clean_value(value):
    if value is None:
        return NULL

    value = str(value).strip()

    if value == "":
        return NULL

    if value.lower() in {"nan", "none", "null"}:
        return NULL

    # 保留自然语言空格，不用下划线替换
    return re.sub(r"\s+", " ", value)


def normalize_header(header):
    header = clean_value(header).lower()
    return re.sub(r"\s+", " ", header)


def read_first_sheet_xlsx(path):
    wb = load_workbook(path, data_only=True)
    ws = wb.active

    rows = list(ws.iter_rows(values_only=True))

    if len(rows) < 2:
        raise ValueError("recipe.xlsx must contain one header row and one data row.")

    headers = [normalize_header(x) for x in rows[0]]
    values = [clean_value(x) for x in rows[1]]

    return headers, values


def find_first(headers, names):
    names = [normalize_header(x) for x in names]

    for i, header in enumerate(headers):
        if header in names:
            return i

    return None


def get_value(headers, values, names, default=NULL):
    idx = find_first(headers, names)

    if idx is None:
        return default

    if idx >= len(values):
        return default

    return clean_value(values[idx])


def extract_metadata(headers, values):
    return {
        "recipe_id": get_value(headers, values, ["id", "recipe id"]),
        "recipe_name": get_value(headers, values, ["recipe name"]),
        "difficulty": get_value(headers, values, ["difficulty"]),
        "type": get_value(headers, values, ["type"]),
        "subtype": get_value(headers, values, ["subtype"]),
        "preparation_time": get_value(headers, values, ["preparation", "preparation time"]),
        "resting_time": get_value(headers, values, ["resting time"]),
        "cooking_time": get_value(headers, values, ["cooking time"]),
        "price": get_value(headers, values, ["price"]),
        "portion": get_value(headers, values, ["portion"]),
        "author": get_value(headers, values, ["author"]),
        "source": get_value(headers, values, ["source"]),
        "photo_author": get_value(headers, values, ["photo author"]),
    }


def extract_ingredients(headers, values):
    start_idx = find_first(headers, ["number of ingredients"])
    end_idx = find_first(headers, ["number of prep. steps", "number of prep steps"])

    if start_idx is None:
        raise ValueError("Cannot find column: number of ingredients")

    if end_idx is None:
        raise ValueError("Cannot find column: number of prep. steps")

    ingredients = []
    slot = 1
    i = start_idx + 1

    while i < end_idx:
        if headers[i] == "ingredient":
            name = clean_value(values[i]) if i < len(values) else NULL
            brand = clean_value(values[i + 1]) if i + 1 < len(values) else NULL
            prop = clean_value(values[i + 2]) if i + 2 < len(values) else NULL
            quantity = clean_value(values[i + 3]) if i + 3 < len(values) else NULL
            unit = clean_value(values[i + 4]) if i + 4 < len(values) else NULL

            if name != NULL:
                ingredients.append({
                    "ingredient_id": f"I{slot:03d}",
                    "ingredient_slot": slot,
                    "name": name,
                    "brand": brand,
                    "property": prop,
                    "quantity": quantity,
                    "unit": unit,
                })
                slot += 1

            i += 5
        else:
            i += 1

    return ingredients


def extract_steps(headers, values):
    steps = []

    for i, header in enumerate(headers):
        match = re.fullmatch(r"step\s+(\d+)", header)

        if not match:
            continue

        step_number = int(match.group(1))
        step_text = clean_value(values[i]) if i < len(values) else NULL

        if step_text == NULL:
            continue

        steps.append({
            "step_id": f"S{step_number:03d}",
            "step_number": step_number,
            "step_text": step_text,
        })

    steps.sort(key=lambda x: x["step_number"])
    return steps


def build_operation_prompt(recipe_id, ingredients, steps):
    ingredient_lines = "\n".join(
        f"{x['ingredient_id']} {x['name']}"
        for x in ingredients
    )

    step_lines = "\n".join(
        f"{x['step_id']} {x['step_text']}"
        for x in steps
    )

    prompt = f"""You are annotating recipe steps into CiboLingua DNA-style operation table.

Given:
1. recipe_id
2. ingredient table with ingredient IDs
3. ordered recipe steps

Extract all cooking operations from each step.

Output only a table with the following columns:
recipe_id, step_id, operation_id, rank, verb, phrase, target_ids, object, tool, modifier, result_state, unlisted_ingredients

Rules:
- Do not output CS_ID.
- Do not output CS_NAME.
- Do not output CookingSkillProfile.
- Do not infer THETA.
- Split multiple actions in one step into multiple operations.
- Preserve operation order using rank.
- Use ingredient IDs from the ingredient table in target_ids.
- If the target is not listed in the ingredient table, put it in unlisted_ingredients.
- Use NULL for missing values.
- Keep natural language values with spaces, not underscores.
- Output table only, no explanation.

RECIPE_ID:
{recipe_id}

INGREDIENTS:
{ingredient_lines}

STEPS:
{step_lines}
"""
    return prompt


def create_operation_template_xlsx(recipe_id, steps, output_path):
    wb = Workbook()
    ws = wb.active
    ws.title = "operations"

    ws.append(OPERATION_COLUMNS)

    op_counter = 1

    for step in steps:
        ws.append([
            recipe_id,
            step["step_id"],
            f"OP{op_counter:03d}",
            1,
            NULL,
            step["step_text"],
            NULL,
            NULL,
            NULL,
            NULL,
            NULL,
            NULL,
        ])
        op_counter += 1

    for col in range(1, len(OPERATION_COLUMNS) + 1):
        ws.cell(row=1, column=col).style = "Headline 4"

    ws.freeze_panes = "A2"

    widths = {
        "A": 16,
        "B": 10,
        "C": 14,
        "D": 8,
        "E": 18,
        "F": 60,
        "G": 20,
        "H": 30,
        "I": 16,
        "J": 30,
        "K": 24,
        "L": 24,
    }

    for col, width in widths.items():
        ws.column_dimensions[col].width = width

    wb.save(output_path)


def make_prompt_and_template(recipe_xlsx_path, prompt_output_path, operation_template_path):
    headers, values = read_first_sheet_xlsx(recipe_xlsx_path)

    metadata = extract_metadata(headers, values)
    ingredients = extract_ingredients(headers, values)
    steps = extract_steps(headers, values)

    recipe_id = metadata["recipe_id"]

    prompt = build_operation_prompt(recipe_id, ingredients, steps)
    Path(prompt_output_path).write_text(prompt, encoding="utf-8")

    create_operation_template_xlsx(
        recipe_id=recipe_id,
        steps=steps,
        output_path=operation_template_path
    )

    return prompt


def read_operation_xlsx(operation_xlsx_path):
    wb = load_workbook(operation_xlsx_path, data_only=True)
    ws = wb.active

    rows = list(ws.iter_rows(values_only=True))

    if len(rows) < 2:
        return {}

    headers = [normalize_header(x) for x in rows[0]]

    required = set(OPERATION_COLUMNS)
    missing = required - set(headers)

    if missing:
        raise ValueError(f"operation.xlsx missing columns: {missing}")

    col_index = {h: i for i, h in enumerate(headers)}

    operations_by_step = {}

    for row in rows[1:]:
        if row is None:
            continue

        step_id = clean_value(row[col_index["step_id"]])

        if step_id == NULL:
            continue

        operation = {
            "operation_id": clean_value(row[col_index["operation_id"]]),
            "step_id": step_id,
            "rank": clean_value(row[col_index["rank"]]),
            "verb": clean_value(row[col_index["verb"]]),
            "phrase": clean_value(row[col_index["phrase"]]),
            "target_ids": clean_value(row[col_index["target_ids"]]),
            "object": clean_value(row[col_index["object"]]),
            "tool": clean_value(row[col_index["tool"]]),
            "modifier": clean_value(row[col_index["modifier"]]),
            "result_state": clean_value(row[col_index["result_state"]]),
            "unlisted_ingredients": clean_value(row[col_index["unlisted_ingredients"]]),
        }

        # 全部是 NULL 的占位行可以保留，也可以跳过
        # 这里保留，方便 DNA input 中显示待标注 operation
        operations_by_step.setdefault(step_id, []).append(operation)

    for step_id in operations_by_step:
        operations_by_step[step_id].sort(
            key=lambda op: int(op["rank"]) if str(op["rank"]).isdigit() else 999
        )

    return operations_by_step


def render_dna(metadata, ingredients, steps, operations_by_step):
    lines = []

    lines.append("[METADATA_BEGIN]")
    lines.append(f"[RECIPE_ID] {metadata['recipe_id']}")
    lines.append(f"[RECIPE_NAME] {metadata['recipe_name']}")
    lines.append(f"[DIFFICULTY] {metadata['difficulty']}")
    lines.append(f"[TYPE] {metadata['type']}")
    lines.append(f"[SUBTYPE] {metadata['subtype']}")
    lines.append(f"[PREPARATION_TIME] {metadata['preparation_time']}")
    lines.append(f"[RESTING_TIME] {metadata['resting_time']}")
    lines.append(f"[COOKING_TIME] {metadata['cooking_time']}")
    lines.append(f"[PRICE] {metadata['price']}")
    lines.append(f"[PORTION] {metadata['portion']}")
    lines.append(f"[NUMBER_OF_INGREDIENTS] {len(ingredients)}")
    lines.append(f"[NUMBER_OF_PREP_STEPS] {len(steps)}")
    lines.append(f"[AUTHOR] {metadata['author']}")
    lines.append(f"[SOURCE] {metadata['source']}")
    lines.append(f"[PHOTO_AUTHOR] {metadata['photo_author']}")
    lines.append("[METADATA_END]")
    lines.append("")

    lines.append("[SECTION_INGREDIENTS_BEGIN]")
    for ing in ingredients:
        lines.append(
            f"[INGREDIENT] "
            f"[INGREDIENT_ID] {ing['ingredient_id']} "
            f"[INGREDIENT_SLOT] {ing['ingredient_slot']} "
            f"[NAME] {ing['name']} "
            f"[BRAND] {ing['brand']} "
            f"[PROPERTY] {ing['property']} "
            f"[QUANTITY] {ing['quantity']} "
            f"[UNIT] {ing['unit']}"
        )
    lines.append("[SECTION_INGREDIENTS_END]")
    lines.append("")

    lines.append("[SECTION_STEPS_BEGIN]")
    for step in steps:
        lines.append(
            f"[STEP] "
            f"[STEP_ID] {step['step_id']} "
            f"[STEP_NUMBER] {step['step_number']} "
            f"[STEP_TEXT] {step['step_text']}"
        )
        lines.append("")

        operations = operations_by_step.get(step["step_id"], [])

        for op in operations:
            lines.append(
                f"[OPERATION] "
                f"[OPERATION_ID] {op['operation_id']} "
                f"[STEP_ID] {op['step_id']} "
                f"[RANK] {op['rank']} "
                f"[VERB] {op['verb']} "
                f"[PHRASE] {op['phrase']} "
                f"[TARGET_IDS] {op['target_ids']} "
                f"[OBJECT] {op['object']} "
                f"[TOOL] {op['tool']} "
                f"[MODIFIER] {op['modifier']} "
                f"[RESULT_STATE] {op['result_state']} "
                f"[UNLISTED_INGREDIENTS] {op['unlisted_ingredients']}"
            )

        lines.append("")

    lines.append("[SECTION_STEPS_END]")
    lines.append("")
    lines.append("[RECIPE_END]")

    return "\n".join(lines)


def convert_xlsx_to_dna(recipe_xlsx_path, operation_xlsx_path, output_txt_path):
    headers, values = read_first_sheet_xlsx(recipe_xlsx_path)

    metadata = extract_metadata(headers, values)
    ingredients = extract_ingredients(headers, values)
    steps = extract_steps(headers, values)

    operations_by_step = {}

    if operation_xlsx_path:
        operations_by_step = read_operation_xlsx(operation_xlsx_path)

    dna_text = render_dna(
        metadata=metadata,
        ingredients=ingredients,
        steps=steps,
        operations_by_step=operations_by_step,
    )

    Path(output_txt_path).write_text(dna_text, encoding="utf-8")

    return dna_text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert recipe XLSX and operation XLSX into CiboLingua DNA Style V2 fine-tune input."
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    prompt_parser = subparsers.add_parser(
        "make-prompt",
        help="Generate LLM prompt and empty operation XLSX template."
    )

    prompt_parser.add_argument("--recipe_xlsx", required=True)
    prompt_parser.add_argument("--prompt_output", required=True)
    prompt_parser.add_argument("--operation_template", required=True)

    convert_parser = subparsers.add_parser(
        "convert",
        help="Convert recipe XLSX and operation XLSX into DNA-style txt."
    )

    convert_parser.add_argument("--recipe_xlsx", required=True)
    convert_parser.add_argument("--operation_xlsx", default=None)
    convert_parser.add_argument("--output", required=True)

    args = parser.parse_args()

    if args.command == "make-prompt":
        make_prompt_and_template(
            recipe_xlsx_path=args.recipe_xlsx,
            prompt_output_path=args.prompt_output,
            operation_template_path=args.operation_template,
        )

    elif args.command == "convert":
        convert_xlsx_to_dna(
            recipe_xlsx_path=args.recipe_xlsx,
            operation_xlsx_path=args.operation_xlsx,
            output_txt_path=args.output,
        )