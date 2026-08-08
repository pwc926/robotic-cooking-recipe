#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CiboLingua final-output construction skill.

Purpose
-------
This script builds a strict prompt that asks an LLM to generate the final
fine-tune OUTPUT directly in the required CIBOLINGUA_EXECUTION_PLAN format.

It does NOT use XLSX.
It does NOT ask the LLM to output CSV.
It does NOT ask the LLM to output an intermediate annotation table.

Workflow
--------
1) Generate strict final-output prompt:

python dna_to_cibolingua_final_output_skill.py make-prompt \
  --dna_input R2016072517_dna_input.txt \
  --prompt_output cibolingua_final_output_prompt.txt \
  --language French

2) Send cibolingua_final_output_prompt.txt to the LLM.

3) Save the LLM output exactly as:

R2016072517_model_output.txt

4) Optionally validate output structure:

python dna_to_cibolingua_final_output_skill.py validate-output \
  --dna_input R2016072517_dna_input.txt \
  --output_txt R2016072517_model_output.txt

5) Build fine-tune JSONL:

python dna_to_cibolingua_final_output_skill.py make-jsonl \
  --dna_input R2016072517_dna_input.txt \
  --model_output R2016072517_model_output.txt \
  --output_jsonl R2016072517_finetune_sample.jsonl
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List


NULL = "NULL"


# ---------------------------------------------------------------------
# 1. CiboLingua algebra catalog
# ---------------------------------------------------------------------
# This catalog is used only to generate the prompt and to guide the LLM.
# The final prompt instructs the LLM to use only these CS / tool / container
# / parameter names.

SKILL_CATALOG: Dict[str, Dict[str, Any]] = {
    "CS001": {
        "name": "TransferToTarget",
        "target_requirement": "IngredientContainer",
        "required_param": {"path_length_cm", "linear_speed_cm_s", "trajectory_type"},
        "param_schema": {
            "payload_mass_g",
            "payload_volume_ml",
            "path_length_cm",
            "linear_speed_cm_s",
            "outlet_diameter_mm",
            "trajectory_type",
        },
        "tool_allowed": {"RobotGripperTool", "SpoonTool", "LadleTool", "MeasuringTool"},
        "cont_allowed": {
            "PanContainer",
            "PotContainer",
            "SaucepanContainer",
            "FryerContainer",
            "BakingTrayContainer",
            "BakingDishContainer",
            "OvenChamberContainer",
            "SteamerContainer",
            "MixingBowlContainer",
            "BlenderJarContainer",
            "CuttingBoardSurface",
            "WorkspaceSurface",
            "StrainerContainer",
            "PlateContainer",
            "None",
        },
    },
    "CS002": {
        "name": "RemoveFromTarget",
        "target_requirement": "IngredientContainer",
        "required_param": {"path_length_cm", "linear_speed_cm_s"},
        "param_schema": {
            "payload_mass_g",
            "payload_volume_ml",
            "path_length_cm",
            "linear_speed_cm_s",
            "contact_force_N",
        },
        "tool_allowed": {"RobotGripperTool", "SpoonTool", "LadleTool", "TongsTool", "StrainerTool"},
        "cont_allowed": {
            "PanContainer",
            "PotContainer",
            "SaucepanContainer",
            "FryerContainer",
            "BakingTrayContainer",
            "BakingDishContainer",
            "OvenChamberContainer",
            "SteamerContainer",
            "MixingBowlContainer",
            "BlenderJarContainer",
            "CuttingBoardSurface",
            "WorkspaceSurface",
            "StrainerContainer",
            "PlateContainer",
            "None",
        },
    },
    "CS003": {
        "name": "HeatContainer",
        "target_requirement": "IngredientContainer",
        "required_param": {"target_temperature_C", "duration_s", "heat_transfer_mode"},
        "param_schema": {
            "target_temperature_C",
            "duration_s",
            "ramp_rate_C_per_min",
            "lid_gap_cm",
            "heat_transfer_mode",
        },
        "tool_allowed": {"RobotGripperTool", "TongsTool", "SpatulaTool", "ThermometerTool", "None"},
        "cont_allowed": {
            "PanContainer",
            "PotContainer",
            "SaucepanContainer",
            "FryerContainer",
            "BakingTrayContainer",
            "BakingDishContainer",
            "OvenChamberContainer",
            "SteamerContainer",
        },
    },
    "CS004": {
        "name": "CoolOrRest",
        "target_requirement": "IngredientContainer",
        "required_param": {"control_mode", "duration_s"},
        "param_schema": {
            "control_mode",
            "target_temperature_C",
            "duration_s",
            "ambient_temperature_C",
            "lid_gap_cm",
            "airflow_speed_cm_s",
            "environment_type",
        },
        "tool_allowed": {"RobotGripperTool", "ThermometerTool", "None"},
        "cont_allowed": {
            "PanContainer",
            "PotContainer",
            "SaucepanContainer",
            "FryerContainer",
            "BakingTrayContainer",
            "BakingDishContainer",
            "OvenChamberContainer",
            "SteamerContainer",
            "MixingBowlContainer",
            "BlenderJarContainer",
            "CuttingBoardSurface",
            "WorkspaceSurface",
            "StrainerContainer",
            "PlateContainer",
            "None",
        },
    },
    "CS005": {
        "name": "AgitateContent",
        "target_requirement": "IngredientContainer",
        "required_param": {"trajectory_type", "linear_speed_cm_s", "duration_s"},
        "param_schema": {
            "trajectory_type",
            "path_length_cm",
            "linear_speed_cm_s",
            "duration_s",
            "repetition_count",
        },
        "tool_allowed": {"SpoonTool", "SpatulaTool", "WhiskTool", "BlenderTool", "MixerTool"},
        "cont_allowed": {"MixingBowlContainer", "SaucepanContainer", "PotContainer", "BlenderJarContainer"},
    },
    "CS006": {
        "name": "BladeCut",
        "target_requirement": "IngredientContainer",
        "required_param": {"path_spacing_mm", "contact_depth_mm", "linear_speed_cm_s", "repetition_count"},
        "param_schema": {
            "path_spacing_mm",
            "contact_depth_mm",
            "linear_speed_cm_s",
            "contact_force_N",
            "repetition_count",
            "approach_angle_deg",
        },
        "tool_allowed": {"KnifeTool"},
        "cont_allowed": {"CuttingBoardSurface", "WorkspaceSurface"},
    },
    "CS007": {
        "name": "PeelSurface",
        "target_requirement": "IngredientContainer",
        "required_param": {"contact_depth_mm", "linear_speed_cm_s", "path_length_cm"},
        "param_schema": {"contact_depth_mm", "linear_speed_cm_s", "contact_force_N", "path_length_cm"},
        "tool_allowed": {"PeelerTool", "KnifeTool"},
        "cont_allowed": {"WorkspaceSurface", "CuttingBoardSurface"},
    },
    "CS008": {
        "name": "AbradeGrate",
        "target_requirement": "IngredientContainer",
        "required_param": {"outlet_diameter_mm", "linear_speed_cm_s", "duration_s"},
        "param_schema": {"outlet_diameter_mm", "contact_force_N", "linear_speed_cm_s", "duration_s"},
        "tool_allowed": {"GraterTool"},
        "cont_allowed": {"WorkspaceSurface", "MixingBowlContainer"},
    },
    "CS009": {
        "name": "CompressCrush",
        "target_requirement": "IngredientContainer",
        "required_param": {"contact_force_N", "contact_depth_mm", "repetition_count"},
        "param_schema": {"contact_force_N", "contact_depth_mm", "repetition_count", "duration_s"},
        "tool_allowed": {"CrusherTool", "MasherTool", "SpoonTool"},
        "cont_allowed": {"MixingBowlContainer", "WorkspaceSurface"},
    },
    "CS010": {
        "name": "KneadDeform",
        "target_requirement": "IngredientContainer",
        "required_param": {"contact_force_N", "path_length_cm", "repetition_count", "duration_s"},
        "param_schema": {"contact_force_N", "path_length_cm", "repetition_count", "duration_s"},
        "tool_allowed": {"MixerTool", "RobotGripperTool"},
        "cont_allowed": {"MixingBowlContainer", "WorkspaceSurface"},
    },
    "CS011": {
        "name": "ShapeFlattenRoll",
        "target_requirement": "IngredientContainer",
        "required_param": {"contact_force_N", "contact_depth_mm", "path_length_cm", "linear_speed_cm_s"},
        "param_schema": {"contact_force_N", "contact_depth_mm", "path_length_cm", "linear_speed_cm_s"},
        "tool_allowed": {"RollingPinTool", "RobotGripperTool"},
        "cont_allowed": {"WorkspaceSurface", "CuttingBoardSurface"},
    },
    "CS012": {
        "name": "SeparateLiquidSolid",
        "target_requirement": "IngredientContainer",
        "required_param": {"approach_angle_deg", "duration_s", "outlet_diameter_mm"},
        "param_schema": {"approach_angle_deg", "duration_s", "outlet_diameter_mm", "repetition_count"},
        "tool_allowed": {"StrainerTool", "LadleTool"},
        "cont_allowed": {"StrainerContainer", "PotContainer", "SaucepanContainer", "MixingBowlContainer"},
    },
    "CS013": {
        "name": "RinseWash",
        "target_requirement": "IngredientContainer",
        "required_param": {"payload_volume_ml", "linear_speed_cm_s", "duration_s"},
        "param_schema": {"payload_volume_ml", "linear_speed_cm_s", "duration_s"},
        "tool_allowed": {"RobotGripperTool", "StrainerTool"},
        "cont_allowed": {"StrainerContainer", "MixingBowlContainer", "WorkspaceSurface"},
    },
    "CS014": {
        "name": "CoverContain",
        "target_requirement": "ContainerOnly",
        "required_param": {"path_length_cm", "lid_gap_cm", "linear_speed_cm_s"},
        "param_schema": {"path_length_cm", "contact_force_N", "lid_gap_cm", "linear_speed_cm_s"},
        "tool_allowed": {"RobotGripperTool"},
        "cont_allowed": {
            "PanContainer",
            "PotContainer",
            "SaucepanContainer",
            "FryerContainer",
            "BakingTrayContainer",
            "BakingDishContainer",
            "OvenChamberContainer",
            "SteamerContainer",
            "MixingBowlContainer",
            "BlenderJarContainer",
            "CuttingBoardSurface",
            "WorkspaceSurface",
            "StrainerContainer",
            "PlateContainer",
            "None",
        },
    },
    "CS015": {
        "name": "WaitHold",
        "target_requirement": "IngredientContainer",
        "required_param": {"duration_s", "ambient_temperature_C", "environment_type"},
        "param_schema": {"duration_s", "ambient_temperature_C", "lid_gap_cm", "airflow_speed_cm_s", "environment_type"},
        "tool_allowed": {"None", "ThermometerTool"},
        "cont_allowed": {
            "PanContainer",
            "PotContainer",
            "SaucepanContainer",
            "FryerContainer",
            "BakingTrayContainer",
            "BakingDishContainer",
            "OvenChamberContainer",
            "SteamerContainer",
            "MixingBowlContainer",
            "BlenderJarContainer",
            "CuttingBoardSurface",
            "WorkspaceSurface",
            "StrainerContainer",
            "PlateContainer",
            "None",
        },
    },
    "CS016": {
        "name": "SenseCheck",
        "target_requirement": "IngredientContainer",
        "required_param": {"target_property", "lower_bound", "upper_bound"},
        "param_schema": {"target_property", "lower_bound", "upper_bound"},
        "tool_allowed": {"ThermometerTool", "MeasuringTool", "None"},
        "cont_allowed": {
            "PanContainer",
            "PotContainer",
            "SaucepanContainer",
            "FryerContainer",
            "BakingTrayContainer",
            "BakingDishContainer",
            "OvenChamberContainer",
            "SteamerContainer",
            "MixingBowlContainer",
            "BlenderJarContainer",
            "CuttingBoardSurface",
            "WorkspaceSurface",
            "StrainerContainer",
            "PlateContainer",
            "None",
        },
    },
    "CS017": {
        "name": "FractureOpen",
        "target_requirement": "IngredientContainer",
        "required_param": {"contact_force_N", "contact_depth_mm", "approach_angle_deg", "linear_speed_cm_s"},
        "param_schema": {"contact_force_N", "contact_depth_mm", "approach_angle_deg", "linear_speed_cm_s"},
        "tool_allowed": {"RobotGripperTool", "KnifeTool", "CrusherTool"},
        "cont_allowed": {"WorkspaceSurface", "MixingBowlContainer"},
    },
    "CS018": {
        "name": "SurfaceSpreadBrush",
        "target_requirement": "IngredientContainer",
        "required_param": {"payload_volume_ml", "path_length_cm", "linear_speed_cm_s"},
        "param_schema": {"payload_volume_ml", "path_length_cm", "linear_speed_cm_s", "contact_depth_mm"},
        "tool_allowed": {"BrushTool", "SpoonTool", "SpatulaTool"},
        "cont_allowed": {"WorkspaceSurface", "BakingTrayContainer", "PlateContainer", "MixingBowlContainer"},
    },
    "CS019": {
        "name": "DispenseExtrude",
        "target_requirement": "IngredientContainer",
        "required_param": {"payload_volume_ml", "outlet_diameter_mm", "linear_speed_cm_s", "duration_s"},
        "param_schema": {"payload_volume_ml", "outlet_diameter_mm", "linear_speed_cm_s", "duration_s", "trajectory_type"},
        "tool_allowed": {"SpoonTool", "LadleTool", "MeasuringTool"},
        "cont_allowed": {"WorkspaceSurface", "PlateContainer", "BakingTrayContainer", "MixingBowlContainer"},
    },
}


# ---------------------------------------------------------------------
# 2. Parsing DNA-style input
# ---------------------------------------------------------------------

def clean_value(value: Any) -> str:
    if value is None:
        return NULL
    value = str(value).strip()
    if value == "" or value.lower() in {"nan", "none", "null"}:
        return NULL
    return re.sub(r"\s+", " ", value)


def parse_tag_line(line: str) -> Dict[str, str]:
    """
    Parse one DNA-style line:
    [TAG] value [TAG2] value2 ...
    """
    pairs: Dict[str, str] = {}
    matches = list(re.finditer(r"\[([A-Z_]+)\]", line))
    for i, match in enumerate(matches):
        tag = match.group(1)
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(line)
        pairs[tag] = clean_value(line[start:end])
    return pairs


def i_id_to_ing_id(i_id: str) -> str:
    """
    I001 -> ING_1
    I010 -> ING_10
    """
    i_id = clean_value(i_id)
    if i_id == NULL:
        return NULL
    match = re.fullmatch(r"I(\d+)", i_id)
    if not match:
        raise ValueError(f"Invalid ingredient id: {i_id}")
    return f"ING_{int(match.group(1))}"


def target_ids_to_ing_set(target_ids: str) -> str:
    """
    I001, I002 -> {ING_1, ING_2}
    NULL -> {}
    """
    target_ids = clean_value(target_ids)
    if target_ids == NULL:
        return "{}"
    ids = [x.strip() for x in target_ids.split(",") if x.strip()]
    return "{" + ", ".join(i_id_to_ing_id(x) for x in ids) + "}"


def parse_dna_input(path: str) -> Dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")

    metadata: Dict[str, str] = {}
    ingredients: List[Dict[str, str]] = []
    steps: List[Dict[str, str]] = []
    operations: List[Dict[str, str]] = []

    metadata_tags = {
        "RECIPE_ID",
        "RECIPE_NAME",
        "LANGUAGE",
        "DIFFICULTY",
        "TYPE",
        "SUBTYPE",
        "PREPARATION_TIME",
        "RESTING_TIME",
        "COOKING_TIME",
        "PRICE",
        "PORTION",
        "NUMBER_OF_INGREDIENTS",
        "NUMBER_OF_PREP_STEPS",
        "AUTHOR",
        "SOURCE",
        "PHOTO_AUTHOR",
    }

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if any(line.startswith(f"[{tag}]") for tag in metadata_tags):
            data = parse_tag_line(line)
            for key, value in data.items():
                metadata[key.lower()] = value

        elif line.startswith("[INGREDIENT]"):
            data = parse_tag_line(line)
            ingredients.append(
                {
                    "ingredient_id": data.get("INGREDIENT_ID", NULL),
                    "ingredient_slot": data.get("INGREDIENT_SLOT", NULL),
                    "name": data.get("NAME", NULL),
                    "brand": data.get("BRAND", NULL),
                    "property": data.get("PROPERTY", NULL),
                    "quantity": data.get("QUANTITY", NULL),
                    "unit": data.get("UNIT", NULL),
                }
            )

        elif line.startswith("[STEP]"):
            data = parse_tag_line(line)
            steps.append(
                {
                    "step_id": data.get("STEP_ID", NULL),
                    "step_number": data.get("STEP_NUMBER", NULL),
                    "step_text": data.get("STEP_TEXT", NULL),
                }
            )

        elif line.startswith("[OPERATION]"):
            data = parse_tag_line(line)
            operations.append(
                {
                    "operation_id": data.get("OPERATION_ID", NULL),
                    "step_id": data.get("STEP_ID", NULL),
                    "rank": data.get("RANK", NULL),
                    "verb": data.get("VERB", NULL),
                    "phrase": data.get("PHRASE", NULL),
                    "target_ids": data.get("TARGET_IDS", NULL),
                    "object": data.get("OBJECT", NULL),
                    "tool": data.get("TOOL", NULL),
                    "modifier": data.get("MODIFIER", NULL),
                    "result_state": data.get("RESULT_STATE", NULL),
                    "unlisted_ingredients": data.get("UNLISTED_INGREDIENTS", NULL),
                }
            )

    operations.sort(key=lambda op: int(re.sub(r"\D", "", op["operation_id"]) or 0))

    return {
        "text": text,
        "metadata": metadata,
        "ingredients": ingredients,
        "steps": steps,
        "operations": operations,
    }


# ---------------------------------------------------------------------
# 3. Prompt generation
# ---------------------------------------------------------------------

def build_catalog_text() -> str:
    lines: List[str] = []

    for cs_id in sorted(SKILL_CATALOG.keys()):
        profile = SKILL_CATALOG[cs_id]
        lines.append(
            f"{cs_id} {profile['name']}: "
            f"TARGET_REQUIREMENT={profile['target_requirement']}; "
            f"REQUIRED_PARAM={{{', '.join(sorted(profile['required_param']))}}}; "
            f"PARAM_SCHEMA={{{', '.join(sorted(profile['param_schema']))}}}; "
            f"TOOL_ALLOWED={{{', '.join(sorted(profile['tool_allowed']))}}}; "
            f"CONT_ALLOWED={{{', '.join(sorted(profile['cont_allowed']))}}}"
        )

    return "\n".join(lines)


def build_ingredients_text(ingredients: List[Dict[str, str]]) -> str:
    lines: List[str] = []

    for item in ingredients:
        ing_id = i_id_to_ing_id(item["ingredient_id"])
        lines.append(
            f'{ing_id} = <slot={item["ingredient_slot"]}, '
            f'name="{item["name"]}", quantity={item["quantity"]}, unit="{item["unit"]}">'
        )

    return "\n".join(lines)


def build_operations_text(operations: List[Dict[str, str]]) -> str:
    lines: List[str] = []

    for op in operations:
        lines.append(
            f'{op["operation_id"]} | '
            f'verb={op["verb"]} | '
            f'phrase={op["phrase"]} | '
            f'target_ing={target_ids_to_ing_set(op["target_ids"])} | '
            f'object={op["object"]} | '
            f'tool={op["tool"]} | '
            f'modifier={op["modifier"]} | '
            f'result_state={op["result_state"]} | '
            f'unlisted_ingredients={op["unlisted_ingredients"]}'
        )

    return "\n".join(lines)


STRICT_OUTPUT_TEMPLATE = """CIBOLINGUA_EXECUTION_PLAN {
  PLAN_ID = "${RECIPE_ID}"
  RECIPE_ID = "${RECIPE_ID}"
  LANGUAGE = "${LANGUAGE}"

  INGREDIENTS = {
    ING_1 = <slot=1, name="...", quantity=..., unit="...", physical_form=...>
    ING_2 = <slot=2, name="...", quantity=..., unit="...", physical_form=...>
  }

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

  EP = <A_1, A_2, ..., A_N>

  A_1 {
 OPERATION_ID = "${OPERATION_ID}"
 CS_1 = ${CS_ID}
 CS_NAME_1 = "${COOKING_SKILL_PROFILE_NAME}"
 TREQ_1 = TARGET_REQUIREMENT(CS_1)

 IN_ING_1 = {${INPUT_INGREDIENTS}}
 IN_CONT_1 = ${INPUT_CONTAINER_OR_None}
 TOOL_1 = ${TOOL_CLASS_OR_None}
 CONT_1 = ${CONTAINER_CLASS_OR_None}

 THETA_1 = {
 ${PARAM_NAME} = ${PARAM_VALUE}
 ${PARAM_NAME} = ${PARAM_VALUE}
 }

 A_1 = CS_1(
 IN_ING_1,
 IN_CONT_1,
 THETA_1,
 TOOL_1,
 CONT_1
 ) -> <OUT_ING_1, OUT_CONT_1>
 }

A_2 {
 OPERATION_ID = "${OPERATION_ID}"
 CS_2 = ${CS_ID}
 CS_NAME_2 = "${COOKING_SKILL_PROFILE_NAME}"
 TREQ_2 = TARGET_REQUIREMENT(CS_2)

 IN_ING_2 = {${INPUT_INGREDIENTS_OR_PREVIOUS_OUTPUT}}
 IN_CONT_2 = ${INPUT_CONTAINER_OR_PREVIOUS_OUTPUT}
 TOOL_2 = ${TOOL_CLASS_OR_None}
 CONT_2 = ${CONTAINER_CLASS_OR_None}

 THETA_2 = {
 ${PARAM_NAME} = ${PARAM_VALUE}
 ${PARAM_NAME} = ${PARAM_VALUE}
 }

 A_2 = CS_2(
 IN_ING_2,
 IN_CONT_2,
 THETA_2,
 TOOL_2,
 CONT_2
 ) -> <OUT_ING_2, OUT_CONT_2>
 }
}"""


def build_final_output_prompt(parsed: Dict[str, Any], language: str) -> str:
    recipe_id = parsed["metadata"].get("recipe_id", "${RECIPE_ID}")
    recipe_name = parsed["metadata"].get("recipe_name", "NULL")
    action_count = len(parsed["operations"])

    return f"""You are generating the final fine-tune output for CiboLingua.

Task:
Convert the given DNA-style operation annotations into one strict CIBOLINGUA_EXECUTION_PLAN.

Output requirements:
1. Output ONLY the final CIBOLINGUA_EXECUTION_PLAN block.
2. Do not output CSV.
3. Do not output markdown.
4. Do not output explanations.
5. Do not add extra sections.
6. Do not add extra fields.
7. Do not change the field names.
8. Do not change the text structure.
9. Do not add validation reports or comments.
10. The output must be a single CIBOLINGUA_EXECUTION_PLAN block.

The output must strictly follow this format:

{STRICT_OUTPUT_TEMPLATE}

Expansion rules:
1. Replace ${{RECIPE_ID}} with "{recipe_id}".
2. Replace ${{LANGUAGE}} with "{language}".
3. Generate A_1, A_2, A_3, ... in the exact operation order.
4. The number of A_J blocks must be exactly {action_count}.
5. EP must list all actions in order: <A_1, A_2, ..., A_{action_count}>.
6. For each action, use the exact corresponding OPERATION_ID.
7. CS_J must be selected only from CS001 to CS019 in the algebra catalog.
8. CS_NAME_J must exactly match the selected CS_ID.
9. TREQ_J must always be written as TARGET_REQUIREMENT(CS_J).
10. TOOL_J must use only ToolClass IDs from the algebra catalog, or None.
11. CONT_J must use only ContainerClass IDs from the algebra catalog, or None.
12. THETA_J must use only parameters allowed by PARAM_SCHEMA(CS_J).
13. THETA_J must include all REQUIRED_PARAM(CS_J).
14. Do not invent new parameters.
15. Do not use natural-language tool names in TOOL_J.
16. Do not use natural-language container names in CONT_J.
17. Use ING_1, ING_2, ... in IN_ING_J.
18. Use OUT_ING_J and OUT_CONT_J exactly in the function return.
19. INGREDIENTS must include all recipe ingredients in order.
20. RESOURCES TOOL is a merged resource-type set: list each distinct TOOL_J value used by the action blocks exactly once, in first-use order.
21. RESOURCES CONTAINER is a merged resource-type set: list each distinct CONT_J value used by the action blocks exactly once, in first-use order.
22. In RESOURCES, write only bare class IDs such as KnifeTool, SpoonTool, MixingBowlContainer, or None.
23. Never write TOOL_1 = ..., TOOL_2 = ..., CONT_1 = ..., or CONT_2 = ... inside RESOURCES.
24. Do not repeat a tool or container class inside RESOURCES.
25. Action blocks must still retain their required TOOL_J and CONT_J fields.

Allowed CookingSkillProfile algebra catalog:
{build_catalog_text()}

Recipe:
RECIPE_ID = {recipe_id}
RECIPE_NAME = {recipe_name}
LANGUAGE = {language}

Ingredients:
{build_ingredients_text(parsed["ingredients"])}

Operations:
{build_operations_text(parsed["operations"])}

Now output only the final CIBOLINGUA_EXECUTION_PLAN:
"""


# ---------------------------------------------------------------------
# 4. Output validation and JSONL packaging
# ---------------------------------------------------------------------

def count_input_operations(parsed: Dict[str, Any]) -> int:
    return len(parsed["operations"])


def extract_ep_actions(output_text: str) -> List[str]:
    match = re.search(r"EP\s*=\s*<([^>]*)>", output_text)
    if not match:
        return []
    return [x.strip() for x in match.group(1).split(",") if x.strip()]



def ordered_unique(values: List[str]) -> List[str]:
    """Return values without duplicates while preserving first-use order."""
    return list(dict.fromkeys(values))


def extract_merged_resources(output_text: str) -> tuple[List[str], List[str], List[str]]:
    """
    Extract merged resource sets from RESOURCES.

    Required form:
      TOOL = {
        KnifeTool
        SpoonTool
      }

      CONTAINER = {
        CuttingBoardSurface
        MixingBowlContainer
      }

    Numbered declarations and assignment syntax are not allowed here.
    """
    errors: List[str] = []
    match = re.search(
        r"RESOURCES\s*=\s*\{\s*"
        r"TOOL\s*=\s*\{(?P<tools>.*?)\}\s*"
        r"CONTAINER\s*=\s*\{(?P<containers>.*?)\}\s*"
        r"\}",
        output_text,
        flags=re.S,
    )
    if not match:
        return [], [], ["RESOURCES must contain TOOL and CONTAINER merged sets in the required order."]

    def parse_entries(body: str, kind: str) -> List[str]:
        entries: List[str] = []
        for raw_line in body.splitlines():
            value = raw_line.strip()
            if not value:
                continue
            if "=" in value:
                errors.append(
                    f"RESOURCES {kind} must contain bare class IDs only; assignment found: {value}"
                )
                continue
            if re.fullmatch(rf"{kind}_\d+", value):
                errors.append(
                    f"RESOURCES {kind} must not contain numbered per-action identifiers: {value}"
                )
                continue
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value):
                errors.append(f"Invalid RESOURCES {kind} entry: {value}")
                continue
            entries.append(value)
        return entries

    tools = parse_entries(match.group("tools"), "TOOL")
    containers = parse_entries(match.group("containers"), "CONTAINER")
    return tools, containers, errors


def extract_action_resource_values(output_text: str, prefix: str) -> List[str]:
    """Extract TOOL_J or CONT_J action-level values in numeric action order."""
    ep_pos = output_text.find("EP =")
    action_text = output_text[ep_pos:] if ep_pos >= 0 else output_text
    pattern = re.compile(
        rf"^\s*{prefix}_(\d+)\s*=\s*([A-Za-z][A-Za-z0-9_]*)\s*$",
        flags=re.M,
    )
    indexed = [(int(m.group(1)), m.group(2)) for m in pattern.finditer(action_text)]
    indexed.sort(key=lambda item: item[0])
    return [value for _, value in indexed]


def validate_output_text(output_text: str, expected_actions: int | None = None) -> List[str]:
    errors: List[str] = []
    stripped = output_text.strip()

    if not stripped.startswith("CIBOLINGUA_EXECUTION_PLAN {"):
        errors.append("Output must start with: CIBOLINGUA_EXECUTION_PLAN {")

    if not stripped.endswith("}"):
        errors.append("Output must end with: }")

    forbidden_markers = [
        "```",
        "operation_id,action_id,cs_id",
        "CSV",
        "Here is",
        "Explanation",
        "Validation",
    ]
    for marker in forbidden_markers:
        if marker in output_text:
            errors.append(f"Forbidden marker found: {marker}")

    required_top_level = [
        "PLAN_ID =",
        "RECIPE_ID =",
        "LANGUAGE =",
        "INGREDIENTS = {",
        "RESOURCES = {",
        "TOOL = {",
        "CONTAINER = {",
        "EP = <",
    ]
    for token in required_top_level:
        if token not in output_text:
            errors.append(f"Missing required top-level token: {token}")

    resource_tools, resource_containers, resource_errors = extract_merged_resources(output_text)
    errors.extend(resource_errors)

    if len(resource_tools) != len(set(resource_tools)):
        errors.append("RESOURCES TOOL contains duplicate resource classes.")
    if len(resource_containers) != len(set(resource_containers)):
        errors.append("RESOURCES CONTAINER contains duplicate resource classes.")

    allowed_tools = {"None"} | {
        value
        for profile in SKILL_CATALOG.values()
        for value in profile["tool_allowed"]
    }
    allowed_containers = {"None"} | {
        value
        for profile in SKILL_CATALOG.values()
        for value in profile["cont_allowed"]
    }

    for value in resource_tools:
        if value not in allowed_tools:
            errors.append(f"Unknown tool class in RESOURCES TOOL: {value}")
    for value in resource_containers:
        if value not in allowed_containers:
            errors.append(f"Unknown container class in RESOURCES CONTAINER: {value}")

    action_tools = extract_action_resource_values(output_text, "TOOL")
    action_containers = extract_action_resource_values(output_text, "CONT")
    expected_resource_tools = ordered_unique(action_tools)
    expected_resource_containers = ordered_unique(action_containers)

    if resource_tools != expected_resource_tools:
        errors.append(
            "RESOURCES TOOL must contain each distinct action-level TOOL_J value exactly once "
            f"in first-use order. Expected {expected_resource_tools}, got {resource_tools}"
        )
    if resource_containers != expected_resource_containers:
        errors.append(
            "RESOURCES CONTAINER must contain each distinct action-level CONT_J value exactly once "
            f"in first-use order. Expected {expected_resource_containers}, got {resource_containers}"
        )

    ep_actions = extract_ep_actions(output_text)
    if expected_actions is not None:
        expected_ep = [f"A_{i}" for i in range(1, expected_actions + 1)]
        if ep_actions != expected_ep:
            errors.append(f"EP action sequence mismatch. Expected {expected_ep}, got {ep_actions}")

    action_block_pattern = re.compile(r"(^|\n)A_(\d+)\s*\{")
    found_actions = [int(m.group(2)) for m in action_block_pattern.finditer(output_text)]

    # A_1 may be indented with two spaces in the required template.
    action_block_pattern_indented = re.compile(r"(^|\n)\s+A_(\d+)\s*\{")
    found_actions += [int(m.group(2)) for m in action_block_pattern_indented.finditer(output_text)]
    found_actions = sorted(set(found_actions))

    if expected_actions is not None:
        expected = list(range(1, expected_actions + 1))
        if found_actions != expected:
            errors.append(f"Action block sequence mismatch. Expected {expected}, got {found_actions}")

    if expected_actions is not None:
        for j in range(1, expected_actions + 1):
            required_tokens = [
                f"CS_{j} =",
                f"CS_NAME_{j} =",
                f"TREQ_{j} = TARGET_REQUIREMENT(CS_{j})",
                f"IN_ING_{j} =",
                f"IN_CONT_{j} =",
                f"TOOL_{j} =",
                f"CONT_{j} =",
                f"THETA_{j} = {{",
                f"A_{j} = CS_{j}(",
                f") -> <OUT_ING_{j}, OUT_CONT_{j}>",
            ]
            for token in required_tokens:
                if token not in output_text:
                    errors.append(f"A_{j}: missing token: {token}")

    return errors


def make_prompt(args: argparse.Namespace) -> None:
    parsed = parse_dna_input(args.dna_input)
    prompt = build_final_output_prompt(parsed, language=args.language)
    Path(args.prompt_output).write_text(prompt, encoding="utf-8")
    print(f"Wrote final-output prompt: {args.prompt_output}")


def validate_output(args: argparse.Namespace) -> None:
    output_text = Path(args.output_txt).read_text(encoding="utf-8")

    expected_actions = None
    if args.dna_input:
        parsed = parse_dna_input(args.dna_input)
        expected_actions = count_input_operations(parsed)

    errors = validate_output_text(output_text, expected_actions=expected_actions)

    if errors:
        print("VALIDATION FAILED")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)

    print("VALIDATION PASSED")


def make_jsonl(args: argparse.Namespace) -> None:
    dna_text = Path(args.dna_input).read_text(encoding="utf-8")
    output_text = Path(args.model_output).read_text(encoding="utf-8")
    parsed = parse_dna_input(args.dna_input)

    errors = validate_output_text(
        output_text,
        expected_actions=count_input_operations(parsed),
    )
    if errors:
        print("JSONL CREATION FAILED: model output is invalid")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)

    sample = {
        "instruction": (
            "Convert the CiboLingua DNA Style V2 input into a strict "
            "CIBOLINGUA_EXECUTION_PLAN. Output only the formal plan block. "
            "In RESOURCES, merge identical tool and container classes: list each "
            "distinct action-level TOOL_J and CONT_J value exactly once in first-use "
            "order, using bare class IDs and no numbered resource assignments."
        ),
        "input": dna_text,
        "output": output_text,
    }

    Path(args.output_jsonl).write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote fine-tune JSONL: {args.output_jsonl}")


# ---------------------------------------------------------------------
# 5. CLI
# ---------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="CiboLingua strict final-output construction skill.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p1 = subparsers.add_parser("make-prompt", help="Generate a strict final-output prompt for the LLM.")
    p1.add_argument("--dna_input", required=True, help="Path to DNA-style input text file.")
    p1.add_argument("--prompt_output", required=True, help="Path to write the LLM prompt.")
    p1.add_argument("--language", default="French", help="Language value for the output plan.")
    p1.set_defaults(func=make_prompt)

    p2 = subparsers.add_parser("validate-output", help="Validate strict CIBOLINGUA_EXECUTION_PLAN structure.")
    p2.add_argument("--output_txt", required=True, help="Path to LLM-generated model output text.")
    p2.add_argument("--dna_input", default=None, help="Optional DNA input; if provided, checks A_J count.")
    p2.set_defaults(func=validate_output)

    p3 = subparsers.add_parser("make-jsonl", help="Package DNA input and model output into one fine-tune JSONL sample.")
    p3.add_argument("--dna_input", required=True, help="Path to DNA-style input text file.")
    p3.add_argument("--model_output", required=True, help="Path to strict CIBOLINGUA_EXECUTION_PLAN output text.")
    p3.add_argument("--output_jsonl", required=True, help="Path to write JSONL fine-tune sample.")
    p3.set_defaults(func=make_jsonl)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
