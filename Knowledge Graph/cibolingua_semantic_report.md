# CiboLingua Semantic KG Validation Report

## Result

RDF/Turtle parse: PASS

## Statistics

- triples: 4607
- CookingSkillProfiles: 19
- HumanCookingVerbs: 247
- Parameters: 23
- ToolClasses: 18
- ContainerClasses: 14
- IngredientOutputProperties: 18
- ContainerOutputProperties: 5
- InvariantExpressions: 19
- OutputRuleExpressions: 19
- ConstraintAtoms: 54
- PropertyAssignments: 109
- ParameterDomains: 23

## Summary

- Hard errors: 0
- Warnings: 2
- Overall: PASS

## Hard Errors

None.

## Warnings

- IngredientInstance is a runtime/open set; no concrete instances are enumerated in the grammar KG.
- NutritionProperty is a runtime/open set; no concrete instances are enumerated in the grammar KG.

## Validation Scope

- RDF/Turtle parseability
- CS001-CS019 coverage and ordered profile block layout
- Shared CookingSkillProfile property template order
- TARGET_REQUIREMENT satisfiability under TARGET_VALIDATE
- REQUIRED_PARAM subset of PARAM_SCHEMA
- PARAM_DOMAIN completeness
- Tool/container/physical/property typing
- Output assignment closure under AFFECT_IP/AFFECT_CP
- FunctionSymbol and Operator typing in expression graph
- rdfs:domain/rdfs:range coverage for expression-level properties
- Absence of raw INVARIANT / OUTPUT_RULE literal triples