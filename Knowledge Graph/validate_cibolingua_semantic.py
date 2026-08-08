#!/usr/bin/env python3
"""Validate CiboLingua semantic KG for grammar-level consistency.

Usage:
  python validate_cibolingua_semantic_kg_ordered.py [kg.ttl] [report.md]
"""
from pathlib import Path
import sys
import re
import rdflib
from rdflib import Graph, Namespace, RDF, RDFS, OWL, URIRef

C = Namespace('http://example.org/cibolingua#')

KG_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('cibolingua_semantic_kg_word_logic_corrected_ordered.ttl')
REPORT_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('cibolingua_semantic_kg_ordered_validation_report.md')

def q(term):
    if isinstance(term, URIRef) and str(term).startswith(str(C)):
        return 'cibo:' + str(term).split('#', 1)[1]
    return str(term)

def has_type(g, node, cls):
    return (node, RDF.type, cls) in g

def first(g, s, p):
    vals = list(g.objects(s, p))
    return vals[0] if vals else None

def validate(path):
    errors = []
    warnings = []
    g = Graph()
    try:
        g.parse(str(path), format='turtle')
    except Exception as e:
        return None, [f'RDF/Turtle parse failed: {e}'], []

    skills = [C[f'CS{i:03d}'] for i in range(1,20)]
    expected_prop_order = [
        'HV_ALLOWED', 'TARGET_REQUIREMENT', 'PHYS_ALLOWED', 'PARAM_SCHEMA', 'REQUIRED_PARAM',
        'TOOL_ALLOWED', 'CONT_ALLOWED', 'AFFECT_IP', 'AFFECT_CP',
        'hasInvariantExpression', 'hasOutputRuleExpression'
    ]

    # Check ordered profile blocks in file text.
    text = path.read_text(encoding='utf-8')
    profile_order = re.findall(r'^cibo:(CS\d{3})\s+a\s+cibo:CookingSkillProfile,', text, flags=re.MULTILINE)
    if profile_order != [f'CS{i:03d}' for i in range(1,20)]:
        errors.append('CookingSkillProfile blocks are not ordered exactly as CS001-CS019 in the Turtle file.')
    # Check property declaration order within each profile block.
    for sid in [f'CS{i:03d}' for i in range(1,20)]:
        m = re.search(rf'^cibo:{sid}\s+a\s+cibo:CookingSkillProfile,[\s\S]*?\.\n', text, flags=re.MULTILINE)
        if not m:
            errors.append(f'{sid} profile block not found as a standalone subject block.')
            continue
        block = m.group(0)
        seen = re.findall(r'\n\s+cibo:([A-Za-z_]+)\s', block)
        # Ignore empty AFFECT_CP if it is not present; otherwise require relative order.
        order_positions = [expected_prop_order.index(p) for p in seen if p in expected_prop_order]
        if order_positions != sorted(order_positions):
            errors.append(f'{sid} profile property declarations do not follow the shared template order.')

    # Coverage and required profile properties.
    for s in skills:
        if (s, RDF.type, C.CookingSkillProfile) not in g:
            errors.append(f'{q(s)} is missing rdf:type cibo:CookingSkillProfile')
            continue
        for p in [C.HV_ALLOWED, C.TARGET_REQUIREMENT, C.PARAM_SCHEMA, C.TOOL_ALLOWED, C.CONT_ALLOWED, C.hasInvariantExpression, C.hasOutputRuleExpression]:
            if not list(g.objects(s, p)):
                errors.append(f'{q(s)} missing {q(p)}')
        target_for_required = first(g, s, C.TARGET_REQUIREMENT)
        if target_for_required != C.ContainerOnly and not list(g.objects(s, C.PHYS_ALLOWED)):
            errors.append(f'{q(s)} missing cibo:PHYS_ALLOWED for an ingredient-consuming target requirement')
        if len(list(g.objects(s, C.TARGET_REQUIREMENT))) != 1:
            errors.append(f'{q(s)} must have exactly one cibo:TARGET_REQUIREMENT')

    # Target-requirement satisfiability against CONT_ALLOWED.
    for s in skills:
        target = first(g, s, C.TARGET_REQUIREMENT)
        conts = set(g.objects(s, C.CONT_ALLOWED))
        phys = set(g.objects(s, C.PHYS_ALLOWED))
        if target == C.IngredientOnly:
            if C.None_ in conts: # not used; rdflib Namespace cannot make None_ automatically here
                pass
        # Use explicit URI for cibo:None.
        none = C['None']
        if target == C.IngredientOnly:
            if none not in conts:
                errors.append(f'{q(s)} is IngredientOnly but CONT_ALLOWED does not contain cibo:None; TARGET_VALIDATE would be unsatisfiable.')
            if not phys:
                errors.append(f'{q(s)} is IngredientOnly but PHYS_ALLOWED is empty.')
        elif target == C.ContainerOnly:
            if not any(c != none for c in conts):
                errors.append(f'{q(s)} is ContainerOnly but has no concrete ContainerClass in CONT_ALLOWED.')
        elif target == C.IngredientContainer:
            if not phys:
                errors.append(f'{q(s)} is IngredientContainer but PHYS_ALLOWED is empty.')
            if not any(c != none for c in conts):
                errors.append(f'{q(s)} is IngredientContainer but has no concrete ContainerClass in CONT_ALLOWED.')
        elif target is not None:
            errors.append(f'{q(s)} has unknown TARGET_REQUIREMENT value {q(target)}')

    # REQUIRED_PARAM subset and parameter domains.
    for s in skills:
        allowed = set(g.objects(s, C.PARAM_SCHEMA))
        required = set(g.objects(s, C.REQUIRED_PARAM))
        for p in sorted(required - allowed, key=q):
            errors.append(f'{q(s)} REQUIRED_PARAM {q(p)} is not in PARAM_SCHEMA')
        for p in sorted(allowed, key=q):
            if not list(g.objects(p, C.PARAM_DOMAIN)):
                errors.append(f'{q(s)} PARAM_SCHEMA parameter {q(p)} has no PARAM_DOMAIN')

    # Allowed-value typing.
    type_rules = [
        (C.PHYS_ALLOWED, C.PhysicalCategory, 'PHYS_ALLOWED'),
        (C.TOOL_ALLOWED, C.ToolClass, 'TOOL_ALLOWED'),
        (C.CONT_ALLOWED, C.ContainerClass, 'CONT_ALLOWED'),
        (C.AFFECT_IP, C.IngredientOutputProperty, 'AFFECT_IP'),
        (C.AFFECT_CP, C.ContainerOutputProperty, 'AFFECT_CP'),
    ]
    none = C['None']
    for s in skills:
        for prop, cls, name in type_rules:
            for obj in g.objects(s, prop):
                if obj == none and name in ('TOOL_ALLOWED', 'CONT_ALLOWED'):
                    continue
                if (obj, RDF.type, cls) not in g:
                    errors.append(f'{q(s)} {name} object {q(obj)} is not typed as {q(cls)}')

    # Output schema closure.
    for s in skills:
        affect_ip = set(g.objects(s, C.AFFECT_IP))
        affect_cp = set(g.objects(s, C.AFFECT_CP))
        out_exprs = list(g.objects(s, C.hasOutputRuleExpression))
        for expr in out_exprs:
            for ass in g.objects(expr, C.hasPropertyAssignment):
                for ip in g.objects(ass, C.assignsIngredientProperty):
                    if ip not in affect_ip:
                        errors.append(f'{q(ass)} assigns ingredient property {q(ip)} outside {q(s)} AFFECT_IP')
                for cp in g.objects(ass, C.assignsContainerProperty):
                    if cp not in affect_cp:
                        errors.append(f'{q(ass)} assigns container property {q(cp)} outside {q(s)} AFFECT_CP')

    # Expression typing.
    for p in [C.usesFunctionSymbol, C.sourceFunctionSymbol]:
        for subj, obj in g.subject_objects(p):
            if (obj, RDF.type, C.FunctionSymbol) not in g:
                errors.append(f'{q(subj)} {q(p)} object {q(obj)} is not typed cibo:FunctionSymbol')
    for subj, obj in g.subject_objects(C.hasOperator):
        if (obj, RDF.type, C.Operator) not in g:
            errors.append(f'{q(subj)} hasOperator object {q(obj)} is not typed cibo:Operator')

    # Domain/range coverage for properties used in expression graph.
    for p in [C.belongsToSkill, C.hasOperator, C.sourceFunctionSymbol, C.sourceObjectVariable, C.sourceParameter, C.targetObjectVariable, C.usesFunctionSymbol, C.usesIngredientProperty, C.usesContainerProperty, C.usesParameter]:
        if not list(g.objects(p, RDFS.domain)):
            errors.append(f'{q(p)} lacks rdfs:domain')
        if not list(g.objects(p, RDFS.range)):
            errors.append(f'{q(p)} lacks rdfs:range')

    # Raw literal formula checks.
    for p in [C.INVARIANT, C.OUTPUT_RULE]:
        raw_count = len(list(g.triples((None, p, None))))
        if raw_count:
            errors.append(f'{q(p)} raw literal triples still present: {raw_count}')
    if len(list(g.triples((None, RDFS.comment, None)))):
        warnings.append(f'rdfs:comment triples present: {len(list(g.triples((None, RDFS.comment, None))))}')
    if len(list(g.triples((None, RDFS.label, None)))):
        warnings.append(f'rdfs:label triples present: {len(list(g.triples((None, RDFS.label, None))))}')

    # Open-set warnings.
    if len(list(g.subjects(RDF.type, C.IngredientInstance))) == 0:
        warnings.append('IngredientInstance is a runtime/open set; no concrete instances are enumerated in the grammar KG.')
    if len(list(g.subjects(RDF.type, C.NutritionProperty))) == 0:
        warnings.append('NutritionProperty is a runtime/open set; no concrete instances are enumerated in the grammar KG.')

    stats = {
        'triples': len(g),
        'CookingSkillProfiles': len(list(g.subjects(RDF.type, C.CookingSkillProfile))),
        'HumanCookingVerbs': len(list(g.subjects(RDF.type, C.HumanCookingVerb))),
        'Parameters': len(list(g.subjects(RDF.type, C.Parameter))),
        'ToolClasses': len(list(g.subjects(RDF.type, C.ToolClass))),
        'ContainerClasses': len(list(g.subjects(RDF.type, C.ContainerClass))),
        'IngredientOutputProperties': len(list(g.subjects(RDF.type, C.IngredientOutputProperty))),
        'ContainerOutputProperties': len(list(g.subjects(RDF.type, C.ContainerOutputProperty))),
        'InvariantExpressions': len(list(g.subjects(RDF.type, C.InvariantExpression))),
        'OutputRuleExpressions': len(list(g.subjects(RDF.type, C.OutputRuleExpression))),
        'ConstraintAtoms': len(list(g.subjects(RDF.type, C.ConstraintAtom))),
        'PropertyAssignments': len(list(g.subjects(RDF.type, C.PropertyAssignment))),
        'ParameterDomains': len(list(g.subjects(RDF.type, C.ParameterDomain))),
    }
    return stats, errors, warnings

def write_report(path, stats, errors, warnings):
    lines = ['# CiboLingua Semantic KG Validation Report', '']
    if stats is None:
        lines += ['## Result', '', 'RDF/Turtle parse: FAIL', '']
    else:
        lines += ['## Result', '', 'RDF/Turtle parse: PASS', '']
        lines += ['## Statistics', '']
        for k, v in stats.items():
            lines.append(f'- {k}: {v}')
        lines.append('')
    lines += ['## Summary', '', f'- Hard errors: {len(errors)}', f'- Warnings: {len(warnings)}', f'- Overall: {"PASS" if not errors else "NOT FULL PASS"}', '']
    lines += ['## Hard Errors', '']
    lines += [f'- {e}' for e in errors] if errors else ['None.']
    lines += ['', '## Warnings', '']
    lines += [f'- {w}' for w in warnings] if warnings else ['None.']
    lines += ['', '## Validation Scope', '', '- RDF/Turtle parseability', '- CS001-CS019 coverage and ordered profile block layout', '- Shared CookingSkillProfile property template order', '- TARGET_REQUIREMENT satisfiability under TARGET_VALIDATE', '- REQUIRED_PARAM subset of PARAM_SCHEMA', '- PARAM_DOMAIN completeness', '- Tool/container/physical/property typing', '- Output assignment closure under AFFECT_IP/AFFECT_CP', '- FunctionSymbol and Operator typing in expression graph', '- rdfs:domain/rdfs:range coverage for expression-level properties', '- Absence of raw INVARIANT / OUTPUT_RULE literal triples']
    path.write_text('\n'.join(lines), encoding='utf-8')

if __name__ == '__main__':
    stats, errors, warnings = validate(KG_PATH)
    write_report(REPORT_PATH, stats, errors, warnings)
    print(f'Hard errors: {len(errors)}')
    print(f'Warnings: {len(warnings)}')
    print('Overall:', 'PASS' if not errors else 'NOT FULL PASS')
    print('Report:', REPORT_PATH)
