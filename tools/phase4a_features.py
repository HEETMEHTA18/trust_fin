#!/usr/bin/env python3
"""Phase-4A feature library (verbatim port from the executed Phase-4A notebook).

Every function below is copied from
`notebooks/Phase4A_TrustFin_Execution_Verification_and_Financial_Grounding.ipynb`
(cells 9, 15, 17, 21). It contains no training code and no label-derived
predictor: it only turns *model outputs* + *input evidence text* into the
inference-time feature interface consumed by Phase-4B/4B.1.

`tools/test_phase4a_features.py` asserts this port reproduces the frozen
Phase-4A review package on the 883-record development set.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np

TRUE = {"1", "true", "yes", "t"}


def as_bool(x):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    try:
        import pandas as pd
        if pd.isna(x):
            return False
    except Exception:
        pass
    if isinstance(x, (int, float, np.number)):
        return bool(x) if np.isfinite(x) else False
    return str(x).strip().lower() in TRUE


def safe_num(x):
    try:
        if x is None:
            return None
        try:
            import pandas as pd
            if pd.isna(x):
                return None
        except Exception:
            pass
        t = str(x).strip().replace(",", "").replace("$", "")
        if not t:
            return None
        pct = t.endswith("%")
        if pct:
            t = t[:-1]
        n = float(t)
        return n / 100.0 if pct else n
    except Exception:
        return None


def near_equal(x, y, atol=1e-4, rtol=1e-3):
    if str(x).strip().lower() == str(y).strip().lower():
        return True
    a, b = safe_num(x), safe_num(y)
    return a is not None and b is not None and bool(np.isclose(a, b, atol=atol, rtol=rtol))


VALID_OPERATIONS = {'add', 'subtract', 'multiply', 'divide', 'greater', 'exp',
                    'table_sum', 'table_average', 'table_max', 'table_min'}
# String-level structure validation, not a replacement for official eval_program.
ATOM_RE = re.compile(r'^(?:#\d+|const_[-+]?\d+(?:\.\d+)?|[-+]?(?:\d+(?:\.\d+)?|\.\d+)%?)$', re.I)
STEP_RE = re.compile(r'^([A-Za-z_][A-Za-z_0-9]*)\s*\((.*)\)$', re.S)
LITERAL_RE = re.compile(r'^[-+]?(?:\d+(?:\.\d+)?|\.\d+)%?$')
CONST_RE = re.compile(r'^const_[-+]?\d+(?:\.\d+)?$', re.I)
REF_RE = re.compile(r'^#(\d+)$')


def split_top_level(s: str, delimiter=','):
    chunks = []
    start = 0
    level = 0
    for i, ch in enumerate(s):
        if ch == '(':
            level += 1
        elif ch == ')':
            level -= 1
        elif ch == delimiter and level == 0:
            chunks.append(s[start:i].strip())
            start = i + 1
        if level < 0:
            return None
    if level != 0:
        return None
    chunks.append(s[start:].strip())
    return chunks


def parse_steps(program):
    if not isinstance(program, str) or not program.strip():
        return [], ['missing_program']
    parts = split_top_level(program)
    if not parts:
        return [], ['unbalanced_parentheses']
    steps = []
    issues = []
    for i, part in enumerate(parts):
        match = STEP_RE.fullmatch(part)
        if not match:
            issues.append('step_syntax')
            continue
        op = match.group(1).lower()
        args = split_top_level(match.group(2))
        if not args or len(args) == 0 or any(not x for x in args):
            issues.append('arguments_syntax')
            continue
        if op not in VALID_OPERATIONS:
            issues.append('unknown_operator')
        if op in {'add', 'subtract', 'multiply', 'divide', 'greater', 'exp'} and len(args) != 2:
            issues.append('arithmetic_arity')
        if op.startswith('table_') and len(args) != 2:
            issues.append('table_arity')
        for arg in args:
            if op.startswith('table_'):
                if not arg.strip():
                    issues.append('empty_table_operand')
            else:
                if not ATOM_RE.fullmatch(arg):
                    issues.append('unsupported_operand_token')
                m = REF_RE.fullmatch(arg)
                if m and int(m.group(1)) >= i:
                    issues.append('invalid_forward_reference')
        if op == 'divide' and len(args) == 2 and safe_num(args[1]) == 0:
            issues.append('literal_zero_denominator')
        steps.append({'step': i, 'operator': op, 'arguments': args})
    return steps, sorted(set(issues))


def program_features(p):
    steps, issues = parse_steps(p)
    args = [x for s in steps for x in s['arguments']]
    literals = [x for x in args if LITERAL_RE.fullmatch(x)]
    ops = [s['operator'] for s in steps]
    refs = [x for x in args if REF_RE.fullmatch(x)]
    return {
        'program_step_count': len(steps),
        'program_operator_count': len(ops),
        'program_operators': '|'.join(ops),  # descriptive, not a numeric risk input
        'program_operand_count': len(args),
        'program_literal_count': len(literals),
        'program_reference_count': len(refs),
        'program_const_count': sum(bool(CONST_RE.fullmatch(x)) for x in args),
        'has_division': int('divide' in ops),
        'has_table_operation': int(any(x.startswith('table_') for x in ops)),
        'has_comparison': int('greater' in ops),
        'program_structural_valid': int(len(issues) == 0 and len(steps) > 0),
        'issue_count': len(issues),
        'issues': issues,
    }


NUMBER_TOKEN_RE = re.compile(r'(?<![\w#])[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)%?(?![\w])')
STOPWORDS = {'the', 'and', 'of', 'to', 'was', 'is', 'in', 'for', 'as', 'at', 'on', 'by', 'from',
             'which', 'what', 'how', 'many', 'much', 'an', 'a', 'with', 'its', 'were', 'during',
             'year', 'total', 'percentage', 'percent', 'amount', 'did', 'change', 'between',
             'company', 'would', 'that', 'this'}
WORD_RE = re.compile(r'[A-Za-z]{3,}')


def number_normal_form(x):
    s = str(x).strip().replace(',', '').replace('$', '')
    try:
        pct = s.endswith('%')
        v = float(s[:-1] if pct else s)
        return f'{v:.10g}', pct
    except Exception:
        return s, False


def numeric_in_text(literal, text):
    norm, pct = number_normal_form(literal)
    for m in NUMBER_TOKEN_RE.finditer(str(text)):
        nn, npct = number_normal_form(m.group())
        if nn == norm and npct == pct:
            return True
    return False


def split_evidence(text):
    s = str(text or '')
    m = re.search(r'Financial text:\s*(.*?)\s*Financial table:\s*(.*?)\s*Question:\s*(.*)$',
                  s, re.I | re.S)
    if m:
        return {'narrative': m.group(1), 'table': m.group(2), 'question': m.group(3)}
    return {'narrative': s, 'table': '', 'question': ''}


def overlap_strength(question, nearby):
    q = {w.lower() for w in WORD_RE.findall(question) if w.lower() not in STOPWORDS}
    c = {w.lower() for w in WORD_RE.findall(nearby) if w.lower() not in STOPWORDS}
    return len(q & c) / max(1, len(q))


def financial_evidence_features(program, input_text):
    steps, _ = parse_steps(program)
    literals = [a for step in steps for a in step['arguments'] if LITERAL_RE.fullmatch(a)]
    sources = split_evidence(input_text)
    matches = []
    for literal in literals:
        contexts = []
        best_overlap = 0.0
        for source, txt in sources.items():
            if numeric_in_text(literal, txt):
                contexts.append(source)
                # Relevance is a local lexical heuristic, not semantic validation.
                for m in NUMBER_TOKEN_RE.finditer(txt):
                    if number_normal_form(m.group()) == number_normal_form(literal):
                        window = txt[max(0, m.start() - 90):m.end() + 90]
                        best_overlap = max(best_overlap, overlap_strength(sources['question'], window))
        matches.append({'literal': literal, 'sources': contexts, 'question_local_overlap': best_overlap})
    missing = [x['literal'] for x in matches if not x['sources']]
    supported = len(matches) - len(missing)
    return {
        'literal_count': len(matches),
        'unmatched_literal_count': len(missing),
        'literal_presence_fraction': supported / len(matches) if matches else 1.0,
        'any_literal_unmatched': int(bool(missing)),
        'literal_in_table_count': sum('table' in x['sources'] for x in matches),
        'literal_in_narrative_count': sum('narrative' in x['sources'] for x in matches),
        'literal_in_question_count': sum('question' in x['sources'] for x in matches),
        'max_question_local_overlap': max((x['question_local_overlap'] for x in matches), default=0.0),
        'missing_literals': missing,
        'literal_source_matches': matches,
    }


FINQA_FEATURE_NAMES = [
    'source_likelihood', 'mean_token_logprob', 'generated_tokens', 'prompt_tokens',
    'prompt_truncation_observed', 'parse_ok', 'official_executable_feature',
    'answer_execution_agreement_feature', 'program_step_count', 'program_operand_count',
    'program_literal_count', 'program_reference_count', 'program_const_count', 'has_division',
    'has_table_operation', 'has_comparison', 'program_structural_valid', 'issue_count',
    'unmatched_literal_count', 'literal_presence_fraction', 'any_literal_unmatched',
]
OPTIONAL_ORIGINAL_ONLY = ['literal_in_table_count', 'literal_in_narrative_count',
                          'literal_in_question_count', 'max_question_local_overlap']
