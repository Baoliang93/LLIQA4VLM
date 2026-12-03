"""Ground semantic scores in enumerated reference facts, rather than free-form ratings."""
import json

VERSION = 'judge_fact_v5'
SCORING_VERSION = 'exact_fact_grounding_v1'
WEIGHTS = {'objects': .4, 'attributes': .2, 'relations': .2, 'details': .2}
PROMPT = '''Match each supplied REFERENCE_FACT against the independent CANDIDATE scene
description. Use semantic equivalence, not word overlap. Gray/grey, gray-and-white vs.
gray with a white belly, holes vs. circular cutouts, storage box vs. cabinet when context
clearly refers to the same object, and broader/narrower compatible descriptions are NOT
contradictions. Missing a specific color or subtype is missing or partial, never a
contradiction. Judge facts only from candidate text, not from imagined pixels. Do not use
candidate uncertain_details as confirmed evidence. Ignore candidate additions that the
reference facts do not verify. Do not judge aesthetics, exposure, prose style or length.
Assign EVERY fact ID exactly once: matched (fully supported), partial (compatible but
only partly supported), missing (not supported), or contradicted (candidate explicitly
asserts an incompatible fact). For contradicted facts cite the supplied candidate
evidence-unit IDs (c0, c1, ...). Omission alone is never contradiction. Do not invent
evidence or IDs. Candidate evidence units come from the candidate description verbatim
or its structured object/relationship/text fields; uncertain details are excluded.
Return ONLY valid compact JSON with keys labels and reason. labels must contain EVERY
reference fact ID exactly once. Each value is one string: M (matched), P (partial), U
(missing/unsupported), or C followed by a colon and valid candidate evidence IDs.
Example: {"labels":{"f0":"M","f1":"P","f2":"U","f3":"C:c0,c4"},"reason":"short sentence"}.
Contradiction evidence belongs INSIDE its label string; never create a separate evidence
field. A C label MUST cite at least one supplied c-ID. Use no evidence for M/P/U.
Do not output numerical scores or any other keys. Keep the response under 650 tokens.'''


def reference_facts(caption):
    facts = []
    def add(dimension, text):
        facts.append({'id': 'f'+str(len(facts)), 'dimension': dimension, 'fact': text})
    for obj in caption.get('objects', [])[:10]:
        name = obj.get('name', '').strip()
        if not name:
            continue
        add('objects', 'The scene contains '+name+'.')
        count = obj.get('count')
        if isinstance(count, int) and not isinstance(count, bool):
            add('objects', f'Visible count of {name}: {count}.')
        # Fixed cap prevents verbosity from dominating attribute scores.
        for attr in obj.get('attributes', [])[:2]:
            add('attributes', name+': '+str(attr))
    for relation in caption.get('relationships', [])[:6]:
        add('relations', str(relation))
    for text in caption.get('visible_text', [])[:5]:
        add('details', 'Legible image text includes '+json.dumps(text, ensure_ascii=False)+'.')
    return facts


def candidate_units(caption):
    units = []
    def add(text):
        units.append({'id': 'c'+str(len(units)), 'text': text})
    add(caption.get('description', ''))
    for obj in caption.get('objects', [])[:10]:
        add(json.dumps(obj, ensure_ascii=False, sort_keys=True))
    for relation in caption.get('relationships', [])[:6]:
        add(str(relation))
    for text in caption.get('visible_text', [])[:5]:
        add('Legible text: '+str(text))
    return units


def evaluate(answer, facts, candidate):
    known = {f['id']: f for f in facts}
    assignments = {}
    labels = answer['labels']
    evidence = {}
    candidate_lookup = {unit['id']: unit['text'] for unit in candidate_units(candidate)}
    if not isinstance(labels, dict):
        raise ValueError('Labels must be a JSON object')
    codes = {'M': 'matched', 'P': 'partial', 'U': 'missing', 'C': 'contradicted'}
    for fid, label in labels.items():
            if isinstance(label, str):
                label = label.strip()
            if isinstance(label, str) and label.startswith('C:'):
                evidence[fid] = [i.strip() for i in label[2:].split(',')]
                label = 'C'
            if fid not in known or label not in codes:
                raise ValueError('Unknown reference-fact ID or label')
            category = codes[label]
            assignments[fid] = category
            if category == 'contradicted':
                cited = evidence.get(fid, [])
                if not isinstance(cited, list) or not cited or any(i not in candidate_lookup for i in cited):
                    raise ValueError('Contradiction must cite existing candidate evidence units')
    if assignments.keys() != known.keys():
        raise ValueError('Every reference fact must be assigned exactly once')
    raw_assignments = dict(assignments)
    normalize = lambda text: ' '.join(str(text).casefold().split())
    candidate_exact = {normalize(f['fact']) for f in reference_facts(candidate)}
    exact_ids = [i for i, f in known.items() if normalize(f['fact']) in candidate_exact]
    for fid in exact_ids:
        assignments[fid] = 'matched'

    def aggregate(mapping):
        dimensions = {}
        for dimension in WEIGHTS:
            ids = [f['id'] for f in facts if f['dimension'] == dimension]
            dimensions[dimension] = (100*sum({'matched': 1., 'partial': .5, 'missing': 0., 'contradicted': 0.}[mapping[i]] for i in ids)/len(ids)) if ids else None
        denominator = sum(WEIGHTS[d] for d, s in dimensions.items() if s is not None)
        score = sum(WEIGHTS[d]*s for d, s in dimensions.items() if s is not None)/denominator if denominator else None
        return dimensions, min(100., max(0., score)) if score is not None else None

    raw_dimensions, raw_score = aggregate(raw_assignments)
    dimensions, score = aggregate(assignments)
    judgment = {**dimensions, 'fact_assignments': answer, 'reference_facts': facts,
        'matched_facts': [known[i]['fact'] for i, s in assignments.items() if s == 'matched'],
        'partial_facts': [known[i]['fact'] for i, s in assignments.items() if s == 'partial'],
        'missing_facts': [known[i]['fact'] for i, s in assignments.items() if s == 'missing'],
        'candidate_evidence_units': candidate_units(candidate),
        'contradictions': [{'reference_fact': known[i]['fact'], 'candidate_evidence': [candidate_lookup[c] for c in cited]} for i, cited in evidence.items() if i not in exact_ids],
        'raw_contradictions': [{'reference_fact': known[i]['fact'], 'candidate_evidence': [candidate_lookup[c] for c in cited]} for i, cited in evidence.items()],
        'raw_dimension_scores': raw_dimensions, 'raw_vlm_score': raw_score,
        'scoring_version': SCORING_VERSION, 'exact_fact_ids': exact_ids,
        'exact_fact_overrides': [i for i in exact_ids if raw_assignments[i] != 'matched'],
        'reason': answer.get('reason', ''), 'fact_credit': {'matched': 1, 'partial': .5, 'missing': 0, 'contradicted': 0}}
    return judgment, score
