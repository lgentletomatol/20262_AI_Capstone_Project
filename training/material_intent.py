"""Conservative guard for explicit material-direction contradictions.

Abstains on mixed additions/removals; it is not a full language intent judge.
"""
import math,re

POLICY='explicit_material_direction_v1'

def direction(prompt):
    text=prompt.lower()
    if re.search(r'\b(?:without|not|never)\b[^.;]{0,25}\b(?:remov\w*|add\w*)\b',text):return None
    removes=bool(re.search(r'\b(?:remove[sd]?|removing)\s+(?:(?:the|some|excess|additional)\s+)?material\b|\bmaterial\s+is\s+removed\b',text))
    adds=bool(re.search(r'\b(?:adds?|adding|added)\s+(?:(?:the|some|additional)\s+)?material\b|\bmaterial\s+is\s+added\b',text))
    # Dimensional growth, fills, or multiple operations can change the net sign.
    growth=bool(re.search(r'\b(?:add\w*|fill\w*|increas\w*|enlarg\w*|rais\w*|thicken\w*|extrud\w*|join\w*|fus\w*|union|replac\w*)\b',text))
    new_solid=bool(re.search(r'\bcreat\w*\b[^.;]{0,80}\b(?:boss|rib|body|solid|plate|support|flange|box|component)\b',text))
    removal=bool(re.search(r'\b(?:cut\w*|remov\w*|drill\w*|subtract\w*|hollow\w*|pocket\w*)\b',text))
    # Removing a void feature can fill it, adding material elsewhere in the part.
    voids=r'(?:holes?|bores?|pockets?|slots?|notches?|recess(?:es)?|grooves?|cavit(?:y|ies))'
    closes_void=bool(re.search(r'\b'+voids+r'\b[^.;]{0,50}\b(?:removed|deleted|closed|eliminated|filled|sealed)\b',text)
                     or re.search(r'\b(?:remove|delete|close|eliminate|seal)\s+(?:(?:the|a|an|upper|lower|central|countersunk|through|blind|existing)\s+){0,4}'+voids+r'\b',text))
    if removes and not growth and not new_solid and not closes_void:return 'remove_only'
    if adds and not removal:return 'add_only'
    return None

def check_volumes(prompt,before,after):
    intent=direction(prompt)
    if intent is None:return {'ok':True,'applicable':False,'policy':POLICY,'scope':'No unambiguous explicit material-direction claim recognized; semantic correctness not established.'}
    if not all(math.isfinite(v) and v>0 for v in (before,after)):
        return {'ok':False,'applicable':True,'policy':POLICY,'reason':'invalid_source_or_result_volume'}
    tolerance=max(before,after)*1e-5;delta=after-before
    ok=delta<=tolerance if intent=='remove_only' else delta>=-tolerance
    return {'ok':ok,'applicable':True,'policy':POLICY,'intent':intent,'before_volume_mm3':before,'after_volume_mm3':after,'delta_mm3':delta,'tolerance_mm3':tolerance,'reason':None if ok else 'explicit_material_direction_contradiction','scope':'Checks only a clear net-volume contradiction; passing does not certify full prompt semantics or requested feature locations.'}
