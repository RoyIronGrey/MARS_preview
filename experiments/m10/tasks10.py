"""Pinned, offline, single-method repair tasks. Only trusted probes go to Docker."""
import ast
import json
from pathlib import Path
import re
import sys
import textwrap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'m9'))
import workflow9 as prev
from workflow9 import q, local, obs, sandbox8, digest

REQUESTS = q.CASE
POINT = 'sympy__sympy-11618'
POINT_BASE = '360290c4c401e386db60723ddb0109ed499c9f6e'
# Coordinates, coordinates, second argument passed as a tuple.
P_LOCAL = {'reported': ((2,0),(1,0,2),False), 'plane': ((1,1),(4,5),False),
           'space': ((1,1,3),(3,2,1),False)}
P_CROSS = [((2,3,4),(1,2),False), ((2,3),(1,2,5),True),
           ((-1,0),(0,-4),True), ((4,0,3),(2,1,2),False)]
P_FINAL = {'equal': ((4,2),(4,2),False), 'tuple3': ((2,5,1),(3,2,4),True),
           'equal3': ((1,1,1),(1,1,1),False), 'reverse': ((2,2,7),(1,2),False),
           'negative': ((-3,-2),(-1,2,-4),False)}
P_HELD = {'mixed': ((8,2),(-2,1,6),False), 'tuple': ((2,4,8),(1,-3),True),
          'xyz': ((-1,3,5),(2,-4,-3),False), 'xy': ((6,4),(-3,5),False)}


def point_body(case):
    if (case['id'],case['file'],case['base']) != (POINT,'sympy/geometry/point.py',POINT_BASE):
        raise ValueError('Wrong Point source')
    block = case['source'].split('    def distance(self, p):',1)[1].split('\n    def taxicab_distance',1)[0]
    return block[block.index('        return sqrt(sum('):].rstrip()


def point_parse(text,case):
    try:
        obj=json.loads(text.strip())
        if not isinstance(obj,dict) or set(obj)!={'body','test'} or obj['test'] not in q.VARIANTS:
            return None,'fields'
        body=obj['body']
        if not isinstance(body,str) or not 0<len(body)<=2000:
            return None,'length'
        body=textwrap.dedent(body.strip('\n')).rstrip()
        tree=ast.parse(body)
        if not tree.body or not isinstance(tree.body[-1],ast.Return):
            return None,'return'
        # No imports, object mutation, private attributes or arbitrary calls.
        for n in ast.walk(tree):
            if not isinstance(n,(ast.Module,ast.Assign,ast.Name,ast.Load,ast.Store,ast.Constant,
                    ast.If,ast.IfExp,ast.Return,ast.Compare,ast.Lt,ast.LtE,ast.Eq,ast.NotEq,ast.Gt,
                    ast.GtE,ast.Call,ast.Attribute,ast.Subscript,ast.Slice,ast.Tuple,ast.List,
                    ast.ListComp,ast.GeneratorExp,ast.comprehension,ast.BinOp,ast.Add,ast.Mult,
                    ast.Sub,ast.Pow,ast.UnaryOp,ast.USub,ast.Not)):
                return None,'forbidden_node'
            if isinstance(n,ast.Name) and n.id.startswith('_'):
                return None,'private'
            if isinstance(n,ast.Attribute) and (n.attr!='args' or not isinstance(n.ctx,ast.Load)):
                return None,'attribute'
            if isinstance(n,ast.Subscript) and not isinstance(n.ctx,ast.Load):
                return None,'mutation'
            if isinstance(n,ast.Call) and (not isinstance(n.func,ast.Name) or n.func.id not in
                    'sqrt sum len max min abs range zip tuple list isinstance Point'.split()):
                return None,'call'
        old=point_body(case)
        new=textwrap.indent(body,' '*8)
        if new==old:
            return None,'unchanged'
        return dict(old=old,new=new,test=obj['test']),'json'
    except (ValueError,SyntaxError,RecursionError,TypeError):
        return None,'syntax'


def squared(case,truncate=False):
    a,b,_=case
    n=min(len(a),len(b)) if truncate else max(len(a),len(b))
    return sum((x-y)**2 for x,y in zip((a+(0,)*n)[:n],(b+(0,)*n)[:n]))


def point_program(probes):
    return 'probes = '+repr(probes)+'\n'+r'''
import json
from pathlib import Path
from sympy.geometry import Point
import sympy.geometry.point as module
if Path(module.__file__).resolve()!=Path("sympy/geometry/point.py").resolve():
    raise RuntimeError("wrong SymPy checkout")
obs, out = {}, {}
for key,(a,b,raw) in probes.items():
    expected = sum((x-y)**2 for x,y in zip(a+(0,)*len(b),b+(0,)*len(a)))
    try:
        d=Point(*a).distance(b if raw else Point(*b))
        value=d**2
        actual=str(value)[:20] if d>=0 else 'negative'
        obs[key]=[actual if actual.isdigit() else 'invalid']
        out[key]=bool(d>=0 and value==expected and actual==str(expected))
    except Exception:
        obs[key]=['invalid']
        out[key]=False
print("M8R23_OBS="+json.dumps(obs,sort_keys=True))
print("M8R2_RESULT="+json.dumps(out,sort_keys=True))
'''


def observe(result,probes,point):
    if result['status'] not in ('pass','fail'):
        return
    try:
        mark='M8R23_OBS='
        line=result['tail'].strip().splitlines()[-2]
        if not line.startswith(mark):
            raise ValueError
        raw=json.loads(line[len(mark):])
        if not isinstance(raw,dict) or raw.keys()!=probes.keys():
            raise ValueError
        details={}
        for key,probe in probes.items():
            expected=str(squared(probe)) if point else probe[-1]
            values=raw[key]
            if not isinstance(values,list) or len(values)>2 or not all(
                    isinstance(v,str) and re.fullmatch(r'[0-9]{1,20}|invalid',v) for v in values):
                raise ValueError
            ok=values==([] if expected is None else [expected])
            if ok!=(key not in result['failed_probes']):
                raise ValueError
            details[key]=dict(actual=values,expected=expected,error='ok' if ok else 'mismatch')
        result['observations']=details
    except (KeyError,IndexError,ValueError,TypeError):
        result['status']='protocol_error'


class Task:
    def __init__(self,case):
        self.case=case
        self.point=case['id']==POINT
        self.old=point_body(case) if self.point else q.method(case)
        self.parse=point_parse if self.point else local.parse_detail
        self.local,self.final,self.held=(P_LOCAL,P_FINAL,P_HELD) if self.point else (
            local.LOCAL,local.FINAL,prev.HOLDOUT)

    def column(self,j,variant):
        if not self.point:
            return local.column(j,variant)
        a,b,raw=P_CROSS[j]
        if variant=='query':
            a=(a[0]+3,*a[1:])
        return {f'point{j}_{variant}':(a,b,raw)}

    def prompt(self,i,last):
        if not self.point:
            return local.prompt(self.case,i,last)
        hint=('Preserve equal dimensions.', 'Consider swapped operands.',
              'Consider both Point and tuple inputs.', 'Preserve exact symbolic arithmetic.')[i]
        return ('Repair Point.distance(self, p). Return only JSON {"body":"...","test":"plain"}. '
                'Replace only the executable body. Use escaped newlines, no def, docstring or imports. '
                'Allowed calls: sqrt sum len max min abs range zip tuple list isinstance Point. '
                'Use .args for Point coordinates. '+hint+'\n'+self.case['issue'][:1400]+
                '\nExisting body:\n'+self.old+'\n'+last)

    def feedback(self,edit,result,history):
        if not self.point:
            return obs.feedback('D',edit,result,False,history)
        return ('Previous body:\n'+edit['new']+'\nLocal inputs (a,b,tuple flag): '+str(self.local)+
                '\nSquared distance checks: '+str(result.get('observations',{}))+'\nCorrect the failures.')

    def repair(self,i,edit,j,variant,observation,level):
        if self.point:
            probe=next(iter(self.column(j,variant).values()))
            prompt=self.prompt(i,'Previous body:\n'+edit['new']+
                f'\nFailed additional check (a,b,tuple flag)={probe}. Expected squared distance={squared(probe)}.')
        else:
            prompt=prev.repair_prompt(self.case,i,edit,j,variant)
        if level!='legacy':
            prompt+='\nObserved failure (lists contain actual values, [] means absent): '+json.dumps(observation)
        if level=='guard':
            passed={k:dict(inputs=v,expected=squared(v) if self.point else v[-1]) for k,v in self.local.items()}
            prompt+='\nPreserve these passing local constraints: '+json.dumps(passed)
            prompt+=('\nTrace both operand orders including tuples.' if self.point else
                    '\nTrace the payload branch before the no-body default. Check supplied headers and file handling.')
            prompt+='\nStart from the original method. Make a minimal change, mentally check all constraints. Return only JSON.'
        return prompt

    async def check(self,tool,mask,edit,probes,role):
        instrument=role in ('feedback','verify','recheck')
        file_test=role=='regression' and not self.point
        program=point_program(probes) if self.point else q.harness(probes,with_file=file_test,observe=instrument)
        result=q.checked(await tool(self.case,mask,dict(old=edit['old'],new=edit['new'],test=program),45),
                         probes,with_file=file_test)
        if instrument:
            if not self.point and role=='feedback':
                obs.observe(result)
            else:
                observe(result,probes,self.point)
        result.update(suite=digest(program),probes=sorted(probes))
        return result

    def base_errors(self,probes):
        if not self.point:
            return local.expected_base(probes)
        return sorted(k for k,v in probes.items() if squared(v)!=squared(v,True))

    async def calibrate(self,tool=sandbox8.sandbox):
        controls={} if self.point else (await prev.calibrate(self.case,tool))['suites']
        cross={k:v for j in range(4) for variant in q.VARIANTS for k,v in self.column(j,variant).items()}
        if set(self.held.values()) & (set(self.local.values())|set(cross.values())|set(self.final.values())):
            raise ValueError('Held-out inputs overlap development')
        if self.point:
            ref=dict(old=self.old,new="""        a = self.args
        b = p.args if isinstance(p, Point) else tuple(p)
        return sqrt(sum((x-y)**2 for x,y in zip(a+(0,)*len(b), b+(0,)*len(a))))""")
            suites=[('feedback',self.local),('verify',cross),('regression',self.final),('holdout',self.held)]
        else:
            ref=q.reference_edit(self.case)
            suites=[('verify',cross)]
        for role,probes in suites:
            checks={}
            for name,edit,expected in [('base',dict(old='',new=''),self.base_errors(probes)),('ref',ref,[])]:
                result=await self.check(tool,[4],edit,probes,role)
                if not local.matches(result,expected):
                    raise ValueError(f"{self.case['id']} {role}/{name} expected {expected}, got {result}")
                checks[name]=result['failed_probes']
            controls[role]=dict(program=result['suite'],controls=checks)
        return controls
