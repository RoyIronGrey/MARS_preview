"""M8 event forecasts. All inputs come from the visible state, never the future trace."""
from heapq import heapify, heappop, heappush
from statistics import mean
from time import perf_counter
import random

ACTIONS = ('A_now','B_delay','B_now','A_delay')
BASE = (*ACTIONS, 'gap','cpu','gpu','look','risk')
ERRORS = {'zero':{}, 'jitter':{'jitter':2}, 'burst':{'bias':-3},
          'combined':{'bias':2,'cpu':1.4,'gpu':.6,'branch':.8},
          'no_branch':{'branch':0}, 'fixed':{'branch':.5}}
for value in (.5,1,2,4):
    for sign in (-1,1):
        ERRORS[f'gap{sign*value:+g}'] = {'bias':sign*value}
for key in ('cpu','gpu','branch'):
    for value in ((.1,.9) if key=='branch' else (.6,1.4)):
        ERRORS[f'{key}{value}'] = {key:value}


def reserve(pool, at, duration, count=1):
    # Earliest feasible start on identical servers, nonpreemptive.
    t = max(at, *(heappop(pool) for _ in range(count)))
    for _ in range(count):
        heappush(pool, t+duration)
    return t+duration


def simulate(state, action, scenario, depth):
    gap, cpu, gpu, branch = scenario
    cores, slots = list(state['cores']), list(state['slots'])
    heapify(cores)
    heapify(slots)
    cost = 0
    events = []
    for i in range(depth):
        t = gap*i
        move = action if not i else 'A_now'
        heappush(events,(t,i,'arrival',move))
    while events:
        ready,i,role,arg = heappop(events)
        t = gap*i
        if role=='arrival':
            a = reserve(cores,t,cpu*(5.2 if arg[0]=='A' else 9.8),1+(arg[0]=='A'))
            b = reserve(cores,t,cpu*(1.95 if arg[0]=='B' else 3.65),1+(arg[0]=='B'))
            c = reserve(cores,t,cpu*1.6)
            for _ in range(len(slots)-1):
                reserve(slots,t,gpu*8.)
            heappush(events,(max(a,c),i,'A',gpu*1.7))
            heappush(events,(b,i,'B',gpu*1.7))
            heappush(events,(t+2.7*arg.endswith('delay'),i,'N',gpu*6.2))
        elif role=='tool':
            end = reserve(cores,ready,branch*1.6*cpu)
            heappush(events,(end,i,'B2',branch*gpu*1.7))
        else:
            end = reserve(slots,ready,arg)
            if role=='B' and branch:
                heappush(events,(end,i,'tool',0))
            else:
                cost += end-t
    return cost/depth


def decide(s, policy, error='zero', depth=2, samples=6, actions=4):
    start = perf_counter()
    rng = random.Random(s['seed'])
    err = ERRORS[error]
    gap = max(.1,s['gap']+err.get('bias',0)+rng.uniform(-1,1)*err.get('jitter',0))
    p = err.get('branch',s['p'])
    simple = 'A_now' if 6<=gap<=10 else 'B_delay'
    if policy in ACTIONS or policy=='gap':
        return simple if policy=='gap' else policy, dict(ms=(perf_counter()-start)*1000)
    risk = policy in ('risk','fallback')
    choices = {'cpu':('A_now','B_now'), 'gpu':('A_now','A_delay')}.get(policy,ACTIONS[:actions])
    scenarios = []
    for _ in range(samples if risk else 1):
        def mult():
            return rng.uniform(.75,1.25) if risk else 1.
        scenarios.append((gap*mult(),err.get('cpu',1)*s['cpu']*mult(),
                          err.get('gpu',1)*s['gpu']*mult(),int(rng.random()<p) if risk else p))
    ready = perf_counter()
    costs = {a:[simulate(s,a,x,depth) for x in scenarios] for a in choices}
    scored = perf_counter()
    scores = {a:mean(xs)+(.25*max(xs) if risk else 0) for a,xs in costs.items()}
    best = min(scores,key=scores.get)
    if policy=='fallback' and sum(x<y for x,y in zip(costs[best],costs['A_now'])) < .75*samples:
        best = 'A_now'
    end = perf_counter()
    return best, dict(scores=scores, gap=gap, candidate_ms=(ready-start)*1000,
                      simulate_ms=(scored-ready)*1000, score_ms=(end-scored)*1000,
                      ms=(end-start)*1000)
