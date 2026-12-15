"""M6-B: perturb forecasts only. Score on real M5-C outcomes, never on perturbed costs."""
import heapq
from statistics import mean
import random
from m6_design import ACTIONS,STATES,report,save_json,simulate

LEVELS = dict(cpu=(.05,.10,.20,.40),length=(.10,.20,.40,.80),gap=(.5,1.,2.,4.),speed=(.05,.10,.20))


def draw(rng,factor,level,sign):
    # Common random numbers across all four counterfactual actions.
    def error(name):
        if name!=factor:
            return 0.
        return level*(sign if sign else rng.uniform(-1,1))
    cpu = [[1+error('cpu') for _ in 'ABC'] for _ in range(2)]
    length = [[1+error('length') for _ in range(6)] for _ in range(2)]
    return cpu,length,error('gap'),1+error('speed')


def predict(fit,state,act,gap,noise):
    cpu,length,shift,speed = noise
    jobs = []
    lane = 0.
    gap = max(0.,gap+shift)
    for i,(s,a,t) in enumerate(((state,act,0.),('long_gate','B_delay',gap))):
        spec = STATES[s]
        begin = max(lane,t)+.01
        A,B,C = [begin+fit['tools'][s+'/'+a[0]+'/'+role]*cpu[i][j] for j,role in enumerate('ABC')]
        lane = max(A,B,C)
        ready = [t]*3+[t+(2.7*spec['scale'] if a.endswith('delay') else 0.),max(A,C),B]
        budgets = [spec['bg_tokens']]*3+[spec['n_tokens'],64,64]
        for j,(q,n) in enumerate(zip(ready,budgets)):
            jobs.append((q,t,j>=3,fit['service'][str(n)]*length[i][j]/speed))
    slots = [0.]*4
    total = 0.
    for q,t,front,duration in sorted(jobs,key=lambda x:x[0]):
        finish = max(heapq.heappop(slots),q)+duration
        heapq.heappush(slots,finish)
        if front:
            total += finish-t
    return total


def run(folder,source,valid,draws=256):
    folder.mkdir(parents=True,exist_ok=True)
    cases = {}
    for block in valid.values():
        s = block[0]['scenario']
        cases.setdefault(s,[]).append({r['action']:sum(g['done']-w['arrival_s'] for w in r['waves']
                                      for k,g in w['gpu'].items() if k in ('A','B','N'))
                                      for r in block if not r['control']})
    fit = source['fit']
    levels = [('clean',0.,0)]+[(k,x,sgn) for k,v in LEVELS.items() for x in v for sgn in (-1,1,0)]
    summary,details = [],[]
    for factor,level,sign in levels:
        count = draws if factor!='clean' and not sign else 1
        meta = dict(factor=factor,level=level,direction={-1:'minus',1:'plus',0:'uniform'}[sign]
                    if factor!='clean' else 'clean',draws=count)
        subset = []
        for idx,scene in enumerate(sorted(cases)):
            state,num = scene.split('-')
            gap = int(num)
            base = source['choices'][scene]['analytic']
            data = cases[scene]
            rng = random.Random(620+idx)
            choices = []
            for _ in range(count):
                noise = draw(rng,factor,level,sign)
                h = {a:predict(fit,state,a,gap,noise) for a in ACTIONS}
                act = min(ACTIONS,key=h.get)
                if factor=='clean':
                    if act!=base or any(abs(h[a]-simulate(fit,state,a,gap)['total_s'])>1e-7 for a in ACTIONS):
                        raise ValueError('Zero perturbation did not reproduce M5')
                choices.append(act)
            scores = [x[k] for x in data for k in choices]
            rec = dict(**meta,scene=scene,baseline=base,change_rate=mean(k!=base for k in choices),
                       mean_s=mean(scores),clean_s=mean(x[base] for x in data),
                       oracle_s=mean(min(x.values()) for x in data),
                       hit_rate=mean(x[k]==min(x.values()) for x in data for k in choices),
                       **{a:choices.count(a)/count for a in ACTIONS})
            rec['loss_s'] = rec['mean_s']-rec['clean_s']
            subset.append(rec)
        details.extend(subset)
        for scope in ('all','unseen'):
            g = [r for r in subset if scope=='all' or not r['scene'].endswith('-16')]
            stats = {k:mean(r[k] for r in g) for k in ('change_rate','mean_s','clean_s','oracle_s','hit_rate','loss_s')}
            summary.append(dict(**meta,scope=scope,**stats,loss_pct=100*stats['loss_s']/stats['clean_s']))
    report.write_csv(folder/'sensitivity.csv',summary)
    report.write_csv(folder/'scenarios.csv',details)
    result = dict(passed=True,policy_id=source['policy_id'],input_id=source['input_id'],blocks=len(valid),
                  draws=draws,seed=620,conditions=len(levels),clean=summary[0])
    save_json(folder/'summary.json',result)
    print('B zero-error replay:',result['clean'],flush=True)
    return result
