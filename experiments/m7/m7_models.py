"""M7-B and C offline comparisons. All feature builders consume plan fields only."""
import heapq
import itertools
import math
from statistics import mean
import numpy as np

from m7_design import ACTIONS, STATES, grouped, report, costs, save_json
from m6_dags import graph


def design(train,test):
    x,z = (np.asarray(a,dtype=float) for a in (train,test))
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale<1e-8] = 1
    return tuple(np.column_stack([np.ones(len(a)),(a-center)/scale]) for a in (x,z))


def ridge(x,y):
    reg = np.eye(x.shape[1])
    reg[0,0] = 0
    return np.linalg.solve(x.T@x+reg,x.T@y)


def resources(row,fit):
    """Augment each DAG with the preceding user of its assigned CPU/GPU lane.
    No actual starts, service observations or realized branches are used.
    """
    trace = row['trace']
    nodes = graph(trace,set())
    rank = {i:j for j,i in enumerate(row['order'])}
    lanes = {r:[(0.,i,-1) for i in range(row[k])] for r,k in [('cpu','cpu'),('gpu','slots')]}
    durations,children = {},{k:[] for k in nodes}
    for node,(res,work,deps) in nodes.items():
        state = 'fast_B' if trace[node[0]]['shards']==8 else 'bg512'
        durations[node] = (fit['service'][str(work)] if res=='gpu'
                           else fit['tools'][state+'/A/'+work]+.01)
        for p in deps:
            children[p].append(node)
    load = [sum(durations[k] for k,v in nodes.items() if v[0]==res) for res in ('cpu','gpu')]
    done,ready = {},[]
    for i in row['order']:
        heapq.heappush(ready,(0.,rank[i],(i,'start')))
    details = [[0.]*6 for _ in trace]
    edges = []
    while ready:
        t,_,k = heapq.heappop(ready)
        res = nodes[k][0]
        free,lane,prior = heapq.heappop(lanes[res])
        i = k[0]
        start = max(free,t)
        done[k] = start+durations[k]
        if prior!=-1 and prior[0]!=i:
            edges.append((prior,k,res,start-t))
            j = 0 if res=='cpu' else 3
            details[i][j] += 1
            details[i][j+1] += start-t
            details[i][j+2] += durations[prior]
        heapq.heappush(lanes[res],(done[k],lane,k))
        for child in children[k]:
            deps = nodes[child][2]
            if all(p in done for p in deps):
                heapq.heappush(ready,(max(done[p] for p in deps),rank[i],child))
    assert len(done)==len(nodes)
    features = []
    for i,w in enumerate(trace):
        own = [w['tokens'],w['shards'],int(w['kind']=='fork'),int(w['kind']=='branch')]
        context = own+[row['cpu'],row['slots'],len(trace),*load,load[0]/row['cpu'],load[1]/row['slots']]
        features.append(dict(single=own,global_stats=context,global_order=context+[rank[i]],
            global_fifo=context+[rank[i],done[i,'final']],
            joint=context+[rank[i],*details[i],done[i,'final']]))
    return features,edges


def score_b(folder,rows,fit):
    # Leave both permutations and all four budgets of the test graph out together.
    data,edges = [],[]
    for r in rows:
        x,links = resources(r,fit)
        for prior,k,res,wait in links:
            edges.append(dict(run=r['run_no'],resource=res,source=str(prior),target=str(k),wait_s=wait))
        for i,f in enumerate(r['flows']):
            data.append(dict(graph=r['graph_id'],run=r['run_no'],flow=i,n=r['n'],budget=r['config'],
                permutation=r['permutation'],target=f['completion_s'],fifo=f['predicted_s'],
                path_diagnostic=f['known_path_s'],features=x[i]))
    for family,test in grouped(data,'graph').items():
        train = [r for r in data if r['graph']!=family]
        for model in ('single','global_stats','global_order','global_fifo','joint'):
            x,z = design(*[[r['features'][model] for r in part] for part in (train,test)])
            pred = z@ridge(x,np.array([r['target'] for r in train]))
            for r,v in zip(test,pred):
                r[model] = float(v)
    for r in data:
        del r['features']
    report.write_csv(folder/'predictions.csv',data)
    report.write_csv(folder/'resource_edges.csv',edges)
    summary = []
    for n,g in [('all',data),*grouped(data,'n').items()]:
        for model in ('single','global_stats','global_order','global_fifo','joint','fifo','path_diagnostic'):
            err = [abs(r['target']-r[model]) for r in g]
            summary.append(dict(n=n,model=model,flows=len(err),mae_s=mean(err),
                                p95_abs_s=sorted(err)[math.ceil(len(err)*.95)-1]))
    report.write_csv(folder/'models.csv',summary)
    return dict(graphs=len(grouped(data,'graph')),workflows=len(data),
                queued_mismatches=sum(not r['metrics']['queued_matches'] for r in rows),
                scheduled_mismatches=sum(not r['metrics']['scheduled_matches'] for r in rows),
                mae_s={r['model']:r['mae_s'] for r in summary if r['n']=='all'})


def features(r):
    s = STATES[r['state']]
    v = [s['bg_tokens']/339,s['n_tokens']/339,s['shards']/16,r['gap']/10,
         float(r['gate']=='delay'),r['length']/339]
    return v+[x*y for x,y in itertools.combinations(v,2)]+[max(0.,r['gap']-k) for k in (7,9,11)]


def fit_scores(x,y,objective):
    """Lower scores are better. Same linear architecture for all objectives."""
    if objective=='time':
        return ridge(x,y)
    w = np.zeros((x.shape[1],len(ACTIONS)))
    diff = y-y.min(axis=1,keepdims=True)
    if objective=='regret':
        diff /= max(1e-8,float(diff.mean()))
    elif objective=='rank':
        signs = np.sign(y[:,:,None]-y[:,None,:])
    else:
        raise ValueError(objective)
    for _ in range(500):
        s = x@w
        if objective=='rank':
            margin = signs*(s[:,:,None]-s[:,None,:])
            grad = (-signs/(1+np.exp(np.clip(margin,-40,40)))).sum(axis=2)/6
        else:
            p = np.exp(s.min(axis=1,keepdims=True)-s)
            p /= p.sum(axis=1,keepdims=True)
            grad = p*((p*diff).sum(axis=1,keepdims=True)-diff)
        penalty = w.copy()
        penalty[0] = 0
        w -= .12*(x.T@grad+penalty)/len(x)
    return w


def score_c(folder,rows):
    folder.mkdir(exist_ok=True)
    cells = []
    for scene,g in sorted(grouped(rows,'scenario').items()):
        train,test = costs(g,'select'),costs(g,'score')
        cells.append(dict(scene=scene,state=g[0]['state'],gap=g[0]['gap'],x=features(g[0]),
                          train=[train[a] for a in ACTIONS],test=[test[a] for a in ACTIONS]))
    predictions = []
    for axis in ('gap','state'):
        for value,held in grouped(cells,axis).items():
            train = [r for r in cells if r[axis]!=value]
            x,z = design(*[[r['x'] for r in part] for part in (train,held)])
            y = np.array([r['train'] for r in train])
            for objective in ('fixed','time','rank','regret'):
                if objective=='fixed':
                    w = np.zeros((x.shape[1],len(ACTIONS)))
                    w[0] = y.mean(axis=0)
                else:
                    w = fit_scores(x,y,objective)
                for r,score in zip(held,z@w):
                    actual = r['test']
                    choice = int(score.argmin())
                    regret = actual[choice]-min(actual)
                    agreement = mean(.5 if score[i]==score[j] or actual[i]==actual[j]
                                     else float((score[i]-score[j])*(actual[i]-actual[j])>0)
                                     for i,j in itertools.combinations(range(4),2))
                    predictions.append(dict(axis=axis,held_out=value,scenario=r['scene'],objective=objective,
                        selected=ACTIONS[choice],best=ACTIONS[actual.index(min(actual))],J=actual[choice],
                        regret=regret,agreement=agreement,hit=regret==0,
                        **{'score_'+a:float(score[i]) for i,a in enumerate(ACTIONS)}))
    report.write_csv(folder/'predictions.csv',predictions)
    stats = []
    for axis,g in grouped(predictions,'axis').items():
        fixed = mean(r['J'] for r in g if r['objective']=='fixed')
        for objective,part in grouped(g,'objective').items():
            j = mean(r['J'] for r in part)
            stats.append(dict(axis=axis,objective=objective,scenarios=len(part),J=j,
                gain_pct=100*(fixed-j)/fixed,regret_s=mean(r['regret'] for r in part),
                hit_rate=mean(r['hit'] for r in part),pair_accuracy=mean(r['agreement'] for r in part)))
    report.write_csv(folder/'scores.csv',stats)
    result = dict(stage='c',passed=True,scenarios=len(cells),metrics=stats)
    save_json(folder/'summary.json',result)
    return result
