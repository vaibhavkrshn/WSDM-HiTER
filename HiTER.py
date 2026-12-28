import gzip
import hashlib
import math
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch_geometric.utils import to_undirected


SBERT_MODEL = 'all-MiniLM-L6-v2'        #### SBERT model of the question features
EPS = 1e-15                             #### numerical safeguards of the hyperboloid maps (float64), as in the LKGR code
MIN_NORM = 1e-15
SQDIST_MAX = 50.0
CURVATURE_MIN = 0.01                    #### the trainable curvature c is clamped at >= 0.01 (LKGR code)


## '|a|b|' (Stack Exchange dumps since 2023) -> '<a><b>'
def tags_to_angle(tags):

    if isinstance(tags, str) and tags.startswith('|'):
        return ''.join('<{}>'.format(t) for t in tags.strip('|').split('|') if t)
    return tags


def parse_tags(tag_str):
    return set(t for t in tag_str.strip('<>').split('><') if t)


### Posts table -> one row per answer joined with its question (posts created on or before end_date; answers without an owner dropped)
def posts_to_answers(posts, end_date):

    p = posts.copy()
    p['CreationDate'] = pd.to_datetime(p['CreationDate'])
    p = p[p['CreationDate'] < pd.Timestamp(end_date) + pd.Timedelta(days=1)]
    q, a = p[p['PostTypeId'] == '1'], p[p['PostTypeId'] == '2']
    a = a[a['OwnerUserId'].notna() & (a['OwnerUserId'] != '')]

    q = pd.DataFrame({'QId': q['Id'], 'QCreationDate': q['CreationDate'], 'AcceptedAnswerId': q['AcceptedAnswerId'].replace('', np.nan),
                      'Tags': q['Tags'].map(tags_to_angle), 'SemiProcessedBody': q['SemiProcessedBody']})
    a = pd.DataFrame({'AId': a['Id'], 'QId': a['ParentId'], 'ACreationDate': a['CreationDate'],
                      'AScore': pd.to_numeric(a['Score']).astype(float), 'OwnerUserId': a['OwnerUserId']})

    return q.merge(a, on='QId', how='left').reset_index(drop=True)


### train - validation - test split of the questions by posting time (80:10:10), questions ordered by (posting time, Id);
### SplitDate (t_split) = posting time of the last training question
def split_by_question_date(df):

    df = df.copy()
    qdate = pd.to_datetime(df['QCreationDate'])
    q = pd.DataFrame({'QId': df['QId'], 'QDate': qdate}).drop_duplicates('QId')
    q = q.assign(_qid_num=pd.to_numeric(q['QId'], errors='coerce')).sort_values(['QDate', '_qid_num', 'QId'], kind='mergesort')

    n = len(q)
    n_train = int(round(0.8 * n))
    n_trainval = int(round((0.8 + 0.1) * n))
    labels = np.array(['train'] * n_train + ['val'] * (n_trainval - n_train) + ['test'] * (n - n_trainval), dtype=object)
    df['train_test'] = df['QId'].map(dict(zip(q['QId'], labels)))
    df['SplitDate'] = q['QDate'].iloc[n_train - 1]

    return df


## the answer rows (the split counts every question up to end_date, also those without an answer)
def load_answers(path, end_date):

    df = split_by_question_date(posts_to_answers(pd.read_feather(path), end_date))
    return df[df['AId'].notnull()].reset_index(drop=True)


### temporal weight of the training-period answers (posted at or before t_split); NaN after
def add_temporal_weight(df):

    df = df.copy()
    a_date = pd.to_datetime(df['ACreationDate'], errors='coerce')
    split_date = df['SplitDate']
    months = 12 * (split_date.dt.year - a_date.dt.year) + (split_date.dt.month - a_date.dt.month)
    df['temporal_weight'] = pd.Series(np.where(a_date <= split_date, 1 / (months + 1), np.nan), index=df.index)

    return df


## t_test: posting time of the earliest test question with an answer (the start of the test period)
def first_test_time(df):
    return pd.to_datetime(df.loc[df['train_test'] == 'test', 'QCreationDate'], errors='coerce').min()


### graph users: users with >= min_post distinct training questions answered with a positive score (training-period answers)
def select_users(df, min_post):

    tr = df[(df['train_test'] == 'train') & df['temporal_weight'].notna()]
    pos_deg = tr[tr['AScore'] > 0].drop_duplicates(subset=['OwnerUserId', 'QId']).groupby('OwnerUserId').size()

    return set(pos_deg[pos_deg >= min_post].index)


## question nodes: every question with an answer; user nodes: the graph users
def build_node_maps(df, keep_users):

    question_ids = sorted(df['QId'].unique().tolist(), key=lambda x: int(x))
    users = [u for u in df['OwnerUserId'].unique().tolist() if u in keep_users]
    user_ids = sorted(users, key=lambda x: int(x))

    return {q: i for i, q in enumerate(question_ids)}, {u: i for i, u in enumerate(user_ids)}, question_ids, user_ids



### SBERT embedding of each question's SemiProcessedBody, cached on disk (key: model, text mode and every question text)
def question_embeddings(df, question_ids, cache_dir):

    q_text = df[['QId', 'SemiProcessedBody']].drop_duplicates(subset='QId').set_index('QId')['SemiProcessedBody']
    texts = [str(q_text.loc[qid]) for qid in question_ids]

    h = hashlib.sha1('{}|{}|{}'.format(SBERT_MODEL, 'title_body', len(texts)).encode())   # 'title_body': the text mode of the cache key
    for t in texts:
        h.update(t.encode('utf-8', 'ignore'))
        h.update(b'\0')
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, 'sbert_{}.pt'.format(h.hexdigest()[:20]))
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location='cpu')

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(SBERT_MODEL)
    out = torch.tensor(model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=False), dtype=torch.float32)
    torch.save(out, cache_path + '.tmp{}'.format(os.getpid()))
    os.replace(cache_path + '.tmp{}'.format(os.getpid()), cache_path)

    return out


## the SBERT cosine value that keeps 1 % of all question pairs, estimated from 2M random pairs
def cosine_threshold(embeddings, target_density=0.01, n_samples=2_000_000, seed=0):

    n = embeddings.shape[0]
    rng = np.random.default_rng(seed)
    normed = F.normalize(embeddings, dim=1)
    i = torch.from_numpy(rng.integers(0, n, size=n_samples))
    j = torch.from_numpy(rng.integers(0, n, size=n_samples))
    keep = i != j
    sims = (normed[i[keep]] * normed[j[keep]]).sum(dim=1)

    return torch.quantile(sims, 1 - target_density).item()


## question pairs (i < j) with SBERT cosine >= the threshold
def cosine_pairs(embeddings, threshold, chunk_size=2000):

    n = embeddings.shape[0]
    normed = F.normalize(embeddings, dim=1)
    pairs = set()
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        block = normed[start:end] @ normed.T
        row_idx = torch.arange(start, end).unsqueeze(1)
        col_idx = torch.arange(n).unsqueeze(0)
        rows, cols = torch.nonzero((col_idx > row_idx) & (block >= threshold), as_tuple=True)
        pairs.update(zip((rows + start).tolist(), cols.tolist()))

    return pairs


## question pairs (i < j) sharing >= 1 tag with tag-set Jaccard >= the threshold that keeps 1 % of all pairs (more with ties: all pairs at the threshold are kept)
def tag_jaccard_pairs(df, question_ids, target_density=0.01):

    q_tags = df[['QId', 'Tags']].drop_duplicates(subset='QId').set_index('QId')['Tags']
    tag_sets = [parse_tags(q_tags.loc[qid]) for qid in question_ids]
    tag2col = {t: i for i, t in enumerate(sorted({t for tags in tag_sets for t in tags}))}
    rows, cols = [], []
    for qi, tags in enumerate(tag_sets):
        for t in tags:
            rows.append(qi)
            cols.append(tag2col[t])
    M = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(question_ids), len(tag2col)))

    inter_coo = (M @ M.T).tocoo()
    upper = inter_coo.row < inter_coo.col
    i, j = inter_coo.row[upper], inter_coo.col[upper]
    inter_v = np.asarray(M[i].multiply(M[j]).sum(axis=1)).ravel()
    q_deg = np.asarray(M.sum(axis=1)).ravel()
    union_v = q_deg[i] + q_deg[j] - inter_v
    jaccards = np.where(union_v > 0, inter_v / union_v, 0.0).astype(np.float32)

    n = len(question_ids)
    target_n_edges = target_density * (n * (n - 1) // 2)
    threshold = 0.0 if target_n_edges >= len(i) else float(np.quantile(jaccards, 1 - target_n_edges / len(i)))
    keep = jaccards >= threshold

    return set(zip(i[keep].astype(np.int64).tolist(), j[keep].astype(np.int64).tolist()))


### question-question graph: the pairs above BOTH the SBERT cosine and the tag Jaccard threshold, both directions [2, E]
def qq_edges(df, question_ids, embeddings):

    common = cosine_pairs(embeddings, cosine_threshold(embeddings)) & tag_jaccard_pairs(df, question_ids)
    if len(common) == 0:
        raise RuntimeError('Q-Q AND-combination produced zero edges; thresholds need revisiting')
    qq = torch.stack([torch.tensor([p[0] for p in common], dtype=torch.long), torch.tensor([p[1] for p in common], dtype=torch.long)])

    return to_undirected(qq)



### user-question edges [2, E] of the given answers (answers of non-graph users dropped) and their weights (duplicate pairs summed)
def build_uq_edges(df_subset, q2idx, u2idx, weight_col='temporal_weight'):

    tmp = df_subset[['OwnerUserId', 'QId', weight_col]].copy()
    tmp['u'] = tmp['OwnerUserId'].map(u2idx)
    tmp['q'] = tmp['QId'].map(q2idx)
    tmp = tmp.dropna(subset=['u', 'q'])
    agg = tmp.groupby(['u', 'q'], as_index=False)[weight_col].sum()

    return torch.tensor(agg[['u', 'q']].values.T, dtype=torch.long), torch.tensor(agg[weight_col].values, dtype=torch.float32)


### (question, accepted answerer) of every split_name question with an accepted answer whose answerer is a graph user
def build_eval_pairs(df, split_name, q2idx, u2idx):

    split_q = df[df['train_test'] == split_name]
    has_accepted = split_q[split_q['AcceptedAnswerId'].notnull()][['QId', 'AcceptedAnswerId']].drop_duplicates()
    lookup = split_q.set_index(['QId', 'AId'])['OwnerUserId']
    q_idx_list, u_idx_list = [], []
    for qid, aid in has_accepted.itertuples(index=False):
        if (qid, aid) in lookup.index:
            owner = lookup.loc[(qid, aid)]
            if isinstance(owner, pd.Series):
                owner = owner.iloc[0]
            if qid in q2idx and owner in u2idx:
                q_idx_list.append(q2idx[qid])
                u_idx_list.append(u2idx[owner])

    return torch.tensor(q_idx_list, dtype=torch.long), torch.tensor(u_idx_list, dtype=torch.long)


## for the rankings files: every test question in the graph, its accepted answerer if a graph user (target), else (not a candidate)
def test_targets(df, q2idx, u2idx):

    test = df[df['train_test'] == 'test']
    q_ids = [q for q in test['QId'].drop_duplicates() if q in q2idx]
    has_acc = test[test['AcceptedAnswerId'].notnull()][['QId', 'AcceptedAnswerId']].drop_duplicates()
    lookup = test.set_index(['QId', 'AId'])['OwnerUserId']
    target, not_candidate = {}, {}
    for qid, aid in has_acc.itertuples(index=False):
        if (qid, aid) not in lookup.index:
            continue
        owner = lookup.loc[(qid, aid)]
        if isinstance(owner, pd.Series):
            owner = owner.iloc[0]
        (target if owner in u2idx else not_candidate)[qid] = owner

    return q_ids, target, not_candidate


## recency weight 1 / (1 + months between the answer and t_test)
def recency_to(df, t_test):

    a_date = pd.to_datetime(df['ACreationDate'], errors='coerce')
    months = 12 * (t_test.year - a_date.dt.year) + (t_test.month - a_date.dt.month)
    return 1 / (months + 1)


### the two datasets of a community:
###   standard - trained on the training period (graph users' positive training answers), validated on
###              the validation questions (training graph); it chooses the number of training epochs
###   refit    - trained on everything observed when the test period starts (positive answers to training and validation questions
###              posted before t_test), no validation; the test questions are scored on this graph
def HiTER_data(path, end_date, min_post, cache_dir):

    df = add_temporal_weight(load_answers(path, end_date))
    keep_users = select_users(df, min_post)
    q2idx, u2idx, question_ids, user_ids = build_node_maps(df, keep_users)

    embeddings = question_embeddings(df, question_ids, cache_dir)
    qq = qq_edges(df, question_ids, embeddings)
    t_test = first_test_time(df)
    common = {'n_users': len(user_ids), 'n_questions': len(question_ids), 'q_x': embeddings, 'qq': qq,
              'user_x': torch.arange(len(user_ids)), 'q_x64': embeddings.to(torch.float64)}     # model inputs: user ids, SBERT features

    ## standard: training graph
    train_df = df[df['train_test'] == 'train']
    train_dated = train_df[train_df['temporal_weight'].notna()]
    train_uq, train_w = build_uq_edges(train_dated[train_dated['AScore'] > 0], q2idx, u2idx)

    ## refit: training graph = test graph
    trainval = df[df['train_test'].isin(['train', 'val'])]
    refit_src = trainval[pd.to_datetime(trainval['ACreationDate'], errors='coerce') < t_test].copy()
    refit_src['temporal_weight'] = recency_to(refit_src, t_test)
    refit_uq, refit_w = build_uq_edges(refit_src[refit_src['AScore'] > 0], q2idx, u2idx)

    standard = dict(common, train_uq=train_uq, train_w=train_w, val_eval=build_eval_pairs(df, 'val', q2idx, u2idx))
    refit = dict(common, train_uq=refit_uq, train_w=refit_w, test_uq=refit_uq, test_w=refit_w,
                 test_eval=build_eval_pairs(df, 'test', q2idx, u2idx), test_targets=test_targets(df, q2idx, u2idx), q2idx=q2idx, u2idx=u2idx)

    return standard, refit



def cosh(x, clamp=15):
    return x.clamp(-clamp, clamp).cosh()


def sinh(x, clamp=15):
    return x.clamp(-clamp, clamp).sinh()


## spatial d-vectors -> tangent vectors at the origin (time coordinate 0)
def tangent0(v):
    return torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1)


## puts x on the hyperboloid (time coordinate from the spatial ones)
def proj(x, c):

    K = 1.0 / c
    y_sqnorm = (x[..., 1:] ** 2).sum(dim=-1, keepdim=True)
    return torch.cat([torch.sqrt(torch.clamp(K + y_sqnorm, min=EPS)), x[..., 1:]], dim=-1)


## exp_o(u) of a tangent vector at the origin
def expmap0(u, c):

    sqrtK = (1.0 / c) ** 0.5
    v = u[..., 1:]
    v_norm = torch.clamp(v.norm(p=2, dim=-1, keepdim=True), min=MIN_NORM)
    theta = v_norm / sqrtK
    return proj(torch.cat([sqrtK * cosh(theta), sqrtK * sinh(theta) * v / v_norm], dim=-1), c)


## log_o(x): a tangent vector at the origin
def logmap0(x, c):

    sqrtK = (1.0 / c) ** 0.5
    y = x[..., 1:]
    y_norm = torch.clamp(y.norm(p=2, dim=-1, keepdim=True), min=MIN_NORM)
    return tangent0(sqrtK * torch.asinh(y_norm / sqrtK) * y / y_norm)              # asinh(|y| / sqrt K) = arcosh(x_0 / sqrt K)


### the aggregation below is computed in polar coordinates, because the ambient formulas of log_x and exp_x lose all their digits for
### points far from the origin (radius ~ 15): a point = its radius r (in units of sqrt K) and its unit direction n, a tangent vector
### at it = its component a along the outward unit vector and its part b orthogonal to n
## spatial vectors y (in units of sqrt K) -> radius r = asinh |y| and direction n (e_1 at the origin)
def polar(y):

    s2 = (y * y).sum(dim=-1, keepdim=True)
    zero = s2 <= torch.finfo(y.dtype).tiny
    s = torch.where(zero, torch.ones_like(s2), s2).sqrt()
    e1 = torch.zeros_like(y)
    e1[..., 0] = 1.0
    return torch.where(zero, torch.zeros_like(s), torch.asinh(s)), torch.where(zero, e1, y / s)


## log_x(y) as (a, b), of length d(x, y), at most max_dist; cosh d - 1 = 2 sinh^2((r_x - r_y) / 2) + sinh r_x sinh r_y (1 - cos angle)
def log_polar(rx, nx, ry, ny, max_dist):

    diff = ny - nx
    h = (diff * diff).sum(dim=-1, keepdim=True) / 2                                 # 1 - cos(angle between x and y)
    cm1 = (2 * torch.sinh((rx - ry) / 2) ** 2 + torch.sinh(rx) * torch.sinh(ry) * h).clamp(min=1e-30)
    f = (2 * torch.asinh((cm1 / 2).sqrt())).clamp(max=max_dist) / (cm1 * (cm1 + 2)).sqrt()              # length / sinh d
    sinh_y = torch.sinh(ry)
    return f * (torch.sinh(ry - rx) - torch.cosh(rx) * sinh_y * h), f * sinh_y * (diff + h * nx)


## exp_x of the tangent vector (a, b) at x = (r, n), its length clamped at 15; returns the spatial vector of the result
def exp_polar(r, n, a, b, clamp=15.0):

    b = b - (b * n).sum(dim=-1, keepdim=True) * n
    b2 = (b * b).sum(dim=-1, keepdim=True)
    s = (a * a + b2).clamp(min=1e-30).sqrt()
    sc = s.clamp(max=clamp)
    inward = a < 0                                                                  # 1 + cos(angle to the outward direction)
    one_plus_cos = torch.where(inward, b2 / (s * torch.where(inward, s - a, s)), 1 + a / s)
    return (torch.sinh(r - sc) + torch.cosh(r) * torch.sinh(sc) * one_plus_cos) * n + torch.sinh(sc) / s * b



### the graph as one list of messages src -> dst over all nodes (users 0..n_u-1, then questions): user -> question, question -> user,
### question <-> question; LightGCN's symmetric normalisation of the weighted adjacency, w_vj = a_vj / sqrt(d_v d_j), d = weighted degree,
### a = recency weight on user-question edges and 1 on question-question edges
def graph_weights(d, uq, uq_w):

    n_u = d['n_users']
    qu, qq = uq.flip(0), d['qq']
    src = torch.cat([uq[0], qu[0] + n_u, qq[0] + n_u])
    dst = torch.cat([uq[1] + n_u, qu[1], qq[1] + n_u])
    a = torch.cat([uq_w.to(torch.float64), uq_w.to(torch.float64), torch.ones(qq.size(1)).to(torch.float64)])
    deg = torch.zeros(n_u + d['n_questions'], dtype=torch.float64).index_add_(0, dst, a)

    return src, dst, a * deg[src].rsqrt() * deg[dst].rsqrt()


## exp_{x_v}( sum_j w_vj log_{x_v}(x_j) + (1 - sum_j w_vj) log_{x_v}(o) ) for every node v
def general_point_aggregate(x, src, dst, w, c):

    sqrtK = (1.0 / c) ** 0.5
    r, e = polar(x[..., 1:] / sqrtK)
    max_dist = math.sqrt(SQDIST_MAX) / sqrtK
    a, b = log_polar(r[dst], e[dst], r[src], e[src], max_dist)
    w = w.unsqueeze(-1)
    a = torch.zeros_like(r).index_add_(0, dst, w * a)
    b = torch.zeros_like(e).index_add_(0, dst, w * b)
    mass = torch.zeros_like(r).index_add_(0, dst, w)
    a = a - (1.0 - mass) * r.clamp(max=max_dist)                                    # log_x(o) = -r along the outward direction

    return proj(tangent0(exp_polar(r, e, a, b) * sqrtK), c)


class HiTER(torch.nn.Module):

    ## inputs: a free user table (xavier, as LKGR) and a bias-free projection of the questions' SBERT features; trainable curvature
    def __init__(self, n_users, q_dim, dim, c_init=1.0):

        super().__init__()
        self.c = torch.nn.Parameter(torch.tensor([float(c_init)]))
        self.user = torch.nn.Parameter(torch.empty(n_users, dim))
        self.question = torch.nn.Linear(q_dim, dim, bias=False)
        with torch.no_grad():
            full = torch.empty(n_users, dim + 1)
            torch.nn.init.xavier_uniform_(full, gain=torch.nn.init.calculate_gain('relu'))
            self.user.copy_(full[:, 1:])

    def ego(self, user_x, q_x):
        return torch.cat([self.user[user_x], self.question(q_x)], dim=0)

    ### x^0 = exp_o(E0); n_layers aggregation steps; z = exp_o(mean of the layers' log_o x^(k)); returns user and question embeddings
    def forward(self, user_x, q_x, src, dst, w, n_layers):

        n_u = user_x.size(0)
        c = self.c
        x = expmap0(tangent0(self.ego(user_x, q_x)), c)
        tangents = [logmap0(x, c)]
        for _ in range(n_layers):
            x = general_point_aggregate(x, src, dst, w, c)
            tangents.append(logmap0(x, c))
        z = expmap0(torch.stack(tangents).mean(dim=0), c)

        return z[:n_u], z[n_u:]

    ## score log_o(z_q) . log_o(z_u) of (user, question) pairs [2, B]
    def pair_scores(self, z_u, z_q, pairs):

        u, q = z_u[pairs[0]], z_q[pairs[1]]
        c = self.c
        return (logmap0(u, c) * logmap0(q, c)).sum(dim=-1)

    ## ranking scores [n_q, n_u]
    def score_all_pairs(self, q_emb, u_emb):

        c = self.c
        return logmap0(q_emb, c) @ logmap0(u_emb, c).T

    ### LKGR loss: mean binary cross-entropy of sigmoid(score) on the positive and the negative pairs
    ### + l2 * (mean_rows |e0|^2 / 2 of the pairs' question inputs and of their user inputs)
    def loss(self, z_u, z_q, pos, neg, user_x, q_x, l2):

        s_pos, s_neg = self.pair_scores(z_u, z_q, pos), self.pair_scores(z_u, z_q, neg)
        p = torch.sigmoid(torch.cat([s_pos, s_neg])).clamp(min=1e-6, max=1e6)
        if not ((p >= 0) & (p <= 1)).all():                     # a NaN score: training stops (HiTER_train)
            return p.sum() * float('nan')
        y = torch.cat([torch.ones_like(s_pos), torch.zeros_like(s_neg)])
        loss = F.binary_cross_entropy(p, y)

        e0 = self.ego(user_x, q_x)
        n_u = user_x.size(0)
        reg = half_sq_mean(torch.cat([e0[n_u + pos[1]], e0[n_u + neg[1]]])) + half_sq_mean(torch.cat([e0[pos[0]], e0[neg[0]]]))

        return loss + l2 * reg


## mean over rows of |row|^2 / 2
def half_sq_mean(x):
    return (x.pow(2).sum(dim=-1) / 2.0).mean()



### one negative user per positive pair, uniform over all users, re-drawn while it is a training answerer of that question
def sample_negative_users(edge_index, num_users, num_questions, pos_keys_sorted, pos_by_question, max_rounds=10):

    q = edge_index[1].numpy()
    pool = np.arange(num_users)
    neg_u = pool[np.random.randint(0, len(pool), size=len(q))]
    for _ in range(max_rounds):
        collide = np.isin(neg_u.astype(np.int64) * num_questions + q.astype(np.int64), pos_keys_sorted, assume_unique=False)
        n_collide = collide.sum()
        if n_collide == 0:
            return torch.from_numpy(neg_u).long()
        neg_u[collide] = pool[np.random.randint(0, len(pool), size=n_collide)]

    collide = np.isin(neg_u.astype(np.int64) * num_questions + q.astype(np.int64), pos_keys_sorted, assume_unique=False)
    for i in np.nonzero(collide)[0]:
        valid_negatives = np.setdiff1d(pool, pos_by_question[int(q[i])], assume_unique=False)
        neg_u[i] = np.random.choice(valid_negatives)

    return torch.from_numpy(neg_u).long()


## rank of the true answerer = 1 + #users scored higher + #other users scored equal / 2 (expected rank under random tie-breaking)
def tie_aware_rank(scores, true_scores):

    higher = (scores > true_scores).sum(dim=1)
    tied = (scores == true_scores).sum(dim=1) - 1
    return 1 + higher.double() + tied.double() / 2


### MRR, HIT@1, HIT@3 of the true answerers u_idx for the questions q_idx (graph src, dst, w); every graph user is a candidate
@torch.no_grad()
def rank_eval(model, d, graph, q_idx, u_idx, n_layers):

    model.eval()
    z_u, z_q = model(d['user_x'], d['q_x64'], *graph, n_layers)
    scores = model.score_all_pairs(z_q[q_idx], z_u)
    if torch.isnan(scores).any():
        return float('nan'), float('nan'), float('nan')
    true_scores = scores[torch.arange(len(u_idx)), u_idx].unsqueeze(1)
    ranks = tie_aware_rank(scores, true_scores)

    return (1.0 / ranks).mean().item(), (ranks <= 1).double().mean().item(), (ranks <= 3).double().mean().item()


### training: every epoch one uniform negative user per positive training pair and one full-batch Adam step (weight decay l2);
### validation MRR every eval_every epochs (and at the last epoch), best-validation model of the epochs >= min_epoch kept;
### refit = True: no validation, the model after the last epoch is kept. Returns the model and its epoch
def HiTER_train(d, epochs, eval_every, min_epoch, seed, dim, n_layers, lr, l2, refit=False):

    torch.manual_seed(seed)
    np.random.seed(seed)
    train_graph = graph_weights(d, d['train_uq'], d['train_w'])

    pos = d['train_uq']
    pos_keys_sorted = np.sort(pos[0].numpy().astype(np.int64) * d['n_questions'] + pos[1].numpy().astype(np.int64))
    pos_by_question = {}
    for ui, qi in zip(pos[0].numpy(), pos[1].numpy()):
        pos_by_question.setdefault(int(qi), []).append(int(ui))
    pos_by_question = {k: np.array(v) for k, v in pos_by_question.items()}

    model = HiTER(d['n_users'], d['q_x'].size(-1), dim).to(torch.float64)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2)
    best_val_mrr, best_state, best_epoch = -1.0, None, -1

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        neg_u = sample_negative_users(pos, d['n_users'], d['n_questions'], pos_keys_sorted, pos_by_question)
        neg = torch.stack([neg_u, pos[1]])

        z_u, z_q = model(d['user_x'], d['q_x64'], *train_graph, n_layers)
        loss = model.loss(z_u, z_q, pos, neg, d['user_x'], d['q_x64'], l2)
        if not torch.isfinite(loss):
            print('!! loss became non-finite at epoch {}: training stopped'.format(epoch))
            break
        loss.backward()
        if model.c.item() < CURVATURE_MIN:
            model.c.data.clamp_(min=CURVATURE_MIN)
        optimizer.step()

        last = epoch == epochs - 1
        if refit:
            if last:
                best_epoch, best_state = epoch, {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch % eval_every == 0 or last:
            val_mrr, val_hit1, val_hit3 = rank_eval(model, d, train_graph, *d['val_eval'], n_layers)
            print('epoch {:3d} | loss {:.4f} | val_MRR {:.4f} | val_H@1 {:.4f} | val_H@3 {:.4f}'.format(epoch, loss.item(), val_mrr, val_hit1, val_hit3))
            if val_mrr > best_val_mrr and (epoch >= min_epoch or last):
                best_val_mrr, best_epoch, best_state = val_mrr, epoch, {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise FloatingPointError('training diverged before any valid model')
    model.load_state_dict(best_state)

    return model, best_epoch


## MRR, HIT@1, HIT@3 on the test questions (test graph)
def HiTER_eval(model, d, n_layers):
    return rank_eval(model, d, graph_weights(d, d['test_uq'], d['test_w']), *d['test_eval'], n_layers)


### rankings files: <name>_rankings.csv.gz (question_id, rank, user_id, score, is_true_answerer; every graph user for every test question)
### and <name>_summary.csv (question_id, true_user_id, true_user_rank, reciprocal_rank, n_candidates, note, n_tied)
def HiTER_rankings(model, d, n_layers, out_dir, name, chunk_q=2000):

    q2idx, u2idx = d['q2idx'], d['u2idx']
    idx2u = np.array([None] * len(u2idx), dtype=object)
    for u, i in u2idx.items():
        idx2u[i] = u
    q_ids, target, not_candidate = d['test_targets']
    q_idx = torch.tensor([q2idx[q] for q in q_ids], dtype=torch.long)
    true_local = np.array([u2idx[target[q]] if q in target else -1 for q in q_ids], dtype=np.int64)

    with torch.no_grad():
        model.eval()
        u_emb, q_all = model(d['user_x'], d['q_x64'], *graph_weights(d, d['test_uq'], d['test_w']), n_layers)
    n_cand = u_emb.shape[0]

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, '{}_rankings.csv.gz'.format(name))
    fh = gzip.open(out_path + '.part', 'wt', newline='')
    srows = []
    for s0 in range(0, len(q_ids), chunk_q):
        s1 = min(len(q_ids), s0 + chunk_q)
        with torch.no_grad():
            sc = model.score_all_pairs(q_all[q_idx[s0:s1]], u_emb).double().cpu().numpy()
        for i in range(s1 - s0):
            q, scores_row, true_idx = q_ids[s0 + i], sc[i], true_local[s0 + i]
            if q in target:
                tied = int((scores_row == scores_row[true_idx]).sum()) - 1
                tr = 1 + int((scores_row > scores_row[true_idx]).sum()) + tied / 2
                srows.append((q, target[q], tr, 1.0 / tr, n_cand, 'ranked', tied))
            elif q in not_candidate:
                srows.append((q, not_candidate[q], '', '', n_cand, 'accepted_answerer_not_in_training_set', ''))
            else:
                srows.append((q, '', '', '', n_cand, 'no_accepted_answer', ''))

        order = np.argsort(-sc, axis=1, kind='quicksort')
        pd.DataFrame({'question_id': np.repeat(np.array(q_ids[s0:s1], dtype=object), n_cand),
                      'rank': np.tile(np.arange(1, n_cand + 1, dtype=np.int64), s1 - s0),
                      'user_id': idx2u[order].reshape(-1),
                      'score': np.take_along_axis(sc, order, axis=1).reshape(-1),
                      'is_true_answerer': (order == true_local[s0:s1, None]).astype(np.int8).reshape(-1)}).to_csv(fh, header=s0 == 0, index=False)
    fh.close()
    os.replace(out_path + '.part', out_path)

    pd.DataFrame(srows, columns=['question_id', 'true_user_id', 'true_user_rank', 'reciprocal_rank', 'n_candidates', 'note', 'n_tied']).to_csv(os.path.join(out_dir, '{}_summary.csv'.format(name)), index=False)