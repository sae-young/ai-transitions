import argparse
from pathlib import Path
import os
import json
import random
import torch
import numpy as np
import pandas as pd 
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['font.family'] = 'Arial'
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

from src.data.iso import ISO_TO_COUNTRY
from src.data.discipline import DISCIPLINE_TOPIC_DICT

FOLD_K = 5
NAT_LIST = [
    'US', 'CN', 'GB', 'JP', 'DE',
    'IN', 'IT', 'BR', 'FR', 'CA',
    'KR', 'ES', 'AU', 'IR', 'RU',
    'NL', 'PL', 'TR',
]
AI_FIELDS = [
    'Artificial intelligence', 'Computer vision',
    'Machine learning', 'Natural language processing',
    'Pattern recognition'
]

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def shuffle_indices(input_mask, seed):
    input_indices = torch.where(input_mask)[0]
    n_total = input_indices.shape[0]
    fold_size = n_total // FOLD_K
    set_seed(seed)
    perm = torch.randperm(n_total)
    shuffled_indices = input_indices[perm]
    return fold_size, shuffled_indices

def load_researchers(year, window, input_dir, broader_ai=False):
    fileName = f'{year-window}-{year-1}>>{year}'
    if broader_ai:
        fileName += '_broader_ai'
    fileName += '.pt'
    dataPath = os.path.join(input_dir, fileName)
    if not os.path.exists(dataPath):
        raise FileNotFoundError(f"Data file not found: {dataPath}")
    researcherData = torch.load(dataPath)
    return researcherData

def load_logit(researcherData, preds_dir, preds_file, seed):
    fold_size, shuffled_indices = shuffle_indices(researcherData.input_mask, seed)

    pred_k = []
    test_indices_k = []
    fold_idx_k = []
    count = 0
    for fold_idx in range(FOLD_K):
        if fold_idx < FOLD_K - 1:
            raw = (shuffled_indices[fold_idx * fold_size:(fold_idx + 1) * fold_size])
        else:
            raw = shuffled_indices[fold_idx * fold_size:]
        count += len(raw)
        preds = torch.load(os.path.join(preds_dir, f'{preds_file}_fold{fold_idx+1}_logits.pt'))

        test_indices_k.append(raw.sort().values)
        pred_k.append(preds.cpu())
        fold_idx_k.append(np.full(raw.shape, fold_idx + 1, dtype=np.int32))

    node_indices_all = torch.cat(test_indices_k, dim=0)
    pred_all = torch.cat(pred_k, dim=0)
    df = pd.DataFrame({
        'pred':       pred_all.numpy(),
        'pos':        researcherData.y[node_indices_all].numpy(),
        'nation':     researcherData.nation_tensor[node_indices_all].numpy(),
        'type':       researcherData.type_tensor[node_indices_all].numpy(),
        'nation_frac': researcherData.nation_frac_tensor[node_indices_all].numpy(),
        'fold':       np.concatenate(fold_idx_k)
    })

    df['nation'] = np.take(researcherData.affil_nation_categories, df['nation'].values)
    df['type'] = np.take(researcherData.affil_type_categories, df['type'].values)
    return df

def build_regression_df(researcherData, seed):
    fold_size, shuffled_indices = shuffle_indices(researcherData.input_mask, seed)

    # pub_count: publication counts for each researcher (excluding padding)
    pub_count = researcherData.x[:, 1:].gt(0).sum(dim=1)

    # topic_count: number of distinct research topics for each researcher (excluding padding)
    x_sorted, _ = torch.sort(researcherData.x[:, 1:], dim=1)
    is_nonzero = x_sorted != 0
    is_new = torch.ones_like(x_sorted, dtype=torch.bool)
    is_new[:, 1:] = x_sorted[:, 1:] != x_sorted[:, :-1]
    topic_count = (is_nonzero & is_new).sum(dim=1)

    ai_fields_idx = torch.tensor([researcherData.topic_dict[field] for field in AI_FIELDS])
    # ai_collaborators: number of collaborators who have at least one AI topic
    # non_ai_collaborators: number of collaborators who have no AI topics
    ai_researchers = torch.isin(researcherData.x[:, 1:], ai_fields_idx).any(dim=1)
    src, dst = researcherData.edge_index
    ai_collaborators = torch.bincount(src[ai_researchers[dst]], minlength=researcherData.x.size(0))
    non_ai_collaborators = torch.bincount(src[~ai_researchers[dst]], minlength=researcherData.x.size(0))

    # ai_proximity: AI proximity based on research topics
    #   max: maximum proximity among research topics to AI topics
    seq = researcherData.x[:, 1:].long()
    num_topics = len(researcherData.topic_dict) + 1 # padding: 0
    present = torch.zeros(seq.size(0), num_topics, dtype=torch.bool)
    row_id = torch.arange(seq.size(0)).unsqueeze(1).expand_as(seq)
    valid = seq > 0
    present[row_id[valid], seq[valid]] = True

    freq = present.sum(0).float()
    ai_present = present[:, ai_fields_idx].float()
    co = present.float().T @ ai_present
    denom = torch.sqrt(freq.unsqueeze(1) * freq[ai_fields_idx].unsqueeze(0)).clamp_min(1e-12)
    sim = co / denom
    prox_topic = sim.max(dim=1).values
    prox_topic[0] = 0.0 # padding

    weights = present.float()
    denom = weights.sum(1).clamp_min(1.0)
    sample_prox = prox_topic[seq]
    sample_prox = torch.where(seq > 0, sample_prox, torch.full_like(sample_prox, float('-inf')))
    ai_proximity_max = sample_prox.max(1).values
    ai_proximity_max[torch.isinf(ai_proximity_max)] = 0.0

    test_indices_k = []
    fold_idx_k = []
    count = 0
    for fold_idx in range(FOLD_K):
        if fold_idx < FOLD_K - 1:
            raw = (shuffled_indices[fold_idx * fold_size:(fold_idx + 1) * fold_size])
        else:
            raw = shuffled_indices[fold_idx * fold_size:]
        count += len(raw)

        test_indices_k.append(raw.sort().values)
        fold_idx_k.append(np.full(raw.shape, fold_idx + 1, dtype=np.int32))
    node_indices_all = torch.cat(test_indices_k, dim=0)

    df = pd.DataFrame({
        'pos': researcherData.y[node_indices_all].numpy().astype(int),
        'nation': researcherData.nation_tensor[node_indices_all].numpy(),
        'nation_frac': researcherData.nation_frac_tensor[node_indices_all].numpy(),
        'pub_count': pub_count[node_indices_all].numpy(),
        'topic_count': topic_count[node_indices_all].numpy(),
        'ai_collaborators': ai_collaborators[node_indices_all].numpy(),
        'non_ai_collaborators': non_ai_collaborators[node_indices_all].numpy(),
        'ai_proximity_max': ai_proximity_max[node_indices_all].numpy(),
        'fold': np.concatenate(fold_idx_k)
    })
    df['nation'] = np.take(researcherData.affil_nation_categories, df['nation'].values)

    df['log_pub_count'] = np.log1p(df['pub_count'])
    df['log_topic_count'] = np.log1p(df['topic_count'])
    df['log_ai_collaborators'] = np.log1p(df['ai_collaborators'])
    df['log_non_ai_collaborators'] = np.log1p(df['non_ai_collaborators'])
    return df

def calibrate_platt(df, features=['pred'], nat_threshold=0.5, include_all_samples=False):
    if include_all_samples:
        df_reg = df.copy()
    else:
        df_reg = df[df['nation'].isin(NAT_LIST)].copy()
        if nat_threshold == 1:
            df_reg = df_reg[df_reg['nation_frac'] == 1.0]
        else:
            df_reg = df_reg[df_reg['nation_frac'] > nat_threshold]
    
    df_reg['calibrated_logit'] = np.nan
    for k in df_reg['fold'].unique():
        train_mask = df_reg['fold'] != k
        test_mask = df_reg['fold'] == k
        
        # Fit Platt scaling on out-of-fold data
        X_cal = sm.add_constant(df_reg.loc[train_mask, features].values)
        y_cal = df_reg.loc[train_mask, 'pos'].astype(int).values
        
        calibrator = sm.Logit(y_cal, X_cal).fit(disp=False)
        
        # Apply to fold k: calibrated_logit = beta_0 + beta_1 * raw_logit
        X_test = sm.add_constant(df_reg.loc[test_mask, features], has_constant='add')
        df_reg.loc[test_mask, 'calibrated_logit'] = calibrator.predict(X_test, which='linear')
        # print(f"Fold {k}: beta_0 = {beta_0:.4f}, beta_1 = {beta_1:.4f}")
    return df_reg

def estimate_country_effects(df, nat_threshold=0.5, features=['calibrated_logit']):
    df_reg = df[df['nation'].isin(NAT_LIST)].copy()
    if nat_threshold == 1:
        df_reg = df_reg[df_reg['nation_frac'] == 1.0]
    else:
        df_reg = df_reg[df_reg['nation_frac'] > nat_threshold]

    country_dummies = pd.get_dummies(df_reg['nation'], prefix='nation', drop_first=False)
    # get_dummies에서 순서를 NAT_LIST에 맞게
    country_dummies = country_dummies[[f'nation_{nat}' for nat in NAT_LIST]]
    country_dummies = country_dummies.drop(columns=['nation_US'])  # US를 reference로 명시적으로 제거
    X = pd.concat([
        df_reg[features].reset_index(drop=True),
        country_dummies.reset_index(drop=True)
        ], axis=1)
    X = sm.add_constant(X)
    X = X.astype(float)

    y = df_reg['pos'].astype(int).reset_index(drop=True)
    model = sm.Logit(y, X)
    result = model.fit()
    return result

def extract_country_effects(result):
    params = result.params
    bse = result.bse
    pvalues = result.pvalues
    
    country_rows = []
    country_rows.append({
        'country': 'US',
        'coef': 0.0,
        'se': np.nan,
        'pvalue': np.nan,
    })
    for idx in result.params.index:
        if idx.startswith('nation_'):
            country = idx[len('nation_'):]  # 'nation_CN' -> 'CN'
            country_rows.append({
                'country': country,
                'coef': params[idx],
                'se': bse[idx],
                'pvalue': pvalues[idx],
            })
    return pd.DataFrame(country_rows)

def ReliabilityDiagram(labels, logits, n_bins=25):
    labels = np.asarray(labels)
    predictions = 1 / (1 + np.exp(-logits))
    bins = np.linspace(0, 1, n_bins + 1)
    total_count = len(labels)
    positive_count = labels.sum()
    y1, bins1 = np.histogram(predictions, bins=bins, density=False)
    y2, _ = np.histogram(predictions[labels > 0], bins=bins1, density=False)
    sample_share = y1 / total_count if total_count else np.zeros_like(y1, dtype=float)
    positive_share = y2 / positive_count if positive_count else np.zeros_like(y2, dtype=float)
    plt.figure(figsize=(7,3))
    plt.subplot(1,2,1)
    plt.bar(bins1[:-1], sample_share, color='blue', alpha=0.5, label='Samples', align='edge', width=np.diff(bins1))
    plt.bar(bins1[:-1], positive_share, color='orange', alpha=0.5, label='Positive Samples', align='edge', width=np.diff(bins1))
    plt.xlim(0, 1)
    plt.xlabel('Predicted probability')
    plt.ylabel('Density')
    plt.title("Confidence histogram")
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot([0,1],[0,1], color='black', linestyle='--', alpha=0.5)
    ratio = np.divide(y2, y1, out=np.zeros_like(y2, dtype=float), where=y1 != 0)
    ratio *= np.where(y2 > 10, 1, 0)
    plt.bar(bins1[:-1], ratio, color='blue', label='Confidence', align='edge', width=np.diff(bins1))
    plt.xlabel('Predicted probability')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.gca().yaxis.set_label_position("right")
    plt.gca().yaxis.tick_right()
    plt.ylabel('Observed frequency')
    plt.legend()
    plt.title("Reliability diagram")
    return plt

def get_performance(df):
    auroc = roc_auc_score(df['pos'], df['pred'])
    auprc = average_precision_score(df['pos'], df['pred'])
    prec, recall, _ = precision_recall_curve(df['pos'], df['pred'])
    f1 = np.max(2 * prec * recall / (prec + recall + 1e-12))
    return {
        "auroc": float(auroc),
        "auprc": float(auprc),
        "f1": float(f1),
    }

def performance_and_estimate_from_logit(year, window, input_dir, preds_dir, preds_file, seed, broader_ai=False, nat_threshold=0.5):
    researcherData = load_researchers(year, window, input_dir, broader_ai)
    df = load_logit(researcherData, preds_dir, preds_file, seed)
    performance = get_performance(df)
    df = calibrate_platt(df, nat_threshold=nat_threshold)
    result = estimate_country_effects(df, nat_threshold=nat_threshold)
    country_effects = extract_country_effects(result)
    return performance, country_effects

def compare_estimates(estimates, estimates_base):
    estimates_cmp = estimates[['country', 'coef', 'pvalue']].rename(
        columns={'coef': 'coef_cmp', 'pvalue': 'pvalue_cmp'}
    )
    estimates_base_cmp = estimates_base[['country', 'coef', 'pvalue']].rename(
        columns={'coef': 'coef_base', 'pvalue': 'pvalue_base'}
    )
    comparison = estimates_cmp.merge(estimates_base_cmp, on='country', validate='one_to_one')

    valid_coef = (
        (comparison['country'] != 'US')
        & comparison['coef_cmp'].notna()
        & comparison['coef_base'].notna()
    )
    rho, p = spearmanr(
        comparison.loc[valid_coef, 'coef_cmp'],
        comparison.loc[valid_coef, 'coef_base'],
    )

    sig_base_pos = (comparison['coef_base'] > 0) & (comparison['pvalue_base'] < 0.01)
    sig_base_neg = (comparison['coef_base'] < 0) & (comparison['pvalue_base'] < 0.01)
    sig_base_null = comparison['pvalue_base'] >= 0.01
    sig_category_base = pd.Series(np.select(
        [sig_base_pos, sig_base_neg, sig_base_null],
        ['pos', 'neg', 'null'],
        default=None
    ), index=comparison.index)
    sig_pos = (comparison['coef_cmp'] > 0) & (comparison['pvalue_cmp'] < 0.01)
    sig_neg = (comparison['coef_cmp'] < 0) & (comparison['pvalue_cmp'] < 0.01)
    sig_null = comparison['pvalue_cmp'] >= 0.01
    sig_category = pd.Series(np.select(
        [sig_pos, sig_neg, sig_null],
        ['pos', 'neg', 'null'],
        default=None
    ), index=comparison.index)
    valid_sig = valid_coef & sig_category_base.notna() & sig_category.notna()
    n_conc = (sig_category_base[valid_sig] == sig_category[valid_sig]).sum()
    return {
        "spearman": float(rho),
        "spearman_n": int(valid_coef.sum()),
        "significant_concordance": int(n_conc),
        "significant_concordance_total": int(valid_sig.sum()),
    }

# APP: average predicted probability for each group
def compute_country_APP(df, result, nat_threshold=0.5):
    df_reg = df[df['nation'].isin(NAT_LIST)].copy()
    if nat_threshold == 1:
        df_reg = df_reg[df_reg['nation_frac'] == 1.0]
    else:
        df_reg = df_reg[df_reg['nation_frac'] > nat_threshold]
    df_reg = df_reg.reset_index(drop=True)

    country_dummies = pd.get_dummies(df_reg['nation'], prefix='nation', drop_first=False)
    # get_dummies에서 순서를 NAT_LIST에 맞게
    country_dummies = country_dummies[[f'nation_{nat}' for nat in NAT_LIST]]
    country_dummies = country_dummies.drop(columns=['nation_US'])  # US를 reference로 명시적으로 제거
    X = pd.concat([
        df_reg['calibrated_logit'].reset_index(drop=True),
        country_dummies.reset_index(drop=True)
    ], axis=1)
    X = sm.add_constant(X)
    X = X.astype(float)

    pp = result.predict(X, which='mean')
    app_adj = pp.groupby(df_reg['nation']).mean().to_frame(name='APP_adj')

    df_reg['calibrated_prob'] = 1 / (1 + np.exp(-df_reg['calibrated_logit']))
    app_comp = df_reg.groupby('nation')['calibrated_prob'].mean().to_frame(name='APP_comp')
    app = pd.concat([app_adj, app_comp], axis=1)
    return app

def plot_app(app, ax=None, yticks=True, legend=True):
    if ax is None:
        fig, ax = plt.subplots(figsize=(4,6))
    else:
        fig = ax.get_figure()
    for i, nat in enumerate(NAT_LIST):
        ax.scatter(app.loc[nat, 'APP_comp'], i, color='#264653', marker='o', alpha=0.8, s=25, label='APP-comp' if i == 0 else None)
        ax.scatter(app.loc[nat, 'APP_adj'], i, color='#2a9d8f', marker='^', alpha=0.8, s=40, label='APP-adj' if i == 0 else None)
        ax.plot([app.loc[nat, 'APP_comp'], app.loc[nat, 'APP_adj']], [i, i], color='#2a9d8f', linewidth=1.0, alpha=0.9)
        ax.axhline(i, linestyle='-', linewidth=0.3, color='gray', alpha=0.5)
    if legend:
        ax.legend(loc='upper left', bbox_to_anchor=(0.98, 1), frameon=False)
    if yticks:
        ax.set_yticks(range(len(NAT_LIST)), [ISO_TO_COUNTRY[nat] for nat in NAT_LIST])
        ax.set_ylabel('Nation')
    else:
        ax.set_yticks([])
    ax.set_xlim(0, 0.04)
    ax.invert_yaxis()
    ax.yaxis.set_tick_params(direction='in')
    ax.set_xlabel(f'Average Predictive Probability')
    return fig, ax

def build_discipline_tensor(researcherData):
    discipline_names = list(DISCIPLINE_TOPIC_DICT.keys())
    num_disciplines = len(discipline_names)

    topic_seq = researcherData.x[:, 1:].long().clone()
    device = topic_seq.device
    N, L = topic_seq.shape

    max_topic_id = int(topic_seq.max().item())
    topic_to_discipline = torch.zeros(max_topic_id + 1, dtype=torch.long, device=device)

    for d, topics in enumerate(DISCIPLINE_TOPIC_DICT.values(), start=1):
        topic_to_discipline[torch.tensor(topics, device=device)] = d

    discipline_seq = topic_to_discipline[topic_seq]   # [N, L]

    counts = torch.zeros(N, num_disciplines + 1, dtype=torch.long, device=device)
    counts.scatter_add_(1, discipline_seq, (discipline_seq > 0).long())

    positions = torch.arange(L, device=device).unsqueeze(0).expand(N, L)
    latest_pos = torch.full((N, num_disciplines + 1), -1, dtype=torch.long, device=device)
    latest_pos.scatter_reduce_(1, discipline_seq, positions, reduce='amax', include_self=True)

    counts = counts[:, 1:]
    latest_pos = latest_pos[:, 1:]

    score = counts * (L + 1) + (latest_pos + 1)

    discipline_tensor = score.argmax(dim=1)
    has_any_discipline = counts.sum(dim=1) > 0
    discipline_tensor = torch.where(
        has_any_discipline,
        discipline_tensor,
        torch.full_like(discipline_tensor, -1)
    )
    return discipline_tensor, discipline_names

def build_discipline_df(researcherData, seed):
    fold_size, shuffled_indices = shuffle_indices(researcherData.input_mask, seed)
    discipline_tensor, discipline_names = build_discipline_tensor(researcherData)

    test_indices_k = []
    fold_idx_k = []
    count = 0
    for fold_idx in range(FOLD_K):
        if fold_idx < FOLD_K - 1:
            raw = (shuffled_indices[fold_idx * fold_size:(fold_idx + 1) * fold_size])
        else:
            raw = shuffled_indices[fold_idx * fold_size:]
        count += len(raw)

        test_indices_k.append(raw.sort().values)
        fold_idx_k.append(np.full(raw.shape, fold_idx + 1, dtype=np.int32))
    node_indices_all = torch.cat(test_indices_k, dim=0)
    df_discipline = pd.DataFrame({
        'pos':        researcherData.y[node_indices_all].numpy(),
        'nation':     researcherData.nation_tensor[node_indices_all].numpy(),
        'discipline': discipline_tensor[node_indices_all].numpy(),
        'fold':       np.concatenate(fold_idx_k)
    })
    df_discipline['nation'] = np.take(researcherData.affil_nation_categories, df_discipline['nation'].values)
    df_discipline['discipline'] = df_discipline['discipline'].map(lambda x: discipline_names[x] if x >= 0 else 'Unknown')
    return df_discipline

def build_exploratory_df(researcherData, estimates_base, estimates_UA):
    discipline_tensor, discipline_names = build_discipline_tensor(researcherData)

    ai_fields_idx = torch.tensor([researcherData.topic_dict[field] for field in AI_FIELDS])
    ai_researchers = torch.isin(researcherData.x[:, 1:], ai_fields_idx).any(dim=1)

    df_nat = pd.DataFrame({
        'nation':     researcherData.nation_tensor.numpy(),
        'nation_frac': researcherData.nation_frac_tensor.numpy(),
        'discipline': discipline_tensor.numpy(),
        'ai':        ai_researchers.numpy(),
    })
    df_nat['nation'] = np.take(researcherData.affil_nation_categories, df_nat['nation'].values)
    df_nat['discipline'] = df_nat['discipline'].map(lambda x: discipline_names[x] if x >= 0 else 'Unknown')

    df_nat = df_nat[df_nat['nation'].isin(NAT_LIST)].copy()
    df_nat = df_nat[df_nat['nation_frac'] > 0.5].reset_index(drop=True)

    nat_summary = df_nat.groupby('nation').apply(lambda g: pd.Series({
        'CS': (g['discipline'] == 'Computer science').mean(),
        'AI': (g['ai'] == True).mean(),
        'nonAI_nonCS': ((g['discipline'] != 'Computer science') & (~g['ai'])).mean(),
        'nonAI_CS': ((g['discipline'] == 'Computer science') & (~g['ai'])).mean(),
        'AI_CS': ((g['discipline'] == 'Computer science') & (g['ai'])).mean(),
        'AI_nonCS': ((g['discipline'] != 'Computer science') & (g['ai'])).mean(),
    })).reset_index()
    nat_summary = nat_summary.set_index('nation').loc[NAT_LIST].reset_index()

    nat_summary['estimate_base'] = estimates_base['coef'].values
    nat_summary['estimate_base_se'] = estimates_base['se'].values
    nat_summary['estimate_UA'] = estimates_UA['coef'].values
    nat_summary['estimate_UA_se'] = estimates_UA['se'].values
    nat_summary = nat_summary[nat_summary['nation'] != 'US'].reset_index(drop=True)
    return nat_summary

def plot_scatter_WLS(nat_summary, var, label):
    plt.figure(figsize=(7, 3.5))
    plt.subplot(1,2,1)
    wls_w = 1/nat_summary['estimate_UA_se']**2
    wls_y = nat_summary['estimate_UA']
    wls_x = nat_summary[var]
    regression_result = sm.WLS(wls_y, sm.add_constant(wls_x), weights=wls_w).fit()
    pred = regression_result.get_prediction(sm.add_constant(wls_x))
    pred_summary = pred.summary_frame(alpha=0.05)
    plt.errorbar(wls_x, wls_y, yerr=1.96 * wls_w**-0.5,fmt='o', alpha=0.5, capsize=2, ms=4, elinewidth=1, color='red', label='Observed')
    sorted_indices = np.argsort(wls_x.values.flatten())
    plt.plot(wls_x.iloc[sorted_indices], pred_summary['mean'].iloc[sorted_indices], color='red', linestyle='--', linewidth=1, label='Fitted')
    plt.fill_between(wls_x.iloc[sorted_indices], pred_summary['mean_ci_lower'].iloc[sorted_indices], pred_summary['mean_ci_upper'].iloc[sorted_indices], color='red', alpha=0.2, label='95% CI')
    plt.xlabel(label)
    plt.ylabel('Fixed Effect Estimates (Unadjusted)')
    p_value = regression_result.pvalues.iloc[-1]
    stats_text = f"p-value = {p_value:.3f}"
    plt.text(0.05, 0.95, stats_text, transform=plt.gca().transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(fc='white', alpha=0.5))

    plt.subplot(1,2,2)
    wls_w = 1/nat_summary['estimate_base_se']**2
    wls_y = nat_summary['estimate_base']
    regression_result = sm.WLS(wls_y, sm.add_constant(wls_x), weights=wls_w).fit()
    pred = regression_result.get_prediction(sm.add_constant(wls_x))
    pred_summary = pred.summary_frame(alpha=0.05)
    plt.errorbar(wls_x, wls_y, yerr=1.96 * wls_w**-0.5,fmt='o', alpha=0.5, capsize=2, ms=4, elinewidth=1, color='blue', label='Observed')
    sorted_indices = np.argsort(wls_x.values.flatten())
    plt.plot(wls_x.iloc[sorted_indices], pred_summary['mean'].iloc[sorted_indices], color='blue', linestyle='--', linewidth=1, label='Fitted')
    plt.fill_between(wls_x.iloc[sorted_indices], pred_summary['mean_ci_lower'].iloc[sorted_indices], pred_summary['mean_ci_upper'].iloc[sorted_indices], color='blue', alpha=0.2, label='95% CI')
    plt.xlabel(label)
    plt.ylabel('Fixed Effect Estimates (Full)')
    p_value = regression_result.pvalues.iloc[-1]
    stats_text = f"p-value = {p_value:.3f}"
    plt.text(0.05, 0.95, stats_text, transform=plt.gca().transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(fc='white', alpha=0.5))
    plt.tight_layout()
    return plt

def country_specific_performance_from_logit(year, window, input_dir, preds_dir, preds_file, seed, broader_ai=False, nat_threshold=0.5):
    researcherData = load_researchers(year, window, input_dir, broader_ai)
    df = load_logit(researcherData, preds_dir, preds_file, seed)
    country_performance = {}
    for nat in NAT_LIST:
        df_nat = df[df['nation'] == nat]
        country_performance[nat] = get_performance(df_nat)
    return country_performance

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--window", type=int, default=3)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--preds-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--appendix", action='store_true')
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.appendix:
        researcherData = load_researchers(args.year, args.window, args.data_dir)
        df_base = load_logit(researcherData, args.preds_dir, 'TFGNN_window3', seed=args.seed)
        df_base = calibrate_platt(df_base, nat_threshold=0.5)
        result_base = estimate_country_effects(df_base, nat_threshold=0.5)
        ReliabilityDiagram(df_base['pos'], df_base['pred']).savefig(out_dir / f"Sec_4_1_2-figure4-reliability_diagram_orig.png", dpi=300, bbox_inches='tight')
        ReliabilityDiagram(df_base['pos'], df_base['calibrated_logit']).savefig(out_dir / f"Sec_4_1_2-figure4-reliability_diagram_calibrated.png", dpi=300, bbox_inches='tight')
        df_base['calibrated_prob'] = 1 / (1 + np.exp(-df_base['calibrated_logit']))
        with open(out_dir / f"Sec_4_1_2-calibration_stats.json", "w") as f:
            json.dump({
                "base_transition_rate": df_base['pos'].mean(),
                "calibrated_prob_below_0.1": (df_base['calibrated_prob'] < 0.1).mean(),
            }, f, indent=2)

        df_lr = build_regression_df(researcherData, seed=args.seed)
        features = ['log_pub_count', 'log_topic_count', 'log_ai_collaborators', 'log_non_ai_collaborators', 'ai_proximity_max']
        df_lr = calibrate_platt(df_lr, features=features)
        df_lr['pred'] = df_lr['calibrated_logit']
        result_UA = estimate_country_effects(df_lr, features=[])
        result_lr = estimate_country_effects(df_lr, features=['calibrated_logit'])
        with open(out_dir / f"Sec_4_2_1-table3-regression_unadjusted.csv", "w") as f:
            f.write(result_UA.summary().as_csv())
        with open(out_dir / f"Sec_4_2_1-table3-regression_LR.csv", "w") as f:
            f.write(result_lr.summary().as_csv())
        with open(out_dir / f"Sec_4_2_1-table3-regression_baseline.csv", "w") as f:
            f.write(result_base.summary().as_csv())

        estimates_UA = extract_country_effects(result_UA)
        performance_lr = get_performance(df_lr)
        estimates_lr = extract_country_effects(result_lr)
        performance_base, estimates_base = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_window3', seed=args.seed)
        performance_lstm, estimates_lstm = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='LSTMonly', seed=args.seed)
        performance_tf, estimates_tf = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFonly', seed=args.seed)
        performance_gnn, estimates_gnn = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='GNNonly', seed=args.seed)
        performance_lstmg, estimates_lstmg = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='LSTMGNN', seed=args.seed)
        with open(out_dir / f"Sec_4_1_1-table2-comparison.json", "w") as f:
            json.dump({
                "TFGNN (base)": {
                    "performance": performance_base,
                    "comparison_to_base": None,
                },
                "Unadjusted": {
                    "performance": None,
                    "comparison_to_base": compare_estimates(estimates_UA, estimates_base),
                },
                "LR": {
                    "performance": performance_lr,
                    "comparison_to_base": compare_estimates(estimates_lr, estimates_base),
                },
                "LSTMonly": {
                    "performance": performance_lstm,
                    "comparison_to_base": compare_estimates(estimates_lstm, estimates_base),
                },
                "TFonly": {
                    "performance": performance_tf,
                    "comparison_to_base": compare_estimates(estimates_tf, estimates_base),
                },
                "GNNonly": {
                    "performance": performance_gnn,
                    "comparison_to_base": compare_estimates(estimates_gnn, estimates_base),
                },
                "LSTMGNN": {
                    "performance": performance_lstmg,
                    "comparison_to_base": compare_estimates(estimates_lstmg, estimates_base),
                },
            }, f, indent=2)

        app = compute_country_APP(df_base, result_base)
        plot_app(app)[0].savefig(out_dir / f"Sec_4_2_1-figure5-APP.png", dpi=300, bbox_inches='tight')

        df_discipline = build_discipline_df(researcherData, seed=args.seed)
        df_base['discipline'] = df_discipline.loc[df_base.index, 'discipline'].values

        fig, axes = plt.subplots(2, 2, figsize=(8, 10))
        for j, d in enumerate(['Computer science', 'Engineering', 'Mathematics', 'Physics']):
            df_base_discipline = df_base[df_base['discipline'] == d]
            result_base_discipline = estimate_country_effects(df_base_discipline, nat_threshold=0.5)
            with open(out_dir / f"Appendix_B-tableB1-regression_{d}.csv", "w") as f:
                f.write(result_base_discipline.summary().as_csv())
            app_discipline = compute_country_APP(df_base_discipline, result_base_discipline)
            ax = axes[j // 2, j % 2]
            plot_app(app_discipline, ax=ax, yticks=(j % 2 == 0), legend=(j % 2 == 1))
            if d == 'Computer science':
                ax.set_xlim(0, 0.2)
            else:
                ax.set_xlim(0, 0.06)
            ax.set_title(d)
        fig.tight_layout()
        fig.savefig(out_dir / f"Sec_4_2_2-B-figure6-APP_by_discipline.png", dpi=300, bbox_inches='tight')

        nat_summary = build_exploratory_df(researcherData, estimates_base, estimates_UA)
        plot_scatter_WLS(nat_summary, var='AI_CS', label='Share of AI CS Researchers').savefig(out_dir / f"Sec_4_2_3-figure7-WLS_AI_CS.png", dpi=300, bbox_inches='tight')
        plot_scatter_WLS(nat_summary, var='nonAI_CS', label='Share of non-AI CS Researchers').savefig(out_dir / f"Sec_4_2_3-figure7-WLS_nonAI_CS.png", dpi=300, bbox_inches='tight')
        plot_scatter_WLS(nat_summary, var='AI_nonCS', label='Share of AI non-CS Researchers').savefig(out_dir / f"Sec_4_2_3-figure7-WLS_AI_nonCS.png", dpi=300, bbox_inches='tight')
        plot_scatter_WLS(nat_summary, var='nonAI_nonCS', label='Share of non-AI non-CS Researchers').savefig(out_dir / f"Sec_4_2_3-figure7-WLS_nonAI_nonCS.png", dpi=300, bbox_inches='tight')    
        plot_scatter_WLS(nat_summary, var='CS', label='Share of CS Researchers').savefig(out_dir / f"Sec_4_2_3-figure7-WLS_CS.png", dpi=300, bbox_inches='tight')
        plot_scatter_WLS(nat_summary, var='AI', label='Share of AI Researchers').savefig(out_dir / f"Sec_4_2_3-figure7-WLS_AI.png", dpi=300, bbox_inches='tight')
    else:
        performance_base, estimates_base = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_window3', seed=args.seed)

        performance_broadAI, estimates_broadAI = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_broaderAI', seed=args.seed, broader_ai=True)

        performance_win1, estimates_win1 = performance_and_estimate_from_logit(args.year, 1, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_window1', seed=args.seed)
        performance_win2, estimates_win2 = performance_and_estimate_from_logit(args.year, 2, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_window2', seed=args.seed)
        performance_win4, estimates_win4 = performance_and_estimate_from_logit(args.year, 4, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_window4', seed=args.seed)
        performance_win5, estimates_win5 = performance_and_estimate_from_logit(args.year, 5, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_window5', seed=args.seed)

        _, estimates_nat_08 = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_window3', seed=args.seed, nat_threshold=0.8)
        _, estimates_nat_10 = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_window3', seed=args.seed, nat_threshold=1.0)

        performance_dim48, estimates_dim48 = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_dim48', seed=args.seed)
        performance_dim64, estimates_dim64 = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_dim64', seed=args.seed)
        performance_dim96, estimates_dim96 = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_dim96', seed=args.seed)
        performance_dim192, estimates_dim192 = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_dim192', seed=args.seed)
        performance_dim384, estimates_dim384 = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_dim384', seed=args.seed)
        performance_layer2, estimates_layer2 = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_layer2_window3', seed=args.seed)

        performance_natbal, estimates_natbal = performance_and_estimate_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN-natbal', seed=args.seed)
        with open(out_dir / f"Appendix_A-tableA1_A5-comparison.json", "w") as f:
            json.dump({
                "TFGNN (base)": {
                    "performance": performance_base,
                    "comparison_to_base": None,
                },
                "Broader AI definition": {
                    "performance": performance_broadAI,
                    "comparison_to_base": compare_estimates(estimates_broadAI, estimates_base),
                },
                "1-year window": {
                    "performance": performance_win1,
                    "comparison_to_base": compare_estimates(estimates_win1, estimates_base),
                },
                "2-year window": {
                    "performance": performance_win2,
                    "comparison_to_base": compare_estimates(estimates_win2, estimates_base),
                },
                "4-year window": {
                    "performance": performance_win4,
                    "comparison_to_base": compare_estimates(estimates_win4, estimates_base),
                },
                "5-year window": {
                    "performance": performance_win5,
                    "comparison_to_base": compare_estimates(estimates_win5, estimates_base),
                },
                "80% nation threshold": {
                    "performance": None,
                    "comparison_to_base": compare_estimates(estimates_nat_08, estimates_base),
                },
                "100% nation threshold": {
                    "performance": None,
                    "comparison_to_base": compare_estimates(estimates_nat_10, estimates_base),
                },
                # models already computed in the main analysis are not repeated here
                # see Sec_4_1_1-table2-comparison.json
                "TFGNN (dim48)": {
                    "performance": performance_dim48,
                    "comparison_to_base": compare_estimates(estimates_dim48, estimates_base),
                },
                "TFGNN (dim64)": {
                    "performance": performance_dim64,
                    "comparison_to_base": compare_estimates(estimates_dim64, estimates_base),
                },
                "TFGNN (dim96)": {
                    "performance": performance_dim96,
                    "comparison_to_base": compare_estimates(estimates_dim96, estimates_base),
                },
                "TFGNN (dim192)": {
                    "performance": performance_dim192,
                    "comparison_to_base": compare_estimates(estimates_dim192, estimates_base),
                },
                "TFGNN (dim384)": {
                    "performance": performance_dim384,
                    "comparison_to_base": compare_estimates(estimates_dim384, estimates_base),
                },
                "TFGNN (layer2)": {
                    "performance": performance_layer2,
                    "comparison_to_base": compare_estimates(estimates_layer2, estimates_base),
                },
                "Country-balanced training": {
                    "performance": performance_natbal,
                    "comparison_to_base": compare_estimates(estimates_natbal, estimates_base),
                },
            }, f, indent=2)
        country_specific_base = country_specific_performance_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN_window3', seed=args.seed)
        country_specific_natbal = country_specific_performance_from_logit(args.year, args.window, args.data_dir, preds_dir=args.preds_dir, preds_file='TFGNN-natbal', seed=args.seed)
        with open(out_dir / f"Appendix_A-tableA6-country_specific_performance.json", "w") as f:
            json.dump({
                "Baseline": country_specific_base,
                "Country-balanced training": country_specific_natbal,
            }, f, indent=2)
if __name__ == "__main__":
    main()
