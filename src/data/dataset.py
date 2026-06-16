import torch
import os
from tqdm import tqdm
import json
import psutil
import torch_geometric
import argparse
import duckdb

MIN_LEN = 3
MAX_LEN = 64

def load_dataset(year_target, input_window,
                 graph=True, print_info=False,
                 data_dir="../../results/data_prepared",
                 broader_ai_fields=False):
    con = duckdb.connect()
    df_Affil = con.execute(f"""
            SELECT * 
            FROM read_parquet('{data_dir}/affiliations.parquet') 
            """).fetchdf()
    affil_nation_dict = df_Affil.set_index('AffiliationID')['ISO3166Code'].fillna('Unknown').to_dict()
    affil_type_dict   = df_Affil.set_index('AffiliationID')['type'].fillna('Unknown').to_dict()

    if broader_ai_fields:
        df_A = con.execute(f"""
            SELECT * 
            FROM read_parquet('{data_dir}/authors_broader_ai.parquet') 
        """).fetchdf()
    else:
        df_A = con.execute(f"""
            SELECT * 
            FROM read_parquet('{data_dir}/authors.parquet') 
        """).fetchdf()


    if print_info:
        print(f"Current Process Memory Usage: {psutil.Process().memory_info().rss / (1024 ** 3):.2f} GB")

    year_start = year_target - input_window

    with open(os.path.join(data_dir, 'topic_dict.json')) as f:
        topic_dict = json.load(f)

    pad_idx = 0
    topicnum = len(topic_dict)
    cls_idx = topicnum + 1

    ### author profiles (sequence)
    years = range(year_start, year_target)

    author_profiles = {}
    for year in years:
        path = os.path.join(data_dir, f'author_profiles/author_profiles_topic_{year}.json')
        with open(path) as f:
            for k, v in tqdm(json.load(f).items(), disable=not print_info, desc=f'Loading author_profiles for {year}'):
                k = int(k)
                if len(v) > 0:
                    if k not in author_profiles:
                        author_profiles[k] = v
                    else:
                        author_profiles[k].extend(v)
    if print_info:
        print('Sorting author profiles...')
    author_profiles = dict(sorted(author_profiles.items()))
    author_profiles_copy = {}
    for author, seq in tqdm(author_profiles.items(), disable=not print_info, desc='Processing author profiles'):
        if len(seq) >= MIN_LEN:
            # author_profiles_copy[author] = seq
            author_profiles_copy[author] = [cls_idx] + seq[-(MAX_LEN-1):] + [pad_idx] * (MAX_LEN - len(seq) - 1)

    author_profiles = torch.tensor(list(author_profiles_copy.values()), dtype=torch.int16)
    author_list = list(author_profiles_copy.keys())
    set_author = set(author_list)

    con.execute("CREATE OR REPLACE TEMP TABLE target_authors AS "
                "SELECT UNNEST(?::BIGINT[]) AS AuthorID", [author_list])

    ### coauthor
    if graph:
        # author_coauthors = {author:{} for author in author_list}
        # for year in years:
        #     with open(os.path.join(data_dir, f'processed_new/author_coauthors_w/author_coauthors_{year}.json')) as f:
        #         for k, v in tqdm(json.load(f).items(), disable=not print_info, desc=f'Loading author-coauthors for {year}'):
        #             k = int(k)
        #             if len(v) > 0 and k in author_coauthors:
        #                 ac = author_coauthors[k]
        #                 for coauthor, cnt in v.items():
        #                     coauthor_int = int(coauthor)
        #                     ac[coauthor_int] = ac.get(coauthor_int, 0) + cnt

        # # edge_index : (2, E) tensor
        # # edge_weight : (E,) tensor
        # author_index = {a: i for i, a in enumerate(author_list)}

        # coauthor_edge_index = []
        # coauthor_edge_weight = []
        # for key, val in tqdm(author_coauthors.items(), disable=not print_info, desc='Processing author coauthors'):
        #     node_from = author_index[key]
        #     for author, count in val.items():
        #         if author in set_author:
        #             node_to = author_index[author]
        #             coauthor_edge_index.append((node_from, node_to))
        #             coauthor_edge_weight.append(count)
        # coauthor_edge_index = torch.tensor(coauthor_edge_index, dtype=torch.long).t().contiguous()
        # coauthor_edge_weight = torch.tensor(coauthor_edge_weight, dtype=torch.int16)

        df_co = con.execute(f"""
            SELECT c.AuthorID, c.CoAuthorID, SUM(c.Count)::INTEGER AS Count
            FROM read_parquet('{data_dir}/author_coauthors.parquet') c
            SEMI JOIN target_authors a1 ON c.AuthorID = a1.AuthorID
            SEMI JOIN target_authors a2 ON c.CoAuthorID = a2.AuthorID
            WHERE c.Year IN {tuple(years)}
            GROUP BY c.AuthorID, c.CoAuthorID
        """).fetchdf()

        author_index = {a: i for i, a in enumerate(author_list)}
        src = df_co['AuthorID'].map(author_index).values
        dst = df_co['CoAuthorID'].map(author_index).values
        wgt = df_co['Count'].values
        src = torch.tensor(src, dtype=torch.long)
        dst = torch.tensor(dst, dtype=torch.long)

        coauthor_edge_index  = torch.stack([src, dst], dim=0)
        coauthor_edge_weight = torch.tensor(wgt, dtype=torch.int16)
    else:
        coauthor_edge_index = None
        coauthor_edge_weight = None
    
    ### affiliation
    author_affils = {author:{} for author in author_list}
    for year in years:
        with open(os.path.join(data_dir, f'author_affils/author_affils_{year}.json')) as f:
            for k, v in tqdm(json.load(f).items(), disable=not print_info, desc=f'Loading author-affils for {year}'):
                k = int(k)
                if len(v) > 0 and k in author_affils:
                    aa = author_affils[k]
                    for affil, cnt in v.items():
                        affil_int = int(affil)
                        aa[affil_int] = aa.get(affil_int, 0) + cnt

    affil_nations = []
    affil_types = []
    affil_nation_fracs = []
    affil_mobiles = []
    affil_mobiles_US_CN = []
    for k, v in tqdm(author_affils.items(), disable=not print_info, desc='Processing author-affils'):
        affil_nat = 'Unknown'
        affil_ty = 'Unknown'
        affil_nat_frac = 0.0
        affil_mobile = False
        affil_mobile_US_CN = False
        if len(v) > 0:
            affil_nation = {}
            affil_type = {}
            # print(f'[ {k} ]')
            for affil, count in v.items():
                nats = affil_nation_dict.get(affil, 'Unknown')
                types = affil_type_dict.get(affil, 'Unknown')
                affil_nation[nats] = affil_nation.get(nats, 0) + count
                affil_type[types] = affil_type.get(types, 0) + count

            affil_nation_sorted = sorted(affil_nation.items(), key=lambda x: x[1], reverse=True)
            affil_type_sorted = sorted(affil_type.items(), key=lambda x: x[1], reverse=True)

            if len(affil_nation) == 1:
                affil_nat = affil_nation_sorted[0][0]
                affil_nat_frac = 1.0
            elif len(affil_nation) > 1:
                affil_nat_frac = affil_nation_sorted[0][1] / sum(affil_nation.values())
                if affil_nation_sorted[0][1] > affil_nation_sorted[1][1]:
                    affil_nat = affil_nation_sorted[0][0]

            if len(affil_nation) > 1:
                affil_mobile = True
                if {'US', 'CN'}.issubset(set(affil_nation.keys())):
                    affil_mobile_US_CN = True

            if len(affil_type) == 1:
                affil_ty = affil_type_sorted[0][0]
            elif len(affil_type) > 1:
                if affil_type_sorted[0][1] > affil_type_sorted[1][1] or affil_type_sorted[1][0] == 'Unknown':
                    affil_ty = affil_type_sorted[0][0]

        affil_nations.append(affil_nat)
        affil_types.append(affil_ty)
        affil_nation_fracs.append(affil_nat_frac)
        affil_mobiles.append(affil_mobile)
        affil_mobiles_US_CN.append(affil_mobile_US_CN)

    # nation, type 인코딩 테이블 구성 (Unknown=0 고정)
    nation_categories = ['Unknown'] + sorted(set(affil_nations) - {'Unknown'})
    type_categories = ['Unknown'] + sorted(set(affil_types) - {'Unknown'})
    nation_enc = {v: i for i, v in enumerate(nation_categories)}
    type_enc   = {v: i for i, v in enumerate(type_categories)}

    nation_tensor = torch.tensor([nation_enc[n] for n in affil_nations], dtype=torch.int16)
    type_tensor = torch.tensor([type_enc[t] for t in affil_types],   dtype=torch.int16)

    nation_frac_tensor = torch.tensor(affil_nation_fracs, dtype=torch.float32)
    mobile_tensor = torch.tensor(affil_mobiles, dtype=torch.bool)
    mobile_US_CN_tensor = torch.tensor(affil_mobiles_US_CN, dtype=torch.bool)


    will_work_set = set()
    path = os.path.join(data_dir, f'author_profiles/author_profiles_topic_{year_target}.json')
    with open(path) as f:
        for k, v in tqdm(json.load(f).items(), disable=not print_info, desc=f'Loading future profiles for {year_target}'):
            k = int(k)
            if len(v) > 0 and k in set_author:
                will_work_set.add(k)

    df_A_year = df_A[df_A['AuthorID'].isin(set_author)]

    set_never_AI_before = set(
        df_A_year[(df_A_year['FirstYear_AI'].isna()) | (df_A_year['FirstYear_AI']>=year_target)]['AuthorID'].values.tolist()
    )
    set_will_AI_this_year = set(
        df_A_year[(df_A_year['FirstYear_AI']==year_target)]['AuthorID'].values.tolist()
    )

    will_work = torch.tensor([author in will_work_set for author in author_list], dtype=torch.bool)
    never_AI_before = torch.tensor([author in set_never_AI_before for author in author_list], dtype=torch.bool)
    will_AI_this_year = torch.tensor([author in set_will_AI_this_year for author in author_list], dtype=torch.bool)

    input_mask = will_work & never_AI_before
    label = will_AI_this_year

    authorID = torch.tensor(author_list, dtype=torch.int64)

    if print_info:
        print(f"Current Process Memory Usage: {psutil.Process().memory_info().rss / (1024 ** 3):.2f} GB")

    researcherData = torch_geometric.data.Data(x=author_profiles, y=label, input_mask=input_mask,
                                                edge_index=coauthor_edge_index, edge_attr=coauthor_edge_weight.to(torch.float32),
                                                authorID=authorID,
                                                nation_tensor=nation_tensor, type_tensor=type_tensor, nation_frac_tensor=nation_frac_tensor,
                                                mobile_tensor=mobile_tensor, mobile_US_CN_tensor=mobile_US_CN_tensor,
                                                affil_nation_categories = nation_categories,
                                                affil_type_categories = type_categories,
                                                topic_dict = topic_dict
                                                )

    return researcherData


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--year-target', type=int, default=2021)
    parser.add_argument('--data-dir', type=str, default='../../results/data_prepared')
    parser.add_argument('--output-dir', type=str, default='../../results/dataset')
    parser.add_argument('--input-window', type=int, default=3)

    parser.add_argument('--broader-ai-fields', action='store_true')
    args = parser.parse_args()
    args.data_dir = os.path.abspath(args.data_dir)
    args.output_dir = os.path.abspath(args.output_dir)

    print("Preparing dataset...")
    data = load_dataset(
        data_dir=args.data_dir,
        year_target=args.year_target,
        input_window=args.input_window,
        graph=True, print_info=True,
        broader_ai_fields=args.broader_ai_fields
    )

    os.makedirs(args.output_dir, exist_ok=True)
    fileName = f'{args.year_target-args.input_window}-{args.year_target-1}>>{args.year_target}'
    fileName += '_broader_ai' if args.broader_ai_fields else ''
    fileName += '.pt'
    torch.save(data, os.path.join(args.output_dir, fileName))

if __name__ == '__main__':
    main()
