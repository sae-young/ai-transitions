import os
import json
import argparse
from collections import defaultdict
import duckdb
from tqdm import tqdm
from .iso import COUNTRY_TO_ISO

AI_FIELDS = [
    'Artificial intelligence', 'Computer vision',
    'Machine learning', 'Natural language processing',
    'Pattern recognition'
]

AI_FIELDS_ALT = [
    'Artificial intelligence', 'Computer vision', 'Data mining',
    'Machine learning', 'Natural language processing',
    'Pattern recognition', 'Speech recognition',
]

def _connect(data_dir):
    con = duckdb.connect()

    # Paper
    con.execute(f"""
        CREATE TABLE papers AS
        SELECT PaperID, DocType, Year::INTEGER AS Year
        FROM read_csv('{data_dir}/SciSciNet_PaperDetails.tsv', sep='\t', header=true)
        WHERE DocType IN ('Journal', 'Conference') AND Year >= 1950
    """)

    # Topic (Field)
    # Sub-level field (Alphabetical order, 1-indexed)
    con.execute(f"""
        CREATE TABLE topics AS
        SELECT FieldID,
               ROW_NUMBER() OVER (ORDER BY Field_Name)::INTEGER AS TopicID,
               Field_Name
        FROM read_csv('{data_dir}/SciSciNet_Fields.tsv', sep='\t', header=true)
        WHERE Field_Type = 'Sub'
    """)

    # Paper-Topic
    con.execute(f"""
        CREATE TABLE paper_fields AS
        SELECT pf.PaperID, t.TopicID
        FROM read_csv('{data_dir}/SciSciNet_PaperFields.tsv', sep='\t', header=true) pf
        JOIN topics t ON pf.FieldID = t.FieldID
        JOIN papers p ON pf.PaperID = p.PaperID
    """)
    con.execute("""
        CREATE TABLE paper_topic AS
        SELECT PaperID, MAX(TopicID)::INTEGER AS TopicID
        FROM paper_fields
        GROUP BY PaperID
    """)

    # PaperAuthor
    con.execute(f"""
        CREATE TABLE pa AS
        SELECT DISTINCT pa.PaperID, pa.AuthorID, p.Year
        FROM read_csv('{data_dir}/SciSciNet_PaperAuthorAffiliations.tsv', sep='\t', header=true) pa
        JOIN papers p ON pa.PaperID = p.PaperID
    """)

    con.execute(f"""
        CREATE TABLE paa AS
        SELECT paa.AuthorID,
               TRY_CAST(paa.AffiliationID AS BIGINT) AS AffiliationID,
               p.Year
        FROM read_csv('{data_dir}/SciSciNet_PaperAuthorAffiliations.tsv', sep='\t', header=true) paa
        JOIN papers p ON paa.PaperID = p.PaperID
        WHERE TRY_CAST(paa.AffiliationID AS BIGINT) IS NOT NULL
    """)
    return con


def process_topics(con, output_dir, broader_ai_fields=False):
    # topic_dict
    rows = con.execute(
        "SELECT Field_Name, TopicID FROM topics ORDER BY TopicID"
    ).fetchall()
    topic_dict = {name: tid for name, tid in rows}

    out = os.path.join(output_dir, 'topic_dict.json')
    with open(out, 'w') as f:
        json.dump(topic_dict, f)

    # ai_papers
    if broader_ai_fields:
        ai_fields = AI_FIELDS_ALT
    else:
        ai_fields = AI_FIELDS

    ai_field_idx = set(topic_dict[f] for f in ai_fields)
    con.execute(f"""
        CREATE OR REPLACE TABLE ai_papers AS
        SELECT DISTINCT p.PaperID, p.Year
        FROM papers p
        JOIN paper_fields pf ON p.PaperID = pf.PaperID
        WHERE pf.TopicID IN {tuple(ai_field_idx)}
    """)

def process_author_profiles(con, output_dir, years):
    # author_profiles
    profiles_dir = os.path.join(output_dir, 'author_profiles')
    os.makedirs(profiles_dir, exist_ok=True)

    for year in tqdm(years, desc='author_profiles'):
        rows = con.execute("""
            SELECT pa.AuthorID, list(pt.TopicID) AS topics
            FROM pa
            JOIN paper_topic pt ON pa.PaperID = pt.PaperID
            WHERE pa.Year = ?
            GROUP BY pa.AuthorID
        """, [year]).fetchall()

        profiles = {int(author_id): [int(t) for t in topics]
                    for author_id, topics in rows}

        out = os.path.join(profiles_dir, f'author_profiles_topic_{year}.json')
        with open(out, 'w') as f:
            json.dump(profiles, f)

def process_authors(con, output_dir, broader_ai_fields=False):
    if broader_ai_fields:
        out = os.path.join(output_dir, 'authors_broader_ai.parquet')
    else:
        out = os.path.join(output_dir, 'authors.parquet')

    con.execute(f"""
        COPY (
            WITH all_authors AS (
                SELECT DISTINCT AuthorID
                FROM pa
            ),
            first_ai AS (
                SELECT pa.AuthorID, MIN(pa.Year)::INTEGER AS FirstYear_AI
                FROM pa
                JOIN ai_papers ON pa.PaperID = ai_papers.PaperID
                GROUP BY pa.AuthorID
            )
            SELECT
                a.AuthorID,
                f.FirstYear_AI
            FROM all_authors a
            LEFT JOIN first_ai f USING (AuthorID)
        ) TO '{out}' (FORMAT PARQUET, COMPRESSION 'SNAPPY')
    """)

def process_affiliations(con, data_dir, grid_data_dir, output_dir):
    grid_path = os.path.join(grid_data_dir, 'grid.csv') # ID, Country
    grid_types_path = os.path.join(grid_data_dir, 'full_tables', 'types.csv') # grid_id, type

    con.execute("CREATE OR REPLACE TEMP TABLE iso_map(country VARCHAR, iso VARCHAR)")
    con.executemany("INSERT INTO iso_map VALUES (?, ?)", list(COUNTRY_TO_ISO.items()))

    con.execute(f"""
        CREATE OR REPLACE TABLE affiliations AS
        WITH af AS (
            SELECT
                CAST(AffiliationID AS BIGINT) AS AffiliationID,
                GridID AS GridID,
                ISO3166Code AS AffilISO
            FROM read_csv('{data_dir}/SciSciNet_Affiliations.tsv', sep='\\t', header=true)
        ),
        g AS (
            SELECT
                ID AS GridID,
                Country
            FROM read_csv('{grid_path}', header=true)
        ),
        gt AS (
            SELECT
                grid_id AS GridID,
                type
            FROM read_csv('{grid_types_path}', header=true)
        )
        SELECT
            af.AffiliationID,
            af.GridID,
            g.Country,
            gt.type,
            COALESCE(im.iso, af.AffilISO) AS ISO3166Code
        FROM af
        LEFT JOIN g ON af.GridID = g.GridID
        LEFT JOIN gt ON af.GridID = gt.GridID
        LEFT JOIN iso_map im ON g.Country = im.country
    """)

    out = os.path.join(output_dir, 'affiliations.parquet')
    con.execute(f"COPY affiliations TO '{out}' (FORMAT PARQUET, COMPRESSION 'SNAPPY')")

def process_author_affils(con, output_dir, years):
    affils_dir = os.path.join(output_dir, 'author_affils')
    os.makedirs(affils_dir, exist_ok=True)

    for year in tqdm(years, desc='author_affils'):
        rows = con.execute("""
            SELECT AuthorID, AffiliationID, COUNT(*)::INTEGER AS cnt
            FROM paa
            WHERE Year = ?
            GROUP BY AuthorID, AffiliationID
        """, [year]).fetchall()

        result = defaultdict(dict)
        for author_id, affil_id, cnt in rows:
            result[int(author_id)][int(affil_id)] = cnt

        out = os.path.join(affils_dir, f'author_affils_{year}.json')
        with open(out, 'w') as f:
            json.dump(result, f)

# def process_author_affils2(con):
#     out = os.path.join(PROC_DIR, 'author_affils.parquet')

#     con.execute(f"""
#         COPY (
#             SELECT AuthorID, AffiliationID, COUNT(*)::INTEGER AS Count, Year
#             FROM paa
#             GROUP BY AuthorID, AffiliationID, Year
#         ) TO '{out}' (FORMAT PARQUET, COMPRESSION 'SNAPPY')
#     """)

def process_author_coauthors(con, output_dir, years):
    # coauthors_dir = os.path.join(output_dir, 'author_coauthors')
    # os.makedirs(coauthors_dir, exist_ok=True)

    # for year in tqdm(years, desc='author_coauthors'):
    #     rows = con.execute("""
    #         WITH paper_sizes AS (
    #             SELECT PaperID, COUNT(DISTINCT AuthorID) AS n
    #             FROM pa
    #             WHERE Year = ?
    #             GROUP BY PaperID
    #         ),
    #         valid_pa AS (
    #             SELECT DISTINCT pa.PaperID, pa.AuthorID
    #             FROM pa
    #             JOIN paper_sizes ps ON pa.PaperID = ps.PaperID
    #             WHERE pa.Year = ? AND ps.n BETWEEN 2 AND 9
    #         )
    #         SELECT a.AuthorID, b.AuthorID AS CoAuthorID, COUNT(*)::INTEGER AS cnt
    #         FROM valid_pa a
    #         JOIN valid_pa b ON a.PaperID = b.PaperID AND a.AuthorID != b.AuthorID
    #         GROUP BY a.AuthorID, b.AuthorID
    #     """, [year, year]).fetchall()

    #     result = defaultdict(dict)
    #     for author_id, coauthor_id, cnt in rows:
    #         result[int(author_id)][int(coauthor_id)] = cnt

    #     out = os.path.join(coauthors_dir, f'author_coauthors_{year}.json')
    #     with open(out, 'w') as f:
    #         json.dump(result, f)

    out = os.path.join(output_dir, 'author_coauthors.parquet')
    con.execute(f"""
    COPY (
        WITH paper_sizes AS (
            SELECT PaperID, Year, COUNT(DISTINCT AuthorID) AS n
            FROM pa
            GROUP BY PaperID, Year
        ),
        valid_pa AS (
            SELECT DISTINCT pa.PaperID, pa.AuthorID, pa.Year
            FROM pa
            JOIN paper_sizes ps ON pa.PaperID = ps.PaperID AND pa.Year = ps.Year
            WHERE ps.n BETWEEN 2 AND 9 AND pa.Year IN {tuple(years)}
        )
        SELECT a.AuthorID, b.AuthorID AS CoAuthorID, COUNT(*)::INTEGER AS Count, a.Year
        FROM valid_pa a
        JOIN valid_pa b ON a.PaperID = b.PaperID AND a.AuthorID != b.AuthorID
        GROUP BY a.AuthorID, b.AuthorID, a.Year
    ) TO '{out}' (FORMAT PARQUET, COMPRESSION 'SNAPPY')
    """)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--year-start', type=int, default=2016)
    parser.add_argument('--year-end', type=int, default=2021)
    parser.add_argument('--data-dir', type=str, default='../../../ResearcherDynamics/Scientists/data/SciSciNet/raw')
    parser.add_argument('--grid-data-dir', type=str, default='../../../ResearcherDynamics/Scientists/data/Grid')
    parser.add_argument('--output-dir', type=str, default='../../results/dataset')

    parser.add_argument('--broader-ai-fields', action='store_true')
    args = parser.parse_args()
    args.data_dir = os.path.abspath(args.data_dir)
    args.grid_data_dir = os.path.abspath(args.grid_data_dir)
    args.output_dir = os.path.abspath(args.output_dir)

    years = range(args.year_start, args.year_end + 1)

    os.makedirs(args.output_dir, exist_ok=True)

    if args.broader_ai_fields:
        print("Using broader AI fields, only processing topics and authors...")
    else:
        print("Preparing data...")

    con = _connect(args.data_dir)
    print("Connected to DuckDB")

    process_topics(con, args.output_dir, broader_ai_fields=args.broader_ai_fields) # <1sec
    process_authors(con, args.output_dir, broader_ai_fields=args.broader_ai_fields) # <1sec
    if not args.broader_ai_fields:
        process_affiliations(con, args.data_dir, args.grid_data_dir, args.output_dir) # 1min
        print("Processed topics, authors, affiliations")

        process_author_profiles(con, args.output_dir, years) # 4min
        print("Processed author profiles")

        process_author_affils(con, args.output_dir, years) # 1min
        print("Processed author affiliations")

        process_author_coauthors(con, args.output_dir, years) # 8sec
        print("Processed author coauthors")

if __name__ == '__main__':
    main()
