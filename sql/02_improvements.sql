-- 02_improvements.sql: go from one row per structure to one row per property
--
--   improvement_features  one row per KAGGLE_ID in the improvements file


-- One column per improvement, construction and floor type.
-- First list every value as its own row (KAGGLE_ID, column name, value), then PIVOT turns the names into columns.
CREATE OR REPLACE TABLE improvement_types AS
WITH long_format AS (
    SELECT KAGGLE_ID, 'AUX_AREA_' || REPLACE(UPPER(TRIM(IMPR_TYP_DESC)), ' ', '_') AS feature, AREA_SIZE AS amount
    FROM improvements_clean
    WHERE NOT area_is_count

    UNION ALL
    SELECT KAGGLE_ID, 'AUX_N_' || REPLACE(UPPER(TRIM(IMPR_TYP_DESC)), ' ', '_'), 1
    FROM improvements_clean

    UNION ALL
    SELECT KAGGLE_ID, 'AUX_CONSTR_' || REPLACE(UPPER(TRIM(CONSTR_TYP_DESC)), ' ', '_'), 1
    FROM improvements_clean

    UNION ALL
    SELECT KAGGLE_ID, 'AUX_FLOOR_' || REPLACE(UPPER(TRIM(FLOOR_TYP_DESC)), ' ', '_'), 1
    FROM improvements_clean
),
wide AS (
    PIVOT long_format
    ON feature
    USING SUM(amount)
    GROUP BY KAGGLE_ID
)
-- COLUMNS('...') applies the same expression to every column whose name matches the pattern.
-- A type the property does not have is NULL after the pivot, which means 0 here.
SELECT KAGGLE_ID,
       COALESCE(COLUMNS('^(AUX_AREA_.*)$'), 0)   AS '\1',   -- \1 keeps the original column name
       COALESCE(COLUMNS('^(AUX_N_.*)$'), 0)      AS '\1',
       COALESCE(COLUMNS('^(AUX_CONSTR_.*)$'), 0) AS '\1',
       COALESCE(COLUMNS('^(AUX_FLOOR_.*)$'), 0)  AS '\1'
FROM wide;


CREATE OR REPLACE TABLE improvement_features AS
WITH ranked AS (
    SELECT *,
           -- 1 = the property's largest structure; equal sizes are settled alphabetically so reruns always agree
           ROW_NUMBER() OVER (
               PARTITION BY KAGGLE_ID
               ORDER BY AREA_SIZE DESC, EXT_WALL_DESC
           ) AS size_rank
    FROM improvements_clean
),
totals AS (
    SELECT KAGGLE_ID,
           SUM(AREA_SIZE)                                         AS TOTAL_AUX_AREA,
           -- decimals added in a different order can differ in the last digit, so the order is fixed
           SUM(DEPR_AREA ORDER BY DEPR_AREA)                      AS EFFECTIVE_AUX_AREA,
           COUNT(*)                                               AS AUX_COUNT,
           MAX(DEPRECIATION_PCT)                                  AS MAX_AUX_DEPR,
           CAST(SUM(NUM_STORIES) AS BIGINT)                       AS TOTAL_AUX_STORIES,
           -- most rows hold a placeholder year such as 1000 or 9999, so only real years count
           CAST(MAX(YR_BUILT) FILTER (WHERE YR_BUILT BETWEEN 1800 AND 2030) AS DOUBLE) AS AUX_NEWEST_YR,
           COUNT(*)           FILTER (WHERE YR_BUILT BETWEEN 1800 AND 2030)            AS AUX_N_DATED,
           MAX(EXT_WALL_DESC) FILTER (WHERE size_rank = 1)                             AS AUX_MAIN_WALL
    FROM ranked
    GROUP BY KAGGLE_ID
)
SELECT t.* EXCLUDE (AUX_NEWEST_YR, AUX_N_DATED, AUX_MAIN_WALL),
       p.* EXCLUDE (KAGGLE_ID),
       t.AUX_NEWEST_YR,
       t.AUX_N_DATED,
       t.AUX_MAIN_WALL
FROM totals t
JOIN improvement_types p USING (KAGGLE_ID);
