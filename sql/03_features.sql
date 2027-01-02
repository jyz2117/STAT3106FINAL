-- 03_features.sql: join homes to their improvements and build the model features
--
--   features  one row per home, the table the models are trained on
--
-- Each step adds columns to the one before it. NULLIF(x, 0) avoids dividing by zero: the result is NULL.

CREATE OR REPLACE TABLE features AS
WITH joined AS (
    -- LEFT JOIN keeps homes without improvements; they had none, so their counts and areas are 0
    SELECT h.*,
           CAST(COALESCE(COLUMNS(i.* EXCLUDE (KAGGLE_ID, AUX_NEWEST_YR, AUX_N_DATED, AUX_MAIN_WALL)), 0) AS DOUBLE),
           i.AUX_NEWEST_YR,                     -- stays NULL when no structure has a real year
           CAST(COALESCE(i.AUX_N_DATED, 0) AS DOUBLE) AS AUX_N_DATED,
           COALESCE(i.AUX_MAIN_WALL, 'NONE') AS AUX_MAIN_WALL
    FROM homes_clean h
    LEFT JOIN improvement_features i USING (KAGGLE_ID)
),

scored AS (
    SELECT *,
           CAST(CASE CDU_RATING_DESC
                    WHEN 'EXCELLENT'   THEN 8
                    WHEN 'VERY GOOD'   THEN 7
                    WHEN 'GOOD'        THEN 6
                    WHEN 'AVERAGE'     THEN 5
                    WHEN 'FAIR'        THEN 4
                    WHEN 'POOR'        THEN 3
                    WHEN 'VERY POOR'   THEN 2
                    WHEN 'UNDESIRABLE' THEN 1
                    WHEN 'MANUALLY ENTER DEPRECIATION' THEN 5
                    WHEN 'UNASSIGNED'  THEN 5
                    ELSE 4
                END AS DOUBLE) AS CDU_SCORE
    FROM joined
),

-- sizes and ratios of the home itself
ratios AS (
    SELECT *,
           TOT_LIVING_AREA_SF + TOTAL_AUX_AREA AS TOTAL_USABLE_SPACE,
           EFF_YR_BUILT - YR_BUILT             AS REMODEL_GAP,      -- > 0: renovated after it was built
           PCT_COMPLETE < 100                  AS INCOMPLETE,       -- still under construction
           CAST(SPRINKLER_SYS AS BIGINT) + CAST(DECK AS BIGINT) + CAST(SPA AS BIGINT)
               + CAST(POOL AS BIGINT) + CAST(SAUNA AS BIGINT) AS AMENITY_COUNT,
           AREA_SIZE / NULLIF(TOT_LIVING_AREA_SF, 0)          AS LOT_TO_BLDG,
           TOT_LIVING_AREA_SF / NULLIF(NUM_UNITS, 0)          AS SF_PER_UNIT,
           (NUM_FULL_BATHS + 0.5 * NUM_HALF_BATHS) / NULLIF(NUM_BEDROOMS, 0) AS BATHS_PER_BED,
           LN(1 + AREA_SIZE)                   AS LOG_LOT,
           LN(1 + TOT_LIVING_AREA_SF)          AS LOG_LIVING
    FROM scored
),

-- an assessor values a building as cost per sq ft x area x share left after depreciation x share complete
effective AS (
    SELECT *,
           TOT_LIVING_AREA_SF
               * (1 - LEAST(GREATEST(DEPRECIATION_PCT, 0), 100) / 100)
               * (LEAST(GREATEST(PCT_COMPLETE, 0), 100) / 100) AS EFFECTIVE_SF
    FROM ratios
),
effective_total AS (
    SELECT *,
           LN(1 + EFFECTIVE_SF)              AS LOG_EFFECTIVE_SF,
           EFFECTIVE_SF + EFFECTIVE_AUX_AREA AS EFFECTIVE_TOTAL_SF,
           LN(1 + EFFECTIVE_SF + EFFECTIVE_AUX_AREA) AS LOG_EFFECTIVE_TOTAL_SF
    FROM effective
),

-- what is typical in the home's neighborhood (MAP_INFO_2), without using the target
neighborhood AS (
    SELECT *,
           MEDIAN(TOT_LIVING_AREA_SF) OVER nbhd AS NBX_MED_LIVING,
           MEDIAN(ACT_AGE)            OVER nbhd AS NBX_MED_AGE,
           MEDIAN(AREA_SIZE)          OVER nbhd AS NBX_MED_LOT,
           AVG(CDU_SCORE)             OVER nbhd AS NBX_MEAN_CDU,
           COUNT(*)                   OVER nbhd AS NBX_HOMES,
           COUNT(*) OVER (PARTITION BY MAP_INFO_1) AS NBX_HOMES_MAP1
    FROM effective_total
    WINDOW nbhd AS (PARTITION BY MAP_INFO_2)
)

-- how the home compares with its neighborhood
SELECT *,
       TOT_LIVING_AREA_SF / NULLIF(NBX_MED_LIVING, 0) AS LIVING_VS_NBHD,
       ACT_AGE - NBX_MED_AGE                          AS AGE_VS_NBHD,
       AREA_SIZE / NULLIF(NBX_MED_LOT, 0)             AS LOT_VS_NBHD
FROM neighborhood
ORDER BY row_num;
