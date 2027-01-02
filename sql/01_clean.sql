-- 01_clean.sql: fix or blank out values that cannot be right

CREATE OR REPLACE TABLE homes_clean AS
WITH flagged AS (
    SELECT *,
           COUNT(*) OVER (
               PARTITION BY
                   YR_BUILT, EFF_YR_BUILT, ACT_AGE, CDU_RATING_DESC, TOT_MAIN_SF, TOT_LIVING_AREA_SF,
                   PCT_COMPLETE, NUM_STORIES_DESC, CONSTR_FRAM_TYP_DESC, FOUNDATION_TYP_DESC,
                   HEATING_TYP_DESC, AC_TYP_DESC, FENCE_TYP_DESC, EXT_WALL_DESC, BASEMENT_DESC,
                   ROOF_TYP_DESC, ROOF_MAT_DESC, NUM_FIREPLACES, NUM_KITCHENS, NUM_FULL_BATHS,
                   NUM_HALF_BATHS, NUM_WET_BARS, NUM_BEDROOMS, SPRINKLER_SYS, DECK, SPA, POOL, SAUNA,
                   DEPRECIATION_PCT, NUM_UNITS, BLDG_CLASS_CODE, AREA_SIZE, ZONING, CITY, SCHOOLS,
                   SPECIAL_DIST, MAP_INFO_1, MAP_INFO_2
           ) AS DUP_COUNT,
           CASE WHEN AREA_SIZE > 0 THEN AREA_SIZE END AS lot_entered
    FROM homes
)
SELECT * EXCLUDE (lot_entered)
         REPLACE (
             CAST(Y AS DOUBLE) AS Y,
             -- lots under 20 were entered in acres instead of square feet
             CASE WHEN lot_entered < 20 THEN lot_entered * 43560 ELSE lot_entered END AS AREA_SIZE,
             -- placeholder years and impossible ages become NULL
             CAST(CASE WHEN YR_BUILT     >= 1800 THEN YR_BUILT     END AS DOUBLE) AS YR_BUILT,
             CAST(CASE WHEN EFF_YR_BUILT >= 1800 THEN EFF_YR_BUILT END AS DOUBLE) AS EFF_YR_BUILT,
             CAST(CASE WHEN ACT_AGE      <= 300  THEN ACT_AGE      END AS DOUBLE) AS ACT_AGE
         ),
       lot_entered IS NULL               AS LOT_MISSING,
       COALESCE(lot_entered < 20, FALSE) AS LOT_IN_ACRES   -- NULL < 20 is NULL, not FALSE
FROM flagged;

-- IMPROVEMENTS

CREATE OR REPLACE TABLE improvements_clean AS
WITH with_home AS (
    SELECT i.*,
           h.AREA_SIZE AS home_lot,
           CASE WHEN h.TOT_LIVING_AREA_SF > 0 THEN h.TOT_LIVING_AREA_SF END AS home_living,
           UPPER(TRIM(i.IMPR_TYP_DESC)) IN ('POOL', 'SPA', 'TENNIS COURT') AS area_is_count
    FROM improvements i
    LEFT JOIN homes_clean h USING (KAGGLE_ID)
),
checked AS (
    SELECT *,
           NOT area_is_count
           AND (
               AREA_SIZE <= 5                                              -- size was not recorded
               OR AREA_SIZE >= 100000                                      -- too big for any home
               OR COALESCE(home_lot >= 1000 AND AREA_SIZE > 2 * home_lot, FALSE)
               OR COALESCE(AREA_SIZE > 15 * home_living, FALSE)
           ) AS implausible
    FROM with_home
),
typical AS (
    SELECT IMPR_TYP_DESC,
           MEDIAN(AREA_SIZE) AS median_area
    FROM checked
    WHERE NOT area_is_count
      AND NOT implausible
    GROUP BY IMPR_TYP_DESC
),
fixed AS (
    SELECT c.* REPLACE (
               CAST(CASE WHEN c.area_is_count THEN 0
                         WHEN c.implausible   THEN t.median_area
                         ELSE c.AREA_SIZE
                    END AS DOUBLE) AS AREA_SIZE
           )
    FROM checked c
    LEFT JOIN typical t USING (IMPR_TYP_DESC)
)
SELECT * EXCLUDE (home_lot, home_living, implausible),
       -- area left after depreciation
       AREA_SIZE * (1 - LEAST(GREATEST(DEPRECIATION_PCT, 0), 100) / 100) AS DEPR_AREA
FROM fixed;
