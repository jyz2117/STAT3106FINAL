
--SET file_search_path = 'C:/Users/jason/Documents/STAT3106FINAL/';
CREATE OR REPLACE TABLE improvements AS
SELECT *
FROM read_csv('data/fall_2026_additional_improvements.csv');


CREATE OR REPLACE TABLE homes AS
WITH labeled AS (
    SELECT * EXCLUDE (HOSPITALS, JNR_COLLEGE),
           FALSE               AS IS_KAGGLE_TEST,
           ROW_NUMBER() OVER () AS file_row
    FROM read_csv('data/fall_2026_training.csv', nullstr = ['NA', ''])
),
unlabeled AS (
    SELECT * EXCLUDE (HOSPITALS, JNR_COLLEGE),
           TRUE                AS IS_KAGGLE_TEST,
           ROW_NUMBER() OVER () AS file_row
    FROM read_csv('data/fall_2026_test_X.csv', nullstr = ['NA', ''])
),
stacked AS (
    SELECT * FROM labeled
    UNION ALL BY NAME
    SELECT * FROM unlabeled
)
SELECT ROW_NUMBER() OVER (ORDER BY IS_KAGGLE_TEST, file_row) AS row_num,
       * EXCLUDE (file_row)
FROM stacked;
