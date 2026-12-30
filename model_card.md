# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

The model is a scikit-learn `RandomForestClassifier` (scikit-learn 1.7.2) with 100 trees, a maximum depth
of 15, at least 2 samples per leaf and `random_state=42`. It predicts whether a person's yearly income is
above $50K (`>50K`) or at most $50K (`<=50K`) from 14 census attributes. Categorical features are one-hot
encoded with a fitted `OneHotEncoder` (unknown categories are ignored), and the label is encoded with a
`LabelBinarizer`. The model and both encoders are saved in `model/` as `model.pkl`, `encoder.pkl` and
`lb.pkl`. The model was built in December 2026 for the Udacity "Deploying a Scalable ML Pipeline with
FastAPI" project.

## Intended Use

The model is intended for learning and for demonstrating an ML deployment workflow: training, slice-based
evaluation, a FastAPI service, and CI/CD. It can be used to explore how census attributes relate to income
at a population level. It is not intended for decisions about individuals, such as hiring, lending,
insurance or eligibility for public services.

## Training Data

The data is the UCI "Adult" Census Income dataset (`data/census.csv`), extracted from the 1994 US Census
database. It has 32,561 rows, 14 features and the `salary` label; 75.9% of people earn `<=50K` and 24.1%
earn `>50K`. The raw file has a space after every comma, which was removed by `starter/clean_data.py` to
create `data/census_clean.csv`. Column names and values were not otherwise changed. Missing values are
recorded as `?` (1,836 in `workclass`, 1,843 in `occupation` and 583 in `native-country`) and are kept as
their own category. The data was split 80/20 into training and test sets, stratified by `salary`
(`random_state=42`); the model was trained on the 26,048 training rows.

## Evaluation Data

The evaluation data is the held-out 20% test split: 6,513 rows with the same class balance as the full
dataset. It was processed with the encoder and label binarizer fitted on the training data.

## Metrics

The model is evaluated with precision, recall and F1 score for the `>50K` class. On the test set it
achieves a precision of 0.8009, a recall of 0.5874 and an F1 score of 0.6777. In other words, when the
model predicts `>50K` it is right about 80% of the time, but it finds only about 59% of the people who
really earn more than $50K.

Performance was also measured on slices of every categorical feature, with that feature's value held
fixed; all results are in `slice_output.txt`. For example:

| Slice | Rows | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| sex = Female | 2,158 | 0.8803 | 0.5102 | 0.6460 |
| sex = Male | 4,355 | 0.7897 | 0.6017 | 0.6830 |
| race = White | 5,533 | 0.8069 | 0.5929 | 0.6836 |
| race = Black | 662 | 0.8000 | 0.4731 | 0.5946 |
| race = Amer-Indian-Eskimo | 73 | 0.7500 | 0.3333 | 0.4615 |

## Ethical Considerations

The dataset contains sensitive attributes, including race, sex, marital status and native country, and
the model uses them as features. Recall differs between groups: high earners are found less often among
women (0.51) than among men (0.60), and less often among Black (0.47) and American Indian/Eskimo (0.33)
people than among White people (0.59). Used for real decisions, the model could reproduce or amplify the
income inequalities recorded in 1994. Some slices are very small (for example, one row for
`workclass = Never-worked`), so their metrics are unreliable. When a slice has no predicted positives,
precision is reported as 1.0 by convention (`zero_division=1`), which can make a slice look better than it
is.

## Caveats and Recommendations

The data is more than 30 years old and the $50K threshold is not adjusted for inflation, so the model does
not reflect today's labour market. The model favours precision over recall; if missing high earners is
costly, tune the decision threshold or use class weights. Hyperparameters were set by hand rather than
tuned with cross-validation. Before any real use, retrain on current data, evaluate fairness with a
dedicated tool such as Aequitas, and consider removing or auditing the sensitive features.
