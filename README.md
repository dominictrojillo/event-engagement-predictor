# FASA Event Engagement Predictor

A machine learning web app that predicts how many people will attend a student organization event, built for the Filipino-American Student Association (FASA) at UMBC.

**Live app:** https://event-engagement-predictor-qgsq8isudwn2o4ynxcwr3d.streamlit.app
(Streamlit Cloud puts idle apps to sleep. If you see a "wake up" button, click it and give it about 30 seconds.)

![Prediction tab](docs/screenshots/predict.png)

## The problem

FASA runs many kinds of events, including general body meetings, practices, fundraisers, collaborations with other organizations, and large showcases, and turnout varies widely between them. That makes it hard to plan food, room size and marketing. This project uses the organization's event history to estimate turnout before an event and suggest ways to raise it.

## What it does

- **Predicts attendance** for a planned event from its type, date, Instagram likes and comments, whether food is served, and whether it is a collaboration.
- **Suggests improvements**, such as adding food or partnering with another organization, based on the inputs.
- **Shows trends**: average attendance by event type and attendance over time.
- **Explains the model** with a ranked feature-importance table and chart.
- **Lets you browse the data** the model was trained on.

## Technologies

| Area | Tools |
|---|---|
| Language | Python 3 |
| Data | pandas, NumPy |
| Machine learning | scikit-learn (`RandomForestRegressor`, `OneHotEncoder`, `ColumnTransformer`, `Pipeline`) |
| Dashboard | Streamlit, Matplotlib |
| Model storage | joblib |
| Deployment | Streamlit Community Cloud |

## How the data was built

FASA only had about 25 events with recorded attendance, which is too few to train a stable model. `scripts/generate_synthetic.py` adds roughly 200 synthetic events modeled on that real history. Each synthetic event's attendance comes from its Instagram engagement, food, collaboration, weekend and scheduling effects plus random noise, then gets capped to a realistic range for its type (for example, practices draw 10–30 people and GBMs draw 30–100). Dates follow FASA's real semester calendar, and locations come from venues the organization actually uses. Every row is labeled `real` or `synthetic` in the `source` column so the two never get mixed up.

| File | Contents |
|---|---|
| `data/events.csv` | Merged real and synthetic events (227 rows) |
| `data/synthetic_events.csv` | Synthetic events only |
| `data/events_cleaned.csv` | Output of the training script, with engineered features |

## Project structure

```
event-engagement-predictor/
├── app/dashboard.py             Streamlit dashboard (4 tabs)
├── src/train_model.py           Cleaning, feature engineering, training, evaluation
├── scripts/generate_synthetic.py
├── data/                        Real + synthetic event data
├── models/
│   ├── model.pkl                Trained pipeline used by the dashboard
│   └── feature_importances.csv
├── docs/screenshots/
└── requirements.txt
```

## Setup and running

Requires Python 3.9 or newer.

```bash
git clone https://github.com/dominictrojillo/event-engagement-predictor.git
cd event-engagement-predictor

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app/dashboard.py   # opens http://localhost:8501
```

The trained model (`models/model.pkl`) is committed to the repository, so the dashboard runs right away without training.

### Retraining and evaluating the model

```bash
python3 scripts/generate_synthetic.py   # optional: regenerate synthetic events
python3 src/train_model.py
```

The training script cleans the data, engineers features (day of week, days into the semester, weekend flag, and food, collaboration and major-event flags parsed from the event notes), trains a random forest, and reports error on a held-out 20% test split and with 5-fold cross-validation. Sample output:

```
[RESULT] Test MAE: 19.94 (train=181, test=46)
[RESULT] CV MAE: 19.17
[SAVED] Pipeline: models/pipeline.pkl | Cleaned data: data/events_cleaned.csv
[SAVED] Feature importances to models/feature_importances.csv
```

A mean absolute error of about 19 means predictions are typically within 20 people, across events that range from 10 to over 300 attendees.

## Testing

There is no automated test suite yet. The model is checked by its held-out test MAE and cross-validated MAE, which `src/train_model.py` prints on every run (see above). To check the dashboard by hand, open the **Predict Attendance** tab, enter an event, and confirm that a prediction and suggestions appear.

## Screenshots

**Model Insights**: which inputs drive the prediction. Instagram engagement matters most.

![Model insights tab](docs/screenshots/model-insights.png)

**Data Explorer**: the training data, real and synthetic.

![Data explorer tab](docs/screenshots/data-explorer.png)

## Challenges and lessons learned

- **Too little real data.** Twenty-five events can't support a model on their own. Generating synthetic events with per-type attendance caps kept predictions realistic. Labeling every row's source made it possible to tell the two apart later.
- **Explainability on Streamlit Cloud.** The first version used SHAP for explanations, but it caused dependency and rendering problems on Streamlit Cloud. I replaced it with the random forest's built-in feature importances, which deploy cleanly and still show what drives a prediction.
- **Deploying a trained model.** Streamlit Cloud builds from the repository alone, so the trained model file has to be committed (and exempted from `.gitignore`) for the live app to work.

## Known limitations

- The training script saves an expanded pipeline (adding location, month and weekend features) to `models/pipeline.pkl`. The dashboard still loads the earlier 7-feature `models/model.pkl`. Merging the two is the next planned change.
- Most training rows are synthetic, so predictions reflect FASA's general patterns rather than precise forecasts.

## Future improvements

- Pull likes and comments automatically through the Instagram API
- Add more semesters of real attendance data
- Export a planning report for each event

## Author

**Dominic Trojillo**, Computer Science, UMBC
[GitHub](https://github.com/dominictrojillo) · [LinkedIn](https://www.linkedin.com/in/dominic-trojillo-654b14301/)
