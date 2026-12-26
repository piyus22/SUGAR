# SUGAR

**Survival with diabetes, person by person.** 48,249 US adults had one health exam and were followed
for up to 20 years. This project asks who died, who had diabetes without knowing it, and how far
those answers can be trusted.

### [Open the app](https://sugar.piyus23-pm.workers.dev/)

[![The app: hemoglobin made of 48,249 people](docs/images/app-home.jpg)](https://sugar.piyus23-pm.workers.dev/)

[![CI](https://github.com/piyus22/SUGAR/actions/workflows/ci.yml/badge.svg)](https://github.com/piyus22/SUGAR/actions/workflows/ci.yml)

## What it found

![Kaplan-Meier curves: 91% alive at 10 years without diabetes, 80% undiagnosed, 72% diagnosed](reports/figures/09_kaplan_meier.png)

| Question | Answer | Methods |
|---|---|---|
| [Does diabetes shorten life?](docs/results.md#survival-with-diabetes-real-people-real-deaths) | At the same age, sex and ethnicity, the death rate is **1.80 times** higher with diagnosed diabetes and **1.32 times** with undiagnosed | Weighted Kaplan-Meier, log-rank, Cox, Fine-Gray, multiple imputation |
| [Can it be found without a blood test?](docs/results.md#finding-undiagnosed-diabetes-without-a-blood-test) | Slightly better than the ADA questionnaire: AUC **0.775 against 0.748** | Logistic regression, LightGBM, tests on later years, decision curves |
| [Does machine learning predict survival better?](docs/results.md#predicting-10-year-survival) | **No.** Cox scores 0.889, a neural network 0.890 (C-index) | Penalised Cox, random survival forest, boosting, DeepSurv |
| [Who returns to hospital within 30 days?](docs/results.md#predicting-readmission-after-a-hospital-stay) | Following up 20% of stays finds **39%** of readmissions, against 27% with the LACE score | LightGBM, stacking, whole patients held out |
| [Does quitting smoking help?](docs/results.md#would-quitting-smoking-help-people-with-diabetes-live-longer) | About **4 fewer deaths per 100** in 10 years, but the interval includes no effect | Target trial emulation, doubly robust estimate, E-value |
| [Do the models work for everyone?](docs/results.md#do-the-models-work-for-everyone) | **No.** The diabetes model finds 62% of cases under 45 and 94% from 65 | Sensitivity, calibration and predictive value by group |
| [Is a popular benchmark sound?](docs/results.md#the-benchmark-audit) | **No.** A four-line rule matches a tuned model, because two lab columns give away the label | Leakage audit, SHAP, calibration |

## The app

Both models run in the browser, so nothing a visitor enters is sent anywhere.

- **Home.** Hemoglobin, the protein whose sugar the HbA1c test measures, breaks into one point per person. They sort by diabetes status, and fall as people die over ten years.
  The curves are not adjusted for age, and people with diabetes are older, so most of the gap is age.
- **Tool.** A 10-year survival estimate, the risk of undiagnosed diabetes, and a Kaplan-Meier plot
  from simulated groups, your own `time,event,group` rows, or NHANES.
- **What's this?** How the project was built, in brief.

Income, education and ethnicity are optional. Low income is under 1.3 times the federal poverty line and high is
3.5 times or more: about $43,000 and $115,000 for a family of four in 2026.

## Data

| | People | Outcome |
|---|---|---|
| [NHANES 1999-2018](https://wwwn.cdc.gov/nchs/nhanes/), linked to death records | 48,249 adults | 7,702 deaths by the end of 2019 |
| [Diabetes 130-US hospitals, 1999-2008](https://archive.ics.uci.edu/dataset/296) | 69,311 patients, 98,490 stays | Readmission within 30 days |
| [Kaggle diabetes prediction](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) | 100,000 synthetic rows | Audited, not used for claims about people |

## Checks

- Hazard ratios match R's `survey` package to three decimals.
- Diabetes prevalence for 2013-2016 comes out at 14.9%. [CDC published 15.0%](https://www.cdc.gov/nchs/products/databriefs/db319.htm).
- The app's JavaScript is tested against Python for both models, and against scikit-survival for the Kaplan-Meier tool.
- The [smoking protocol](docs/protocol_smoking.md) was committed before any deaths were compared. The
  [survival protocol](docs/protocol_survival.md) was written afterwards, and says so.

## Run it

```bash
pip install -r requirements.txt && pip install -e .
make test
make web          # the app, at http://localhost:8000
```

| Command | What it does |
|---|---|
| `make nhanes` | Download NHANES, about 1.9 GB, no account needed |
| `make survival population detection` | Survival, missing data and undiagnosed diabetes, about 11 minutes |
| `make survival-ml` | The five survival models, about 25 minutes |
| `make smoking` | The effect of having quit smoking |
| `make fairness` | Check the models group by group. Needs Node |
| `make readmission` | Download the hospital stays and run the readmission study |
| `make all` | The benchmark audit |
| `make web-data` | Rebuild the numbers and models behind the app |

Cloudflare publishes `web/` on every push to `main`: root directory `web`, no build command, deploy
command `npx wrangler deploy`.

## Where things are

| Folder | Contents |
|---|---|
| [`notebooks/`](notebooks) | Ten walkthroughs, 01 to 10. The survival and later ones have exercises |
| [`src/sugar/`](src/sugar) | The methods, as tested functions |
| [`scripts/`](scripts) | One script per study |
| [`reports/`](reports) | Every figure and table |
| [`web/`](web) | The app |
| [`docs/`](docs) | [Results in detail](docs/results.md), protocols and the [model card for the app](docs/model_card_app.md) |
| [`app/`](app/README.md) | The original Streamlit demo, `make app` |

Also: the [benchmark findings](FINDINGS.md), [model card for the benchmark model](MODEL_CARD.md),
[what changed from version 1](REFACTOR.md) and [next work](TODO.md).

## Limits

- **Not medical advice.** No model here has been tested in a clinic.
- Everything in NHANES was measured once. Diabetes status rests on one HbA1c test.
- The survival results are associations. Only the smoking study is set up to ask about cause.
- The survival model predicts 11% too many deaths in later years, and 54% too many under age 45.

## Credits

Built by [Piyus Mohanty](https://www.linkedin.com/in/piyus-mohanty/). MIT licence. The app uses
[Three.js](https://threejs.org) (MIT), [GSAP](https://gsap.com/standard-license), [Lenis](https://github.com/darkroomengineering/lenis) (MIT), and the
Hedvig Letters Serif and Figtree fonts (SIL Open Font License). The hemoglobin is drawn from the measured
structure [PDB 4HHB](https://www.rcsb.org/structure/4HHB) by `scripts/hemoglobin_shape.py`.
