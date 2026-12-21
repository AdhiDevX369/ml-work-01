from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT.parent / "kaggle" / "data" / "train.csv"
MODELS = ROOT / "models"
MODEL_PATH = MODELS / "attrition.joblib"
METRICS_PATH = MODELS / "metrics.json"
CURRENT_PATH = MODELS / "current.json"
RUNS = MODELS / "runs"
TRACE_DIR = MODELS / "traces"
TRAIN_TRACE = TRACE_DIR / "train.jsonl"
PREDICT_TRACE = TRACE_DIR / "predict.jsonl"
HOST = "127.0.0.1"
PORT = 8765

TARGET = "attrition"
POSITIVE = "Yes"
ID_COL = "id"
SEED = 42
TRAIN_FRACTION = 0.70
VALID_FRACTION = 0.15

CATEGORICAL = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
]
BOOLEAN = ["uses_ai_tools_at_work"]
NUMERIC = [
    "age",
    "job_level",
    "monthly_income",
    "stock_option_level",
    "salary_hike_pct",
    "years_at_company",
    "total_working_years",
    "years_since_promotion",
    "num_prior_companies",
    "commute_minutes",
    "overtime_hours_per_week",
    "business_travel_days_per_year",
    "training_hours",
    "manager_support_score",
    "burnout_score",
    "engagement_score",
    "work_life_balance_score",
    "performance_rating",
    "last_review_score",
    "perceived_ai_job_risk",
]
FEATURES = NUMERIC + BOOLEAN + CATEGORICAL
