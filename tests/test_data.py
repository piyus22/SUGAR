"""Cleaning behaves as documented, and the documented quirks are really there."""
from sugar import config as C
from sugar.data import clean, load_raw


def test_no_duplicates_survive_cleaning(clean_df):
    assert not clean_df.drop(columns=["cohort"]).duplicated().any()


def test_children_removed(clean_df):
    assert clean_df.age.min() >= C.MIN_PLAUSIBLE_AGE


def test_cleaning_report_accounts_for_every_row(raw):
    out, rep = clean(raw)
    assert rep.n_raw == len(raw)
    assert rep.n_final == len(out)
    assert rep.n_raw - rep.n_final == (
        rep.n_exact_duplicates + rep.n_under_age + rep.n_implausible_bmi
    )


def test_bmi_sentinel_is_present_and_large(raw):
    """~25% of BMI values are the author's mean imputation published as data."""
    frac = (raw.bmi == C.IMPUTED_BMI_SENTINEL).mean()
    assert frac > 0.20


def test_diagnostic_columns_are_heavily_discretised(raw):
    """Real lab assays do not yield 18 distinct values across 100,000 patients."""
    for f in C.DIAGNOSTIC_FEATURES:
        assert raw[f].nunique() < 25
