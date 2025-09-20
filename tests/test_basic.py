import pandas as pd
from synthcsv.generate import synthesize

def test_runs():
    df = pd.DataFrame({
        "id": [1,2,3,4,5],
        "notes": [
            "Pupil showed strong improvement in algebra. Needs to practise factorising.",
            "Homework missing for the second week; email sent to parents.",
            "Excellent participation today; clear explanations in group work.",
            "Late to lesson; discussed punctuality expectations. Will monitor.",
            "Struggled with graphs; recommended extra session after school."
        ],
        "email": ["a@x.com","b@y.com","c@x.com","d@z.io","e@x.com"],
        "age": [23, 45, 31, 33, 29],
        "joined": pd.to_datetime(["2021-01-01","2021-02-03","2021-02-10","2021-03-01","2021-05-20"]),
        "active": [True, False, True, True, False],
        "dept": ["Sales","Sales","HR","IT","IT"],
    })
    synth = synthesize(df, n_rows=100, seed=123)
    assert len(synth) == 100
    assert set(synth.columns) == set(df.columns)
    assert synth['notes'].dropna().str.contains(r"[.!?]").mean() > 0.4
