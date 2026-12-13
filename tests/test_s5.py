import csv
import datetime as dt
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'data'


def rows(name):
    return list(csv.DictReader(open(DATA / name, encoding='utf-8')))


def test_s5_runs_from_the_2007_survey_to_2022():
    s5 = rows('compiled/s5_agents.csv')
    assert [int(r['year']) for r in s5] == list(range(2007, 2023))
    assert all(float(r['value']) > 0 for r in s5)


def test_s5_each_origin_has_its_year_o_wave_by_the_information_date():
    s5 = {int(r['year']): r for r in rows('compiled/s5_agents.csv')}
    for sel in rows('dates/selections.csv'):
        o = int(sel['origin'])
        if o > 2022:
            continue
        wave = s5[o]
        assert wave['origin_using_it_as_year_o'] == str(o)
        assert sel['s5_wave'].split(':')[1].startswith(wave['venue'])
        assert dt.date.fromisoformat(wave['published']) <= dt.date.fromisoformat(sel['information_date'])


def test_s5_history_waves_precede_every_origin():
    s5 = rows('compiled/s5_agents.csv')
    first_info = min(dt.date.fromisoformat(r['information_date']) for r in rows('dates/selections.csv'))
    for r in s5:
        if int(r['year']) < 2010:
            assert dt.date.fromisoformat(r['published']) < first_info
