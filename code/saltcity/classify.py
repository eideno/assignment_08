"""
classify.py — why did each visit happen?  **You design this one.**

Every visit gets one of the five reasons in settings.REASONS:

    on the way to work   stopped on the trip from home to work
    during work          a break from work, near work
    on the way home      stopped on the trip from work to home
    near home            near where they live (weekends, mornings off, evenings)
    other                none of these: an event, shopping, visiting a friend

Nobody told us the reasons. You decide which features matter and where the
cut-offs go, then check your rules against the survey with the scorer
(`python code/check_score.py`). Look at your results on the charts, too: if
"on the way to work" visits show up at 2 p.m., your rules are off.

You start from a baseline that works: it uses only the clock. Run check_score.py
on it first. It agrees with the survey on about 76% of visits, and never says
"other" (0%). To pass you need 85% overall and 60% for every reason. Look at
what it gets wrong (most_confused_with), ask what would tell those visits apart
— usually a place, not a time: d_home, d_work, detour, has_work — change one
thing, and score again.

Keep your cut-offs in named constants at the top of this file, like these, so
they are easy to find and change.
"""

import numpy as np
import pandas as pd

from .settings import (
    DURING_WORK,
    NEAR_HOME,
    ON_THE_WAY_HOME,
    ON_THE_WAY_TO_WORK,
    OTHER,
)

# when
WORK_STARTS_BY = 10.0     # hour - weekday visits before this are commute in
WORK_ENDS_BY = 15.5       # hour - weekday visits before this are during work
EVENING_ENDS_BY = 19.5    # hour - weekday visits before this are commute home

# where
ON_THE_WAY_KM = 1.5       # a commute stop adds at most this much to home > work
NEAR_WORK_KM = 2.5        # a work break is at a shop this close to work
NEAR_HOME_KM = 3.0        # a near-home visit is at a shop this close to home


def classify_visits(visits: pd.DataFrame) -> pd.DataFrame:
    """`visits` (from add_features) with a new `reason` column: one of the five
    reasons in settings.REASONS for every row.

    A new DataFrame, same rows in the same order; `visits` is not changed.

    The rules combine WHEN (weekday, hour) with WHERE (detour, d_work, d_home).
    `np.select` checks them in order; the first one that is true wins:

    1. weekday morning, shop on the way from home to work -> on the way to work
    2. weekday before mid-afternoon, shop near work        -> during work
    3. weekday late afternoon, shop on the way home        -> on the way home
    4. any other time, shop near home                      -> near home
    5. none of these (far from home and work, off route)   -> other

    Members with no saved Work have a missing detour and d_work, and a comparison
    with a missing value is False, so they can only be near home or other.
    """
    result = visits.copy()
    weekday = result["weekday"]
    hour = result["hour"]
    on_the_way = result["detour"] <= ON_THE_WAY_KM
    near_work = result["d_work"] <= NEAR_WORK_KM
    near_home = result["d_home"] <= NEAR_HOME_KM

    morning = weekday & (hour < WORK_STARTS_BY)
    workday = weekday & (hour < WORK_ENDS_BY)
    evening = weekday & (hour >= WORK_ENDS_BY) & (hour < EVENING_ENDS_BY)

    result["reason"] = np.select(
        [
            morning & on_the_way,
            workday & near_work,
            evening & on_the_way,
            near_home,
        ],
        [ON_THE_WAY_TO_WORK, DURING_WORK, ON_THE_WAY_HOME, NEAR_HOME],
        default=OTHER,
    )
    return result
