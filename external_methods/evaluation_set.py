#!/usr/bin/env python3
"""The (drug, cohort) pairs TRANSACT and VAEN are evaluated on.
"""

EVALUATED_PAIRS = {
    ("5-Fluorouracil", "CTR_Microarray_48-I"),
    ("5-Fluorouracil", "CTR_Microarray_89-I"),
    ("5-Fluorouracil", "CTR_Microarray_91-I"),
    ("5-Fluorouracil", "CTR_Microarray_150-I"),
    ("5-Fluorouracil", "CTR_Microarray_163-I"),
    ("5-Fluorouracil", "CTR_Microarray_230-II"),
    ("Cisplatin", "CTR_Microarray_208-I"),
    ("Sorafenib", "CTR_Microarray_119-I"),
}


def cohorts_for(drug):
    """The cohorts this drug is evaluated on, or None if it is not evaluated.

    None rather than an empty set, so a caller can tell "not one of the study's
    drugs" apart from "a drug with nothing left to score".
    """
    found = {cohort for name, cohort in EVALUATED_PAIRS if name == drug}
    return found or None


def keep(drug, cohort):
    return (drug, cohort) in EVALUATED_PAIRS
