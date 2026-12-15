"""
Build the full, Crossref-verified reference list for this project: every data-source
paper (74, from the clean extraction CSV) plus a general/background and methods pool
(review articles identified during the literature search, plus a few landmark
excluded-from-extraction papers for historical context, plus statistics/ML method
citations) -- all fetched live from Crossref, never typed from memory.

Outputs data/references.json: {doi: {key, bibitem_tex, role}}.
"""
import json
import re
import time
import unicodedata

import pandas as pd
import requests

HEADERS = {"User-Agent": "cof-stability-reference-builder (mailto:research-tools@example.org)"}

# -- 27 background reviews identified during the literature search --
REVIEW_DOIS = [
    "10.1039/d0cs01027h", "10.1016/j.matt.2020.09.007", "10.1016/j.ccr.2023.215342",
    "10.1007/s11426-020-9836-x", "10.1039/c5cs00878f", "10.1021/acs.chemrev.9b00550",
    "10.1039/d0cs00620c", "10.1002/adfm.201705553", "10.1021/jacs.8b10334",
    "10.1038/s43586-022-00181-z", "10.1038/s41570-022-00437-y", "10.1002/anie.8846972",
    "10.1002/smm2.1309", "10.1002/anie.202404941", "10.1039/d5cc05990a",
    "10.1016/j.trechm.2021.03.008", "10.1039/d1qm00015b", "10.1557/s43579-026-01023-9",
    "10.1002/anie.202403472", "10.1002/anie.202504355", "10.1002/anie.202516352",
    "10.1039/c8cs00919h", "10.1002/admi.202001507", "10.1021/acscentsci.0c00463",
    "10.1021/jacs.3c10832", "10.1016/j.jece.2021.105687", "10.1016/j.scitotenv.2024.173478",
    # additional landmark/foundational COF papers, each verified individually against
    # Crossref /works/{doi} before inclusion (one candidate DOI guessed from memory,
    # acs.accounts.5b00301, resolved to an unrelated iron-transport paper on
    # verification and was discarded rather than used; the correct DOI for
    # Waller/Gandara/Yaghi 2015 was instead found via a title search).
    "10.1126/science.1120411",   # Cote et al. 2005, Science, first reported COF
    "10.1126/science.1139915",   # El-Kaderi et al. 2007, Science, 3D COFs
    "10.1126/science.aal1585",   # Diercks & Yaghi 2017, Science
    "10.1039/c2cs35157a",        # Feng, Ding, Jiang 2012, Chem. Soc. Rev.
    "10.1039/c2cs35072f",        # Ding & Wang 2013, Chem. Soc. Rev.
    "10.1021/acs.accounts.5b00369",  # Waller, Gandara, Yaghi 2015, Acc. Chem. Res.
    "10.1021/ja9015765",         # Furukawa & Yaghi 2009, JACS, H2/CH4/CO2 storage
    "10.1038/natrevmats.2016.68",  # Huang, Zhang, Jiang 2016, Nat. Rev. Mater.
]

# -- landmark papers extracted-FROM-but-excluded-from-the-data-table (no stability
#    number pulled) that are still legitimate historical/background citations --
EXCLUDED_CONTEXT_DOIS = [
    "10.1021/ja204728y",   # Uribe-Romo 2011, foundational hydrazone COF
    "10.1126/science.aan0202",  # Jin et al. 2017 Science, foundational sp2-carbon COF
    "10.1039/c8dt03005g",  # Kundu 2018, hydrazone COF catalysis
    "10.1038/s41467-021-27573-1",  # Wang 2022, sp2-carbon COF
    "10.1002/anie.202016667",  # Cusin 2021, imine locking review
    "10.1021/jacs.9b08815",  # Evans 2019, boroxine single-crystal
]

# -- statistics/ML methodology references: DOIs confirmed individually against
#    Crossref /works/{doi} (title/journal/volume all checked by hand against the
#    known real paper) before use, NOT a blind free-text search match -- a blind
#    search for e.g. "Breiman Random forests" returned an R-package CRAN entry, not
#    Breiman's actual 2001 Machine Learning paper, so direct DOI lookup is used instead.
METHOD_DOIS = [
    "10.1023/A:1010933404324",       # Breiman 2001, Random Forests
    "10.1214/aos/1013203451",        # Friedman 2001, gradient boosting
    "10.1093/biomet/73.1.13",        # Liang & Zeger 1986, GEE
    "10.1080/01621459.1958.10501452",  # Kaplan & Meier 1958
    "10.1214/aos/1176344552",        # Efron 1979, bootstrap
    "10.1111/j.2517-6161.1958.tb00292.x",  # Cox 1958, logistic regression
    "10.2307/2344317",               # Peto & Peto 1972, log-rank test
    "10.3368/jhr.50.2.317",          # Cameron & Miller 2015, cluster-robust inference
]

# Pedregosa et al. 2011 (scikit-learn, JMLR) has no DOI -- a known, real exception
# (JMLR did not assign DOIs at the time), hand-entered.
PEDREGOSA_BIBITEM = (
    "\\bibitem{pedregosa2011sklearn}\n"
    "F.~Pedregosa, G.~Varoquaux, A.~Gramfort, V.~Michel, B.~Thirion, O.~Grisel, "
    "M.~Blondel, P.~Prettenhofer, R.~Weiss, V.~Dubourg, J.~Vanderplas, A.~Passos, "
    "D.~Cournapeau, M.~Brucher, M.~Perrot, E.~Duchesnay, Scikit-learn: machine "
    "learning in Python. \\emph{J.\\ Mach.\\ Learn.\\ Res.} \\textbf{2011}, "
    "\\emph{12}, 2825--2830."
)


def crossref_by_doi(doi):
    url = f"https://api.crossref.org/works/{doi}"
    r = requests.get(url, headers=HEADERS, timeout=20)
    if r.status_code != 200:
        return None
    return r.json()["message"]


def crossref_search(query):
    url = "https://api.crossref.org/works"
    r = requests.get(url, headers=HEADERS, params={"query.bibliographic": query, "rows": 3}, timeout=20)
    if r.status_code != 200:
        return None
    items = r.json()["message"]["items"]
    return items[0] if items else None


def strip_accents(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def format_authors(msg):
    authors = msg.get("author", [])
    parts = []
    for a in authors:
        given = a.get("given", "")
        family = a.get("family", "")
        if not family:
            continue
        initials = "".join([f"{g[0]}.~" for g in given.replace("-", " ").split() if g]) if given else ""
        parts.append(f"{initials}{family}")
    if not parts:
        return "Anonymous"
    return ", ".join(parts)


# Crossref's short-container-title is inconsistently abbreviated/punctuated across
# publishers (JACS comes back correct, "J. Am. Chem. Soc."; Nature/Wiley/Elsevier
# titles often come back as un-abbreviated, unpunctuated words, e.g. "Nat Commun",
# "Angew Chem Int Ed", "Adv Funct Materials"). Normalize every journal name to a
# consistent abbreviation style by hand-mapping common full words to their standard
# abbreviation and adding a period + non-breaking control space after every
# abbreviated token, so the final rendering matches e.g. "J.\ Appl.\ Phys." regardless
# of which publisher's Crossref record it came from.
WORD_ABBREV = {
    "journal": "J.", "of": "of", "the": "the", "and": "\\&", "american": "Am.",
    "chemical": "Chem.", "chemistry": "Chem.", "society": "Soc.", "advanced": "Adv.",
    "functional": "Funct.", "materials": "Mater.", "material": "Mater.",
    "international": "Int.", "edition": "Ed.", "communications": "Commun.",
    "science": "Sci.", "sciences": "Sci.", "reviews": "Rev.", "review": "Rev.",
    "letters": "Lett.", "environmental": "Environ.", "engineering": "Eng.",
    "nature": "Nat.", "applied": "Appl.", "physics": "Phys.", "physical": "Phys.",
    "research": "Res.", "technology": "Technol.", "membrane": "Membr.",
    "systems": "Syst.", "system": "Syst.", "sustainable": "Sustain.",
    "polymer": "Polym.", "polymers": "Polym.", "european": "Eur.",
    "angewandte": "Angew.", "chinese": "Chin.", "china": "China",
    "frontiers": "Front.", "catalysis": "Catal.", "catalytic": "Catal.",
    "hazardous": "Hazard.", "total": "Total", "pollution": "Pollut.",
    "ecotechnology": "Ecotechnol.", "ecotoxicology": "Ecotoxicol.",
    "nanoscale": "Nanoscale", "advances": "Adv.", "dalton": "Dalton",
    "transactions": "Trans.", "central": "Cent.", "methods": "Methods",
    "primers": "Primers", "smartmat": "SmartMat", "small": "Small",
    "matter": "Matter", "coordination": "Coord.", "coord": "Coord.",
    "interfaces": "Interfaces", "taiwan": "Taiwan", "institute": "Inst.",
    "process": "Process", "processing": "Process.",
}


def normalize_journal(raw):
    tokens = raw.replace(":", "").split()
    out_tokens = []
    for tok in tokens:
        key = tok.lower().strip(".")
        if key in WORD_ABBREV:
            out_tokens.append(WORD_ABBREV[key])
        else:
            # already an abbreviation (e.g. "Commun", "Mater", "Res") -- add a period
            clean = tok.rstrip(".")
            out_tokens.append(clean + ".")
    return " ".join(out_tokens)


def format_bibitem(msg, key):
    authors = format_authors(msg)
    title = msg.get("title", [""])[0].rstrip(".")
    journal = msg.get("short-container-title") or msg.get("container-title") or [""]
    journal = normalize_journal(journal[0]) if journal and journal[0] else ""
    year = None
    for field in ["published-print", "published-online", "issued"]:
        if field in msg and "date-parts" in msg[field] and msg[field]["date-parts"][0][0]:
            year = msg[field]["date-parts"][0][0]
            break
    volume = msg.get("volume", "")
    page = msg.get("page", "") or msg.get("article-number", "")
    journal_tex = journal.replace("&", "\\&")
    entry = f"\\bibitem{{{key}}}\n{authors}, {title}. \\emph{{{journal_tex}}} \\textbf{{{year}}}, \\emph{{{volume}}}, {page}."
    return entry


def make_key(msg, used_keys):
    authors = msg.get("author", [])
    surname = strip_accents(authors[0].get("family", "anon")).lower().replace(" ", "").replace("-", "") if authors else "anon"
    surname = re.sub(r"[^a-z]", "", surname)
    year = None
    for field in ["published-print", "published-online", "issued"]:
        if field in msg and "date-parts" in msg[field] and msg[field]["date-parts"][0][0]:
            year = msg[field]["date-parts"][0][0]
            break
    base = f"{surname}{year}"
    key = base
    suffix = "a"
    while key in used_keys:
        key = f"{base}{suffix}"
        suffix = chr(ord(suffix) + 1)
    return key


def main():
    clean = pd.read_csv("data/cof_stability_clean.csv")
    data_dois = sorted(clean.doi.dropna().unique().tolist())
    print(f"{len(data_dois)} unique data-source DOIs from the extraction CSV")

    general_dois = sorted(set(REVIEW_DOIS + EXCLUDED_CONTEXT_DOIS))
    print(f"{len(general_dois)} general/background DOIs")

    out = {}
    used_keys = set()
    failures = []

    for doi in data_dois:
        msg = crossref_by_doi(doi)
        if msg is None:
            failures.append(doi)
            continue
        key = make_key(msg, used_keys)
        used_keys.add(key)
        out[doi] = {"key": key, "bibitem": format_bibitem(msg, key), "role": "data_source"}
        time.sleep(0.05)

    for doi in general_dois:
        msg = crossref_by_doi(doi)
        if msg is None:
            failures.append(doi)
            continue
        key = make_key(msg, used_keys)
        used_keys.add(key)
        out[doi] = {"key": key, "bibitem": format_bibitem(msg, key), "role": "general_review"}
        time.sleep(0.05)

    for doi in METHOD_DOIS:
        msg = crossref_by_doi(doi)
        if msg is None:
            failures.append(doi)
            continue
        key = make_key(msg, used_keys)
        used_keys.add(key)
        out[doi] = {"key": key, "bibitem": format_bibitem(msg, key), "role": "method"}
        time.sleep(0.1)

    used_keys.add("pedregosa2011sklearn")
    out["NO_DOI_pedregosa2011"] = {
        "key": "pedregosa2011sklearn", "bibitem": PEDREGOSA_BIBITEM, "role": "method",
    }

    print(f"\nTotal references resolved: {len(out)}")
    print(f"Failures ({len(failures)}): {failures}")

    with open("data/references.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved data/references.json")


if __name__ == "__main__":
    main()
