"""Regenerates sample_omm.json (ISS epoch 2019-12-09 from the sgp4 docs, plus a copy and a broken record)."""
import json
import pathlib

iss = {"OBJECT_NAME": "ISS (ZARYA)", "OBJECT_ID": "1998-067A", "EPOCH": "2019-12-09T16:38:29.364",
       "MEAN_MOTION": 15.50103472, "ECCENTRICITY": 0.0007417, "INCLINATION": 51.6439,
       "RA_OF_ASC_NODE": 211.2001, "ARG_OF_PERICENTER": 17.6667, "MEAN_ANOMALY": 85.6398,
       "EPHEMERIS_TYPE": 0, "CLASSIFICATION_TYPE": "U", "NORAD_CAT_ID": 25544,
       "ELEMENT_SET_NO": 999, "REV_AT_EPOCH": 20248, "BSTAR": 0.000038792,
       "MEAN_MOTION_DOT": 0.00001764, "MEAN_MOTION_DDOT": 0}
b = dict(iss, OBJECT_NAME="TEST SAT B", OBJECT_ID="2000-001A", NORAD_CAT_ID=90001, MEAN_ANOMALY=95.0)
bad = dict(iss, OBJECT_NAME="BROKEN", NORAD_CAT_ID=90002)
bad.pop("MEAN_MOTION")
p = pathlib.Path(__file__).with_name("sample_omm.json")
p.write_text(json.dumps([iss, b, bad], indent=1))
