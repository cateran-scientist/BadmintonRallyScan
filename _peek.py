# -*- coding: utf-8 -*-
"""看某段时间内的击球候选、core、近场运动量"""
import pickle
import sys

import numpy as np

J = pickle.load(open('sig/new_run.pkl', 'rb'))
print(type(J), list(J.keys())[:20] if isinstance(J, dict) else '')
